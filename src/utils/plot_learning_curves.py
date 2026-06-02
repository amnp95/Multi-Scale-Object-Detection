import os
import json
import torch
import matplotlib.pyplot as plt
import glob
from src.models import build_model
from src.training import dataset
from src.utils import config
from torchvision import transforms
from torch.utils.data import DataLoader

def plot_curve(history, model_name, save_dir):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title(f'{model_name} Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'], label='Val Acc')
    plt.title(f'{model_name} Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    best_acc = history.get('best_acc', 0.0)
    plt.suptitle(f"{model_name} - Best Val Acc: {best_acc:.2f}%", fontsize=14)
    
    save_path = os.path.join(save_dir, f"{model_name}_learning_curve.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved plot to {save_path}")

def evaluate_model(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    return 100 * correct / total

def get_test_loader():
    # Re-create transform to avoid loading full training data via get_dataloaders
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    test_dataset = dataset.SVHNDataset(
        X_path=config.TEST_X_PATH, 
        y_path=config.TEST_Y_PATH, 
        transform=test_transform
    )
    
    return DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)

def main():
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")
    
    # 1. Get Test Loader
    print("Loading Test Data...")
    test_loader = get_test_loader()
    print(f"Test batches: {len(test_loader)}")
    
    # 2. Find History Files
    history_files = glob.glob(os.path.join(config.CHECKPOINT_DIR, "*_history.json"))
    
    if not history_files:
        print("No history files found in checkpoints directory.")
        return
        
    print(f"\nFound {len(history_files)} history files.")
    
    results = {}
    
    for json_path in history_files:
        filename = os.path.basename(json_path)
        model_name = filename.replace("_history.json", "")
        
        print(f"\n--- Processing {model_name} ---")
        
        # Load History
        with open(json_path, 'r') as f:
            history = json.load(f)
            
        # Plot
        plot_curve(history, model_name, config.CHECKPOINT_DIR)
        
        # Load Model for Testing
        model_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}_best1.pth")
        if not os.path.exists(model_path):
            print(f"Warning: Model checkpoint {model_path} not found. Skipping evaluation.")
            continue
            
        # Instantiate Model
        if model_name == "WideResNet_Unrolled":
            model = build_model("wide_resnet")
        else:
            model = build_model(model_name)
            
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            
            # Evaluate
            test_acc = evaluate_model(model, test_loader, device)
            results[model_name] = test_acc
            print(f"Test Accuracy: {test_acc:.2f}%")
            
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")

    # Summary
    print("\n=== Final Test Results ===")
    for name, acc in results.items():
        print(f"{name}: {acc:.2f}%")

if __name__ == "__main__":
    main()
