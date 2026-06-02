import matplotlib.pyplot as plt
import numpy as np

from src.training import dataset

def imshow(img, title):
    # Un-normalize
    # Mean and Std from dataset.py
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img = img.numpy().transpose((1, 2, 0))
    img = std * img + mean
    img = np.clip(img, 0, 1)
    
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')

def main():
    print("Loading Data...")
    train_loader, _, _ = dataset.get_dataloaders()
    
    # Get a batch of training data
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    
    # Plot a grid of 25 images
    fig = plt.figure(figsize=(10, 10))
    num_images = 25
    
    for i in range(min(num_images, len(images))):
        ax = fig.add_subplot(5, 5, i+1)
        label = labels[i].item()
        
        # Label 10 is background
        label_str = "BG" if label == 10 else str(label)
        
        imshow(images[i], f"Label: {label_str}")
        
    output_path = "training_data_sample.png"
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved training data visualization to {output_path}")

if __name__ == "__main__":
    main()
