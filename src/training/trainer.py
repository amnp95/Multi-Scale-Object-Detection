import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
import json

from src.utils import config




def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss= 0.0
    correct= 0
    total  = 0
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()


        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        

    epoch_loss= running_loss/total
    epoch_acc= 100*correct/total
    return epoch_loss, epoch_acc



def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss= 0.0
    correct= 0
    total= 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels=images.to(device),labels.to(device)
            
            outputs= model(images)
            loss= criterion(outputs, labels)
            
            running_loss += loss.item()*images.size(0)
            _, predicted= torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    epoch_loss= running_loss/ total
    epoch_acc = 100*correct/ total
    return epoch_loss, epoch_acc


def train_model(model, train_loader, val_loader, model_name, num_epochs=config.NUM_EPOCHS):
    device = torch.device(config.DEVICE)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    # Optional: Scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    best_acc = 0.0
    start_time = time.time()


    
    print(f"--- Starting Training for {model_name} ---")
    history_train_loss= []
    history_train_acc= []
    history_val_loss  = []
    history_val_acc   = []
    
    for epoch in range(num_epochs):
        train_loss,train_acc= train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,val_acc= validate(model, val_loader, criterion, device)
        
        history_train_loss.append(train_loss)
        history_train_acc.append(train_acc)
        history_val_loss.append(val_loss)
        history_val_acc.append(val_acc)
        
        scheduler.step()


        
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
        


        # save
        if val_acc> best_acc:
            best_acc = val_acc
            save_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}_best.pth")
            torch.save(model.state_dict(),  save_path)
            print(f"  -> New Best Model Saved! ({val_acc:.2f}%)")
            
    total_time = time.time()-start_time
    print(f"Training Complete. Best Val Acc: {best_acc:.2f}%. Time: {total_time:.0f}s")
    
    # history save for learning curves
    history = {
        'train_loss':  history_train_loss,
        'train_acc':history_train_acc,
        'val_loss':  history_val_loss,
        'val_acc':  history_val_acc,
        'best_acc': best_acc
    }
    
    history_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
        
    print(f"Training history saved to {history_path}")
    
    return model
