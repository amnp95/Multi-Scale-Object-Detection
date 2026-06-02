import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torchvision import transforms
from PIL import Image

from src.utils import config

class SVHNDataset(Dataset):
    def __init__(self, X_path=None, y_path=None, data=None, labels=None, transform=None):
        # creating a dataset for the if data is given then X_path and y_path is not given
        if data is not None and labels is not None:
            self.X =data
            self.y =labels
        elif X_path is not None and y_path is not None:
            self.X =np.load(X_path)
            self.y =np.load(y_path)
        else:
            raise ValueError("Must provide   either   (X_path, y_path) or (data, labels)")
            
        self.transform = transform
        
        # Ensure data is in uint8 for PIL conversion if needed, 
        # but for transforms.ToTensor(), it handles numpy arrays/PIL images.
        # Our data is already uint8 from conversion.

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # a 32 by 32 by 3 image is the input
        image = self.X[idx]
        label = self.y[idx]

        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        if not isinstance(image, torch.Tensor):
            # nomalization
            image = torch.from_numpy(image).float() / 255.0
            # we nned to change the from h,w,c to c,h,w
            # cause pytorch gouis bbeter when you reshape you image like this
            image = image.permute(2, 0, 1) 

        return image, label.astype(np.int64)

def load_background_data(max_samples=4000):
    background_dir = config.BACKGROUND_TRAIN_DIR
    if not os.path.exists(background_dir):
        print(f"Background    dir not found: {background_dir}")
        return None, None

    image_paths = glob.glob(os.path.join(background_dir, "*.jpg")) + \
                  glob.glob(os.path.join(background_dir, "*.png"))
    
    if not image_paths:
        print(f"No images foundin {background_dir}")
        return None, None

    # Randomly sample
    if len(image_paths)> max_samples:
        image_paths = np.random.choice(image_paths, max_samples, replace=False)
        
    bg_images= []
    print(f"Loading  {len(image_paths)} background   images...")
    for p in image_paths:
        try:
            img = Image.open(p).convert('RGB')
            img = img.resize((32, 32))
            bg_images.append(np.array(img))
        except Exception as e:
            print(f"Error loading {p}: {e}")
            
    if bg_images:
        bg_X = np.array(bg_images)
        bg_y = np.full(len(bg_images), config.BACKGROUND_CLASS)
        return bg_X, bg_y
    
    return None, None

def get_dataloaders():
    # this function create load the training and also load the 
    # background images to add to the train data set and then split the image in validation and 
    # training

    # this is for imagenet 
    # mean = [0.485, 0.456, 0.406]
    # std = [0.229, 0.224, 0.225]
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    
    train_transform= transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std) 
    ])

    val_test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)

    ])

    # load full trainingdata
    train_X= np.load(config.TRAIN_X_PATH)
    train_y=  np.load(config.TRAIN_Y_PATH)
    
    # Load and append background data
    # the background image are not binary so wee need to load them so 
    #we need to use special function to load them
    bg_X, bg_y = load_background_data(max_samples=20000)
    if bg_X is not None:
        train_X= np.concatenate((train_X, bg_X), axis=0)
        train_y= np.concatenate((train_y, bg_y), axis=0)
        print(f"Total training samples after adding background: {len(train_y)}")

    
    total_len = len(train_y)
    train_size = int((1 - config.VALIDATION_SPLIT) * total_len)
    
    indices = torch.randperm(total_len).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    train_dataset =torch.utils.data.Subset(
        SVHNDataset(data=train_X, labels=train_y, 
        transform=train_transform),
        train_indices
    )
    
    val_dataset =torch.utils.data.Subset(
        SVHNDataset(data=train_X, 
        labels=train_y, 
        transform=val_test_transform),
        val_indices
    )

    # test
    test_dataset = SVHNDataset(X_path=config.TEST_X_PATH, 
    y_path=config.TEST_Y_PATH, 
    transform=val_test_transform)

    # wrap up with data loader and return back
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)

    return train_loader,   val_loader, test_loader
