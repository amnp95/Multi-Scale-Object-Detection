import cv2
import os
import numpy as np

from src.detection import get_mser_regions
from src.utils import config

def generate_background_data():
    # Define paths
    bg_source_dir = config.BACKGROUND_SOURCE_DIR
    bg_train_dir = config.BACKGROUND_TRAIN_DIR
    
    # Create output directory if it doesn't exist
    if not os.path.exists(bg_train_dir):
        os.makedirs(bg_train_dir)
        print(f"Created directory: {bg_train_dir}")
        
    # Check if source directory exists
    if not os.path.exists(bg_source_dir):
        print(f"Error: Source directory {bg_source_dir} does not exist.")
        print("Please create it and put some images without digits in it.")
        return

    # Get list of images
    image_files = [f for f in os.listdir(bg_source_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        print(f"No images found in {bg_source_dir}")
        return
        
    print(f"Found {len(image_files)} background images.")
    
    count = 0
    
    for img_file in image_files:
        img_path = os.path.join(bg_source_dir, img_file)
        image = cv2.imread(img_path)
        
        if image is None:
            print(f"Failed to load {img_path}")
            continue
            
        # Run MSER to find "false positives"
        # We use the same function as the detector to find regions that look like text
        mser_boxes = get_mser_regions(image)
        
        # Also run on upscaled image to catch small details? 
        # The user said "run get mser on those streets", let's stick to standard MSER for now
        # or maybe multi-scale if that's what the detector uses.
        # Let's use the exact logic from detector.get_mser_regions which is what we want to suppress.
        
        height, width = image.shape[:2]
        
        # Limit samples per image
        samples_per_image = 0
        max_samples_per_image = 400
        
        # Shuffle boxes to get random samples if there are too many
        np.random.shuffle(mser_boxes)
        
        for (x, y, w, h) in mser_boxes:
            if samples_per_image >= max_samples_per_image:
                break
                
            # Add padding (same as detector)
            pad_w = int(0.15 * w)
            pad_h = int(0.15 * h)
            
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(width, x + w + pad_w)
            y2 = min(height, y + h + pad_h)
            
            roi = image[y1:y2, x1:x2]
            
            if roi.size == 0:
                continue
                
            # Resize to 32x32
            try:
                roi_resized = cv2.resize(roi, (32, 32))
                
                # Save
                save_name = f"bg_{count}.png"
                save_path = os.path.join(bg_train_dir, save_name)
                cv2.imwrite(save_path, roi_resized)
                count += 1
                samples_per_image += 1
            except Exception as e:
                print(f"Error resizing/saving crop: {e}")
                
    print(f"Done. Generated {count} background samples in {bg_train_dir}")

if __name__ == "__main__":
    generate_background_data()
