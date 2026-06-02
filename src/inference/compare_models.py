import cv2
import torch
import os

from src.detection import detect_digits
from src.models import build_model
from src.utils import config

def main():
    # 1. Setup
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        
    device = torch.device(config.DEVICE)
    device = "cpu" 
    # print(f"Using Device: {device}")

    # 2. Load Models
    print("Loading models")
    
    # Load Custom CNN
    custom_cnn = build_model("custom_cnn")
    custom_cnn_path = os.path.join(config.CHECKPOINT_DIR, "custom_cnn_best.pth")
    if os.path.exists(custom_cnn_path):
        custom_cnn.load_state_dict(torch.load(custom_cnn_path, map_location=device, weights_only=True))
        custom_cnn.to(device)
        custom_cnn.eval()
        print(f"Loaded Custom CNN from {custom_cnn_path}")
    else:
        print(f"Error: Custom CNN model not found at {custom_cnn_path}")
        return

    # Load VGG16
    vgg16 = build_model("vgg16")
    vgg16_path = os.path.join(config.CHECKPOINT_DIR, "vgg16_best.pth")
    if os.path.exists(vgg16_path):
        vgg16.load_state_dict(torch.load(vgg16_path, map_location=device, weights_only=True))
        vgg16.to(device)
        vgg16.eval()
        print(f"Loaded VGG16 from {vgg16_path}")
    else:
        print(f"Error: VGG16 model not found at {vgg16_path}")
        return

    # 3. Process Images
    # Look for images in 'data/format1/test'
    # format1_dir = os.path.join(config.PROJECT_ROOT, "data", "format1", "test")
    format1_dir = config.INPUT_IMAGES_DIR
    # We need to find .png files there.
    source_images = []
    if os.path.exists(format1_dir):
        all_files = os.listdir(format1_dir)
        pngs = [f for f in all_files if f.endswith('.png') or f.endswith('.jpg')]
        if len(pngs) >= 1:
            # Pick 5 random images or just first 5
            source_images = pngs[:80]
            
    if not source_images:
        print("Warning: Could not find images in data/grading. Please place test images there.")
        return

    print("Processing images...")
    for i, img_name in enumerate(source_images):
        img_path = os.path.join(format1_dir, img_name)
        image = cv2.imread(img_path)
        
        if image is None:
            print(f"Failed to load {img_path}")
            continue
            
        # Create copies for drawing
        img_original = image.copy()
        img_vgg = image.copy()
        img_custom = image.copy()
            
        # --- Detect with VGG16 ---
        detections_vgg = detect_digits(image, vgg16, device)
        for (x, y, w, h, score, label) in detections_vgg:
            cv2.rectangle(img_vgg, (x, y), (x+w, y+h), (255, 0, 0), 2)
            font_scale = h / 40.0 
            thickness = max(2, int(font_scale * 2))
            font_scale= max(1, font_scale)
            text = str(label)
            (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            text_x = x + (w - text_w) // 2
            text_y = y + (h + text_h) // 2
            cv2.putText(img_vgg, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)

        # --- Detect with Custom CNN ---
        detections_custom = detect_digits(image, custom_cnn, device)
        for (x, y, w, h, score, label) in detections_custom:
            cv2.rectangle(img_custom, (x, y), (x+w, y+h), (255, 0, 0), 2)
            font_scale = h / 40.0 
            thickness = max(2, int(font_scale * 2))
            font_scale= max(1, font_scale)
            text = str(label)
            (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            text_x = x + (w - text_w) // 2
            text_y = y + (h + text_h) // 2
            cv2.putText(img_custom, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)

        # --- Add Titles ---
        def add_title(img, title):
            # Add a white bar at the top
            h, w = img.shape[:2]
            bar_height = 50
            # Create a new image with extra space at top
            new_img = cv2.copyMakeBorder(img, bar_height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            
            # Put text
            font_scale = 1.0
            thickness = 2
            (text_w, text_h), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            text_x = (w - text_w) // 2
            text_y = (bar_height + text_h) // 2
            cv2.putText(new_img, title, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
            return new_img

        img_original_titled = add_title(img_original, "Original")
        img_vgg_titled = add_title(img_vgg, "VGG16")
        img_custom_titled = add_title(img_custom, "Custom CNN")

        # --- Concatenate ---
        # Horizontal concatenation
        combined_image = cv2.hconcat([img_original_titled, img_vgg_titled, img_custom_titled])
            
        # Save to graded_images
        output_name = f"{i+1}_comparison.png"
        output_path = os.path.join(config.OUTPUT_DIR, output_name)
        cv2.imwrite(output_path, combined_image)
        print(f"Saved {output_path}")

    print("Done.")

if __name__ == "__main__":
    main()
