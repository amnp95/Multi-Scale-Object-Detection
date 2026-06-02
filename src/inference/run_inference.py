import argparse
import os

import cv2
import torch

from src.detection import detect_digits
from src.models import CHECKPOINT_STEMS, build_model
from src.utils import config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run digit detection on a directory of images.")
    parser.add_argument(
        "--model",
        default="vgg16",
        choices=["custom_cnn", "wide_resnet", "vgg16"],
        help="Model checkpoint to use for classification.",
    )
    parser.add_argument(
        "--input-dir",
        default=config.INPUT_IMAGES_DIR,
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output-dir",
        default=config.OUTPUT_DIR,
        help="Directory where detection visualizations are saved.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of images to process.",
    )
    return parser


def draw_detections(image, detections):
    for (x, y, w, h, _, label) in detections:
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        font_scale = max(1.0, h / 40.0)
        thickness = max(2, int(font_scale * 2))
        text = str(label)
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        text_x = x + (w - text_w) // 2
        text_y = y + (h + text_h) // 2
        cv2.putText(
            image,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            thickness,
        )


def main() -> None:
    args = build_arg_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(config.DEVICE)
    checkpoint_stem = CHECKPOINT_STEMS[args.model]
    model_path = os.path.join(config.CHECKPOINT_DIR, f"{checkpoint_stem}_best.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    model = build_model(args.model)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    image_names = [
        name for name in sorted(os.listdir(args.input_dir))
        if name.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    if args.limit is not None:
        image_names = image_names[:args.limit]
    if not image_names:
        raise FileNotFoundError(f"No input images found in {args.input_dir}")

    print(f"Using device: {device}")
    print(f"Loaded checkpoint: {model_path}")
    for index, image_name in enumerate(image_names, start=1):
        image_path = os.path.join(args.input_dir, image_name)
        image = cv2.imread(image_path)
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        original = image.copy()
        detections = detect_digits(image, model, device)
        draw_detections(image, detections)
        combined = cv2.vconcat([image, original])
        output_path = os.path.join(args.output_dir, f"{index:02d}_{os.path.splitext(image_name)[0]}.png")
        cv2.imwrite(output_path, combined)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
