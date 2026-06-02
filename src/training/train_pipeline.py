import argparse
import os

from src.models import CHECKPOINT_STEMS, build_model
from src.training.dataset import get_dataloaders
from src.training.trainer import train_model
from src.utils import config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a digit classification model on SVHN.")
    parser.add_argument(
        "--model",
        default="vgg16",
        choices=["custom_cnn", "wide_resnet", "vgg16"],
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.NUM_EPOCHS,
        help="Number of training epochs.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    print(f"Using Device: {config.DEVICE}")
    print("Loading Data...")
    train_loader, val_loader, _ = get_dataloaders()
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = build_model(args.model)
    checkpoint_stem = CHECKPOINT_STEMS[args.model]
    train_model(model, train_loader, val_loader, checkpoint_stem, num_epochs=args.epochs)
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
