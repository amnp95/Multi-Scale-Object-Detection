import os

import numpy as np
import scipy.io

from src.utils import config


def convert_mat_to_npy(filename: str) -> None:
    """Convert an SVHN .mat archive into NumPy arrays used by this project."""
    mat_path = os.path.join(config.SVHN_DATA_DIR, filename)
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"File not found: {mat_path}")

    print(f"Loading {filename}...")
    mat = scipy.io.loadmat(mat_path)
    features = mat["X"].transpose((3, 0, 1, 2))
    labels = mat["y"].flatten()
    labels[labels == 10] = 0

    base_name = filename.split(".")[0]
    np.save(os.path.join(config.SVHN_DATA_DIR, f"{base_name}_X.npy"), features)
    np.save(os.path.join(config.SVHN_DATA_DIR, f"{base_name}_y.npy"), labels)
    print(f"Saved {base_name}_X.npy and {base_name}_y.npy")


def main() -> None:
    for filename in ("train_32x32.mat", "test_32x32.mat", "extra_32x32.mat"):
        convert_mat_to_npy(filename)


if __name__ == "__main__":
    main()
