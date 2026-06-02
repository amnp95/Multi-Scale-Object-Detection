import os
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
SVHN_DATA_DIR = os.path.join(DATA_ROOT, "format2")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
INPUT_IMAGES_DIR = os.path.join(DATA_ROOT, "grading")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "detections")
BACKGROUND_SOURCE_DIR = os.path.join(DATA_ROOT, "background")
BACKGROUND_TRAIN_DIR = os.path.join(DATA_ROOT, "background_train")

TRAIN_X_PATH = os.path.join(SVHN_DATA_DIR, "train_32x32_X.npy")
TRAIN_Y_PATH = os.path.join(SVHN_DATA_DIR, "train_32x32_y.npy")
TEST_X_PATH = os.path.join(SVHN_DATA_DIR, "test_32x32_X.npy")
TEST_Y_PATH = os.path.join(SVHN_DATA_DIR, "test_32x32_y.npy")
EXTRA_X_PATH = os.path.join(SVHN_DATA_DIR, "extra_32x32_X.npy")
EXTRA_Y_PATH = os.path.join(SVHN_DATA_DIR, "extra_32x32_y.npy")

BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 15
VALIDATION_SPLIT = 0.2
SEED = 42

NUM_CLASSES = 11  
BACKGROUND_CLASS = 10

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 0 

IMAGE_SIZE = (32, 32)
CHANNELS = 3
