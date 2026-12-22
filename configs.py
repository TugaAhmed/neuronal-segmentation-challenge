from pathlib import Path

# Project paths
PROJECT_DIR = Path("")

PUBLIC_DIR = PROJECT_DIR / "data" / "public"
PRIVATE_DIR = PROJECT_DIR / "data"/ "private"

TRAIN_IMAGES = PUBLIC_DIR / "train" / "images"
TRAIN_MASKS = PUBLIC_DIR / "train" / "masks"

TEST_IMAGES = PUBLIC_DIR / "test" / "images"
TEST_PREDICTIONS = PUBLIC_DIR / "test" / "predicted_masks"

# ground truth for test data
TEST_MASKS = PRIVATE_DIR / "test_masks"

MODEL_DIR = PROJECT_DIR / "models"


# Reproducibility
SEED = 25
DETERMINISTIC = True

# Data
BATCH_SIZE = 16
VALIDATION_SIZE = 0.20
NUM_WORKERS = 0

# Training
EPOCHS = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
THRESHOLD = 0.5

# Model
IN_CHANNELS = 3
OUT_CHANNELS = 1




PUBLIC_KEY_PATH = PROJECT_DIR / "keys" / "public_key.pem"
SUBMISSIONS_DIR = PROJECT_DIR / "submissions"
MAGIC = b"NSUB1"