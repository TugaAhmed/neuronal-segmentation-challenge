import random
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from configs import *


def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(
            True, warn_only=True
        )


class NeuronalDataset(Dataset):

    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        image_path, mask_path = self.pairs[index]

        image = Image.open(image_path)
        mask = Image.open(mask_path)

        if image.size != mask.size:
            raise ValueError(
                f"Image-mask size mismatch: {image_path.name}"
            )

        # scale image values to [0, 1].
        image_array = np.asarray(image, dtype=np.float32) / 255.0

        # convert to tensor with shape (C, H, W) instead of (H, W, C).
        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1)

        # Keep original mask values (0 and 255) 
        mask_array = np.asarray(mask)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)

        return image_tensor, mask_tensor

def get_pairs():

    images = {
        p.stem: p
        for p in TRAIN_IMAGES.glob("*.png")
    }

    masks = {
        p.stem: p
        for p in TRAIN_MASKS.glob("*.png")
    }

    if len(images) != len(list(TRAIN_IMAGES.glob("*.png"))):
        raise ValueError("Duplicate image IDs found.")

    if len(masks) != len(list(TRAIN_MASKS.glob("*.png"))):
        raise ValueError("Duplicate mask IDs found.")

    if set(images) != set(masks):
        raise ValueError("Image and mask filenames do not match.")

    return {
        name: (images[name], masks[name])
        for name in sorted(images)
    }



def get_train_val_pairs():
    pairs = get_pairs()

    train_ids, val_ids = train_test_split(
        list(pairs.keys()),
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        shuffle=True
    )

    train_pairs = [pairs[name] for name in train_ids]
    val_pairs = [pairs[name] for name in val_ids]

    return train_pairs, val_pairs



def create_dataloaders():

    train_pairs, val_pairs = get_train_val_pairs()

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        NeuronalDataset(train_pairs),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        NeuronalDataset(val_pairs),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print(f"Training samples: {len(train_pairs)}")
    print(f"Validation samples: {len(val_pairs)}")

    return train_loader, val_loader