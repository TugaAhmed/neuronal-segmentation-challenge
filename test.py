import numpy as np
import pandas as pd
import torch
from PIL import Image

from model import UNet
from configs import *


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def image_to_tensor(image):
    """Convert an existing three-channel image to a float tensor."""
    array = np.asarray(image, dtype=np.float32) / 255.0

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"Expected a three-channel image, got shape {array.shape}"
        )

    return torch.from_numpy(array).permute(2, 0, 1)


def mask_to_tensor(mask):
    """Convert mask values (0, 255) to binary values (0, 1)."""
    array = np.asarray(mask)

    if array.ndim != 2:
        raise ValueError(
            f"Expected a single-channel mask, got shape {array.shape}"
        )

    array = (array > 0).astype(np.float32)

    return torch.from_numpy(array).unsqueeze(0)


def dice_loss(logits, targets):
    predictions = torch.sigmoid(logits)

    intersection = (predictions * targets).sum()
    denominator = predictions.sum() + targets.sum()

    dice = (2.0 * intersection + 1e-7) / (
        denominator + 1e-7
    )

    return 1.0 - dice


def load_model():

    checkpoint = torch.load(
        MODEL_DIR / "best_unet.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model = UNet().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


def predict(model):

    image_files = sorted(TEST_IMAGES.glob("*.png"))

    if not image_files:
        raise ValueError("No test images found.")

    TEST_PREDICTIONS.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove old predictions.
    for old_file in TEST_PREDICTIONS.glob("*.png"):
        old_file.unlink()

    with torch.no_grad():

        for image_path in image_files:

            image = Image.open(image_path)

            image_tensor = image_to_tensor(image)
            image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            logits = model(image_tensor)

            probabilities = torch.sigmoid(logits)

            prediction = (
                probabilities >= THRESHOLD
            ).squeeze().cpu().numpy()

            # Save binary prediction as 0 and 255.
            prediction = (
                prediction.astype(np.uint8) * 255
            )

            # save predicted mask
            Image.fromarray(prediction).save(
                TEST_PREDICTIONS / image_path.name
            )

    print(f"Generated {len(image_files)} predictions.")



def evaluate():

    prediction_files = {
        path.stem: path
        for path in TEST_PREDICTIONS.glob("*.png")
    }

    ground_truth_files = {
        path.stem: path
        for path in TEST_MASKS.glob("*.png")
    }

    if not prediction_files:
        raise ValueError("No prediction masks found.")

    if set(prediction_files) != set(ground_truth_files):
        raise ValueError(
            "Prediction and ground-truth filenames do not match."
        )

    total_loss = 0.0

    for image_id in sorted(prediction_files):

        prediction = np.asarray(
            Image.open(prediction_files[image_id])
        )

        target = np.asarray(
            Image.open(ground_truth_files[image_id])
        )

        if prediction.ndim != 2 or target.ndim != 2:
            raise ValueError(
                f"Expected single-channel masks: {image_id}"
            )

        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction-ground-truth size mismatch: {image_id}"
            )

        # Convert both masks to binary values (0 and 1).
        prediction = (prediction > 0).astype(np.float32)
        target = (target > 0).astype(np.float32)

        # Calculate binary Dice Loss.
        intersection = np.sum(prediction * target)

        denominator = np.sum(prediction) + np.sum(target)

        dice = (2.0 * intersection + 1e-7) / (
            denominator + 1e-7
        )

        loss = 1.0 - dice

        total_loss += loss

    mean_loss = total_loss / len(prediction_files)

    print("\nCompetition Evaluation:")
    print(f"Evaluated images: {len(prediction_files)}")
    print(f"Mean Dice Loss: {mean_loss:.4f}")

    return mean_loss


def main():

    model, checkpoint = load_model()

    predict(model)

    evaluate()




if __name__ == "__main__":
    main()