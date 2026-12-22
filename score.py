
import numpy as np
from PIL import Image

from configs import *


def calculate_dice_loss(prediction, target):
    """Calculate binary Dice Loss between two masks."""

    intersection = np.sum(prediction * target)

    denominator = (
        np.sum(prediction) + np.sum(target)
    )

    dice = (2.0 * intersection + 1e-7) / (
        denominator + 1e-7
    )

    return 1.0 - dice


def evaluate():
    """Evaluate predictions against private ground-truth masks."""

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

    if not ground_truth_files:
        raise ValueError("No ground-truth masks found.")

    if set(prediction_files) != set(ground_truth_files):

        missing_predictions = (
            set(ground_truth_files) - set(prediction_files)
        )

        extra_predictions = (
            set(prediction_files) - set(ground_truth_files)
        )

        raise ValueError(
            "Prediction and ground-truth filenames do not match.\n"
            f"Missing predictions: {len(missing_predictions)}\n"
            f"Extra predictions: {len(extra_predictions)}"
        )

    losses = []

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

        prediction = (prediction > 0).astype(np.float32)
        target = (target > 0).astype(np.float32)

        loss = calculate_dice_loss(prediction, target)

        losses.append(loss)

    mean_loss = np.mean(losses)

    print(f"Mean Dice Loss: {mean_loss:.4f}")

    return mean_loss


if __name__ == "__main__":
    evaluate()
