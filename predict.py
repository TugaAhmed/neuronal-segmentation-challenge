
import numpy as np
import torch
from PIL import Image

from model import UNet
from configs import *


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def image_to_tensor(image):
    """Convert a three-channel image to a float tensor."""

    array = np.asarray(image, dtype=np.float32) / 255.0

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"Expected a three-channel image, got shape {array.shape}"
        )

    return torch.from_numpy(array).permute(2, 0, 1)


def load_model():
    """Load the best trained U-Net checkpoint."""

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

    print(f"Loaded checkpoint from epoch: {checkpoint['epoch']}")

    return model


def predict(model):
    """Generate and save binary predictions for test images."""

    image_files = sorted(TEST_IMAGES.glob("*.png"))

    if not image_files:
        raise ValueError("No test images found.")

    TEST_PREDICTIONS.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove previous prediction files.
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

            # Convert binary mask to 0 and 255.
            prediction = prediction.astype(np.uint8) * 255

            # Save using the original test image filename.
            Image.fromarray(prediction).save(
                TEST_PREDICTIONS / image_path.name
            )

    print("\nPrediction completed.")
    print(f"Generated predictions: {len(image_files)}")
    print(f"Output directory: {TEST_PREDICTIONS}")


def main():

    print(f"Device: {DEVICE}")

    model = load_model()

    predict(model)


if __name__ == "__main__":
    main()
