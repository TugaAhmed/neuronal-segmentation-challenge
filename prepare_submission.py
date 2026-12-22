import argparse
import json
import re
import tempfile
import zipfile

from pathlib import Path

import numpy as np
from PIL import Image

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from configs import *

# ==========================================
# VALIDATION
# ==========================================

def validate_submission():

    image_files = {
        path.stem: path
        for path in TEST_IMAGES.glob("*.png")
    }

    mask_files = {
        path.stem: path
        for path in TEST_PREDICTIONS.glob("*.png")
    }

    if not image_files:
        raise ValueError("No test images found.")

    if not mask_files:
        raise ValueError("No predicted masks found.")

    if set(image_files) != set(mask_files):

        missing = set(image_files) - set(mask_files)
        extra = set(mask_files) - set(image_files)

        raise ValueError(
            "Prediction filenames do not match test images.\n"
            f"Missing predictions: {len(missing)}\n"
            f"Extra predictions: {len(extra)}"
        )

    if len(image_files) != len(mask_files):
        raise ValueError("Image and prediction counts do not match.")

    for image_id in sorted(image_files):

        with Image.open(image_files[image_id]) as image:
            image_size = image.size

        with Image.open(mask_files[image_id]) as mask:

            if mask.mode not in ("L", "1"):
                raise ValueError(
                    f"Prediction must be a single-channel mask: {image_id}"
                )

            mask_size = mask.size

            mask_array = np.asarray(mask)

            if not np.isin(mask_array, [0, 1, 255]).all():
                raise ValueError(
                    f"Mask contains unexpected pixel values: {image_id}"
                )

        if image_size != mask_size:
            raise ValueError(
                f"Dimension mismatch for {image_id}: "
                f"image={image_size}, mask={mask_size}"
            )

    print("Submission validation passed.")
    print(f"Test images: {len(image_files)}")
    print(f"Predicted masks: {len(mask_files)}")

    return [mask_files[key] for key in sorted(mask_files)]


# ==========================================
# CREATE ZIP
# ==========================================

def create_zip(mask_files, zip_path):

    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for mask_path in mask_files:
            archive.write(
                mask_path,
                arcname=mask_path.name
            )


# ==========================================
# ENCRYPT ZIP
# ==========================================

def encrypt_zip(zip_path, encrypted_path):

    with open(PUBLIC_KEY_PATH, "rb") as file:
        public_key = serialization.load_pem_public_key(
            file.read()
        )

    aes_key = AESGCM.generate_key(bit_length=256)
    nonce = AESGCM.generate_key(bit_length=128)[:12]

    with open(zip_path, "rb") as file:
        zip_data = file.read()

    encrypted_data = AESGCM(aes_key).encrypt(
        nonce,
        zip_data,
        MAGIC
    )

    encrypted_key = public_key.encrypt(
        aes_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None
        )
    )

    if len(encrypted_key) > 65535:
        raise ValueError("Encrypted key is unexpectedly large.")

    with open(encrypted_path, "wb") as file:

        file.write(MAGIC)
        file.write(len(encrypted_key).to_bytes(2, "big"))
        file.write(encrypted_key)
        file.write(nonce)
        file.write(encrypted_data)


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Prepare and encrypt segmentation submission."
    )

    parser.add_argument("--team", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--description", required=True)

    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", args.team):
        raise ValueError(
            "Team name can contain only letters, numbers, _ and -."
        )

    if not PUBLIC_KEY_PATH.exists():
        raise FileNotFoundError(
            f"Public key not found: {PUBLIC_KEY_PATH}"
        )

    mask_files = validate_submission()

    output_dir = SUBMISSIONS_DIR / args.team
    output_dir.mkdir(parents=True, exist_ok=True)

    encrypted_path = output_dir / "predictions.zip.enc"
    metadata_path = output_dir / "metadata.json"

    with tempfile.TemporaryDirectory() as temp_dir:

        zip_path = Path(temp_dir) / "predictions.zip"

        create_zip(mask_files, zip_path)

        encrypt_zip(zip_path, encrypted_path)

    metadata = {
        "team": args.team,
        "model": args.model,
        "description": args.description
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nSubmission prepared successfully.")
    print(f"Encrypted predictions: {encrypted_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
