"""Decrypt, validate, and score a submitted predictions archive."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from validate_submission import validate_zip_bytes

MAGIC = b"NSUB1"
MAX_ENCRYPTED_BYTES = 250 * 1024**2


def decrypt_submission(encrypted_path: Path, private_key_path: Path) -> bytes:
    if encrypted_path.stat().st_size > MAX_ENCRYPTED_BYTES:
        raise ValueError("Encrypted submission exceeds the size limit.")

    private_key = serialization.load_pem_private_key(
        private_key_path.read_bytes(), password=None
    )
    data = encrypted_path.read_bytes()

    if not data.startswith(MAGIC):
        raise ValueError("Unrecognized encrypted submission format.")

    offset = len(MAGIC)
    if len(data) < offset + 2:
        raise ValueError("Truncated encrypted submission.")

    key_length = int.from_bytes(data[offset:offset + 2], "big")
    offset += 2
    if key_length <= 0 or len(data) < offset + key_length + 12 + 16:
        raise ValueError("Invalid encrypted submission structure.")

    encrypted_key = data[offset:offset + key_length]
    offset += key_length
    nonce = data[offset:offset + 12]
    offset += 12
    ciphertext = data[offset:]

    aes_key = private_key.decrypt(
        encrypted_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    return AESGCM(aes_key).decrypt(nonce, ciphertext, MAGIC)


def dice_loss(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = (prediction > 0).astype(np.float64)
    target = (target > 0).astype(np.float64)
    intersection = np.sum(prediction * target)
    denominator = np.sum(prediction) + np.sum(target)
    dice = (2.0 * intersection + 1e-7) / (denominator + 1e-7)
    return float(1.0 - dice)


def score_zip_bytes(zip_bytes: bytes, test_images_dir: Path, test_masks_dir: Path) -> float:
    count = validate_zip_bytes(zip_bytes, test_images_dir)

    ground_truth = {p.name: p for p in test_masks_dir.glob("*.png")}
    expected_names = {p.name for p in test_images_dir.glob("*.png")}
    if not ground_truth:
        raise ValueError(f"No private ground-truth masks found in {test_masks_dir}")
    if set(ground_truth) != expected_names:
        raise ValueError("Private ground-truth filenames do not match public test images.")

    losses = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as archive:
        for filename in sorted(expected_names):
            with Image.open(io.BytesIO(archive.read(filename))) as pred_image:
                prediction = np.asarray(pred_image).copy()
            with Image.open(ground_truth[filename]) as target_image:
                target_image.load()
                if target_image.mode not in ("L", "1"):
                    raise ValueError(f"Ground-truth mask must be single-channel: {filename}")
                target = np.asarray(target_image).copy()
            if prediction.shape != target.shape:
                raise ValueError(f"Prediction/ground-truth dimension mismatch: {filename}")
            losses.append(dice_loss(prediction, target))

    if len(losses) != count:
        raise RuntimeError("Unexpected number of scored masks.")
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True, help="Encrypted .zip.enc file")
    parser.add_argument("--private-key", required=True)
    parser.add_argument("--test-images", required=True)
    parser.add_argument("--test-masks", required=True)
    args = parser.parse_args()

    zip_bytes = decrypt_submission(Path(args.submission), Path(args.private_key))
    loss = score_zip_bytes(
        zip_bytes, Path(args.test_images), Path(args.test_masks)
    )
    print(json.dumps({"dice_loss": round(loss, 6)}))


if __name__ == "__main__":
    main()
