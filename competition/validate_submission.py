"""Validate an encrypted-submission ZIP after it has been decrypted.

Checks exact filenames against the public test-image directory, PNG format,
single-channel binary masks, dimensions, duplicate entries, and archive limits.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import PurePosixPath
from PIL import Image
import numpy as np

MAX_ARCHIVE_FILES = 500
MAX_UNCOMPRESSED_BYTES = 2 * 1024**3
MAX_SINGLE_FILE_BYTES = 50 * 1024**2


def expected_test_images(test_images_dir):
    paths = sorted(test_images_dir.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG test images found in {test_images_dir}")
    result = {}
    for path in paths:
        if path.stem in result:
            raise ValueError(f"Duplicate test image stem: {path.stem}")
        result[path.name] = path
    return result


def validate_zip_bytes(zip_bytes: bytes, test_images_dir):
    expected = expected_test_images(test_images_dir)

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as archive:
        infos = archive.infolist()

        if len(infos) > MAX_ARCHIVE_FILES:
            raise ValueError("ZIP contains too many files.")

        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("ZIP contains duplicate filenames.")

        total_size = sum(info.file_size for info in infos)
        if total_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("ZIP exceeds the uncompressed-size limit.")

        for info in infos:
            path = PurePosixPath(info.filename)
            if (info.is_dir() or path.is_absolute() or len(path.parts) != 1
                    or path.name in ("", ".", "..") or path.suffix.lower() != ".png"):
                raise ValueError(f"Invalid ZIP entry: {info.filename}")
            if info.file_size > MAX_SINGLE_FILE_BYTES:
                raise ValueError(f"File too large: {info.filename}")

        actual = set(names)
        required = set(expected)
        if actual != required:
            missing = sorted(required - actual)
            extra = sorted(actual - required)
            raise ValueError(
                f"Prediction filenames do not match test images. "
                f"Missing={len(missing)}, extra={len(extra)}"
            )

        for filename, image_path in expected.items():
            with Image.open(image_path) as image:
                expected_size = image.size

            raw = archive.read(filename)
            with Image.open(io.BytesIO(raw)) as mask:
                mask.load()
                if mask.format != "PNG":
                    raise ValueError(f"Prediction is not PNG: {filename}")
                if mask.mode not in ("L", "1"):
                    raise ValueError(f"Prediction must be single-channel: {filename}")
                if mask.size != expected_size:
                    raise ValueError(
                        f"Dimension mismatch for {filename}: "
                        f"expected={expected_size}, got={mask.size}"
                    )
                values = np.asarray(mask)
                if not np.isin(values, [0, 1, 255]).all():
                    raise ValueError(
                        f"Mask must contain only binary values (0/1 or 0/255): {filename}"
                    )

    return len(expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, help="Decrypted predictions ZIP")
    parser.add_argument("--test-images", required=True)
    args = parser.parse_args()

    data = open(args.zip, "rb").read()
    count = validate_zip_bytes(data, __import__("pathlib").Path(args.test_images))
    print(f"Submission validation passed: {count} masks.")


if __name__ == "__main__":
    main()
