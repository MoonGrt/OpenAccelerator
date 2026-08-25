#!/usr/bin/env python3
"""Download and verify the external datasets used by OpenAccel tests."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import struct
import tarfile
import urllib.error
import urllib.request
import zlib
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SCRIPT_DIR / "datasets.json"
DOWNLOAD_DIR_NAME = ".downloads"
CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_file(path: Path, expected: str) -> bool:
    return path.is_file() and sha256(path) == expected


def download_archive(cache: Path, artifact: dict) -> Path:
    destination = cache / artifact["archive"]
    expected = artifact["archive_sha256"]
    if valid_file(destination, expected):
        return destination

    cache.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    failures = []
    for url in artifact["urls"]:
        try:
            print(f"download {url}")
            with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            actual = sha256(temporary)
            if actual != expected:
                raise ValueError(
                    f"archive SHA-256 mismatch: expected {expected}, got {actual}"
                )
            temporary.replace(destination)
            return destination
        except (OSError, urllib.error.URLError, ValueError) as error:
            failures.append(f"{url}: {error}")

    if temporary.exists():
        temporary.unlink()
    raise SystemExit("unable to download dataset:\n  " + "\n  ".join(failures))


def install_mnist(root: Path, metadata: dict, verify_only: bool) -> None:
    output_dir = root / "MNIST"
    missing = []
    for artifact in metadata["artifacts"]:
        output = output_dir / artifact["output"]
        if valid_file(output, artifact["output_sha256"]):
            print(f"MNIST: verified {output.name}")
            continue
        if verify_only:
            missing.append(output.name)
            continue

        archive = download_archive(root / DOWNLOAD_DIR_NAME, artifact)
        output_dir.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".download")
        with gzip.open(archive, "rb") as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        if not valid_file(temporary, artifact["output_sha256"]):
            raise SystemExit(f"MNIST output SHA-256 mismatch: {output.name}")
        temporary.replace(output)
        print(f"MNIST: installed {output.name}")

    if missing:
        raise SystemExit("MNIST data missing or invalid: " + ", ".join(missing))


def paeth(left: int, up: int, upper_left: int) -> int:
    estimate = left + up - upper_left
    left_distance = abs(estimate - left)
    up_distance = abs(estimate - up)
    upper_left_distance = abs(estimate - upper_left)
    if left_distance <= up_distance and left_distance <= upper_left_distance:
        return left
    if up_distance <= upper_left_distance:
        return up
    return upper_left


def decode_rgb_png(payload: bytes) -> bytes:
    """Decode the fixed 32x32 RGB8 non-interlaced PNGs in the CIFAR mirror."""
    if payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")

    position = 8
    compressed = bytearray()
    width = height = 0
    while position < len(payload):
        length = struct.unpack(">I", payload[position : position + 4])[0]
        chunk_type = payload[position + 4 : position + 8]
        chunk = payload[position + 8 : position + 8 + length]
        position += 12 + length
        if chunk_type == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            if (width, height, depth, color, compression, filtering, interlace) != (
                32,
                32,
                8,
                2,
                0,
                0,
                0,
            ):
                raise ValueError("unsupported CIFAR PNG encoding")
        elif chunk_type == b"IDAT":
            compressed.extend(chunk)
        elif chunk_type == b"IEND":
            break

    bytes_per_pixel = 3
    row_bytes = width * bytes_per_pixel
    encoded = zlib.decompress(compressed)
    previous = bytearray(row_bytes)
    rgb = bytearray()
    position = 0
    for _ in range(height):
        filter_type = encoded[position]
        position += 1
        row = bytearray(encoded[position : position + row_bytes])
        position += row_bytes
        for index, value in enumerate(row):
            left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            up = previous[index]
            upper_left = previous[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            if filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = up
            elif filter_type == 3:
                predictor = (left + up) // 2
            elif filter_type == 4:
                predictor = paeth(left, up, upper_left)
            elif filter_type == 0:
                predictor = 0
            else:
                raise ValueError(f"unsupported PNG filter {filter_type}")
            row[index] = (value + predictor) & 0xFF
        rgb.extend(row)
        previous = row

    return b"".join(rgb[channel::3] for channel in range(3))


def cifar_record(member_name: str) -> tuple[str, int, int] | None:
    parts = member_name.split("/")
    if len(parts) != 4 or parts[0] != "cifar10" or not parts[3].endswith(".png"):
        return None
    split, class_name = parts[1], parts[2]
    if split not in ("train", "test") or class_name not in CLASS_NAMES:
        return None

    label = CLASS_NAMES.index(class_name)
    try:
        image_index = int(parts[3][:-4]) - 1
    except ValueError:
        return None

    if split == "train":
        if not 0 <= image_index < 5000:
            return None
        output_name = f"data_batch_{label // 2 + 1}.bin"
        record_index = (label % 2) * 5000 + image_index
    else:
        if not 0 <= image_index < 1000:
            return None
        output_name = "test_batch.bin"
        record_index = label * 1000 + image_index
    return output_name, record_index, label


def convert_cifar_archive(archive_path: Path, output_dir: Path, outputs: dict) -> None:
    """Scan the compressed archive once and place records at deterministic offsets."""
    temporary_paths = {
        name: (output_dir / name).with_suffix(".bin.download") for name in outputs
    }
    handles = {name: path.open("w+b") for name, path in temporary_paths.items()}
    seen = {name: bytearray(10000) for name in outputs}
    try:
        for handle in handles.values():
            handle.truncate(10000 * 3073)

        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                record = cifar_record(member.name)
                if record is None:
                    continue
                output_name, record_index, label = record
                if seen[output_name][record_index]:
                    raise ValueError(f"duplicate CIFAR image: {member.name}")
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"CIFAR archive cannot read {member.name}")
                payload = bytes((label,)) + decode_rgb_png(extracted.read())
                target = handles[output_name]
                target.seek(record_index * 3073)
                target.write(payload)
                seen[output_name][record_index] = 1
    finally:
        for handle in handles.values():
            handle.close()

    for name, markers in seen.items():
        if 0 in markers:
            raise ValueError(f"CIFAR archive does not contain all records for {name}")
        temporary_paths[name].replace(output_dir / name)


def install_cifar10(root: Path, metadata: dict, verify_only: bool) -> None:
    output_dir = root / "CIFAR10"
    outputs = metadata["outputs"]
    invalid = [
        name
        for name, expected in outputs.items()
        if not valid_file(output_dir / name, expected)
    ]
    if not invalid:
        for name in outputs:
            print(f"CIFAR10: verified {name}")
        return
    if verify_only:
        raise SystemExit("CIFAR10 data missing or invalid: " + ", ".join(invalid))

    archive_path = download_archive(root / DOWNLOAD_DIR_NAME, metadata)
    output_dir.mkdir(parents=True, exist_ok=True)
    convert_cifar_archive(archive_path, output_dir, outputs)
    for name, expected in outputs.items():
        if not valid_file(output_dir / name, expected):
            raise SystemExit(f"CIFAR10 output SHA-256 mismatch: {name}")
        print(f"CIFAR10: installed {name}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        default="all",
        choices=("MNIST", "CIFAR10", "all"),
    )
    parser.add_argument("--root", type=Path, default=SCRIPT_DIR)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="check installed files without downloading",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    manifest = json.loads(MANIFEST_PATH.read_text())
    selected = ("MNIST", "CIFAR10") if args.dataset == "all" else (args.dataset,)
    for name in selected:
        metadata = manifest["datasets"][name]
        if name == "MNIST":
            install_mnist(args.root, metadata, args.verify_only)
        else:
            install_cifar10(args.root, metadata, args.verify_only)
    print("dataset verification: PASS")


if __name__ == "__main__":
    main()
