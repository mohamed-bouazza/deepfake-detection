"""
Dataset Preparation Script for Deepfake Detection Training.

This script prepares the 140k Real and Fake Faces dataset from Kaggle
for training the deepfake detection models.

Usage:
    python scripts/prepare_dataset.py --source ./downloaded_dataset --dest ./data

The script expects the Kaggle dataset to be extracted with this structure:
    downloaded_dataset/
    └── real_vs_fake/
        └── real-vs-fake/
            ├── train/
            │   ├── real/
            │   └── fake/
            └── valid/
                ├── real/
                └── fake/

And will create:
    data/
    ├── train/
    │   ├── real/
    │   └── fake/
    ├── val/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm


def get_image_files(directory: Path) -> List[Path]:
    """Get all image files from a directory."""
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    files = []
    for ext in extensions:
        files.extend(directory.glob(f'*{ext}'))
        files.extend(directory.glob(f'*{ext.upper()}'))
    return sorted(files)


def split_files(
    files: List[Path],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[Path], List[Path], List[Path]]:
    """Split files into train/val/test sets."""
    random.seed(seed)
    files = files.copy()
    random.shuffle(files)

    n = len(files)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_files = files[:train_end]
    val_files = files[train_end:val_end]
    test_files = files[val_end:]

    return train_files, val_files, test_files


def copy_files(
    files: List[Path],
    dest_dir: Path,
    desc: str = "Copying"
) -> int:
    """Copy files to destination directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = 0

    for src_file in tqdm(files, desc=desc):
        dest_file = dest_dir / src_file.name
        # Handle duplicate filenames
        if dest_file.exists():
            stem = src_file.stem
            suffix = src_file.suffix
            counter = 1
            while dest_file.exists():
                dest_file = dest_dir / f"{stem}_{counter}{suffix}"
                counter += 1

        shutil.copy2(src_file, dest_file)
        copied += 1

    return copied


def prepare_from_kaggle_140k(source_dir: Path, dest_dir: Path):
    """
    Prepare dataset from Kaggle 140k Real and Fake Faces.

    Expected structure:
    source_dir/
    └── real_vs_fake/
        └── real-vs-fake/
            ├── train/
            │   ├── real/
            │   └── fake/
            └── valid/
                ├── real/
                └── fake/
    """
    # Find the actual data directory
    possible_paths = [
        source_dir / "real_vs_fake" / "real-vs-fake",
        source_dir / "real-vs-fake",
        source_dir,
    ]

    data_root = None
    for path in possible_paths:
        if (path / "train").exists():
            data_root = path
            break

    if data_root is None:
        print("Error: Could not find dataset structure.")
        print("Expected structure:")
        print("  source_dir/real_vs_fake/real-vs-fake/train/real/")
        print("  source_dir/real_vs_fake/real-vs-fake/train/fake/")
        return False

    print(f"Found dataset at: {data_root}")

    # Collect all files from source
    train_real_src = data_root / "train" / "real"
    train_fake_src = data_root / "train" / "fake"
    valid_real_src = data_root / "valid" / "real"
    valid_fake_src = data_root / "valid" / "fake"

    # Alternative names
    if not valid_real_src.exists():
        valid_real_src = data_root / "test" / "real"
        valid_fake_src = data_root / "test" / "fake"

    # Collect files
    print("\nCollecting files...")
    real_files = []
    fake_files = []

    if train_real_src.exists():
        real_files.extend(get_image_files(train_real_src))
        print(f"  Found {len(get_image_files(train_real_src))} real images in train/")

    if valid_real_src.exists():
        real_files.extend(get_image_files(valid_real_src))
        print(f"  Found {len(get_image_files(valid_real_src))} real images in valid/")

    if train_fake_src.exists():
        fake_files.extend(get_image_files(train_fake_src))
        print(f"  Found {len(get_image_files(train_fake_src))} fake images in train/")

    if valid_fake_src.exists():
        fake_files.extend(get_image_files(valid_fake_src))
        print(f"  Found {len(get_image_files(valid_fake_src))} fake images in valid/")

    print(f"\nTotal: {len(real_files)} real, {len(fake_files)} fake")

    if len(real_files) == 0 or len(fake_files) == 0:
        print("Error: No images found!")
        return False

    # Split into train/val/test
    print("\nSplitting dataset (70% train, 15% val, 15% test)...")
    train_real, val_real, test_real = split_files(real_files)
    train_fake, val_fake, test_fake = split_files(fake_files)

    print(f"  Train: {len(train_real)} real, {len(train_fake)} fake")
    print(f"  Val:   {len(val_real)} real, {len(val_fake)} fake")
    print(f"  Test:  {len(test_real)} real, {len(test_fake)} fake")

    # Copy files to destination
    print("\nCopying files to destination...")

    copy_files(train_real, dest_dir / "train" / "real", "Train real")
    copy_files(train_fake, dest_dir / "train" / "fake", "Train fake")
    copy_files(val_real, dest_dir / "val" / "real", "Val real")
    copy_files(val_fake, dest_dir / "val" / "fake", "Val fake")
    copy_files(test_real, dest_dir / "test" / "real", "Test real")
    copy_files(test_fake, dest_dir / "test" / "fake", "Test fake")

    print("\nDataset preparation complete!")
    print(f"Data saved to: {dest_dir}")

    return True


def prepare_from_generic(source_dir: Path, dest_dir: Path):
    """
    Prepare dataset from a generic folder structure.

    Expected: Two folders 'real' and 'fake' containing images.
    """
    real_dir = None
    fake_dir = None

    # Search for real/fake folders
    for item in source_dir.rglob("*"):
        if item.is_dir():
            name = item.name.lower()
            if name in ['real', 'original', 'authentic', 'training_real']:
                real_dir = item
            elif name in ['fake', 'deepfake', 'manipulated', 'synthetic', 'training_fake']:
                fake_dir = item

    if real_dir is None or fake_dir is None:
        print("Error: Could not find 'real' and 'fake' folders.")
        print("Please organize your data into 'real/' and 'fake/' folders.")
        return False

    print(f"Found real images at: {real_dir}")
    print(f"Found fake images at: {fake_dir}")

    real_files = get_image_files(real_dir)
    fake_files = get_image_files(fake_dir)

    print(f"\nTotal: {len(real_files)} real, {len(fake_files)} fake")

    if len(real_files) == 0 or len(fake_files) == 0:
        print("Error: No images found!")
        return False

    # Split and copy
    print("\nSplitting dataset (70% train, 15% val, 15% test)...")
    train_real, val_real, test_real = split_files(real_files)
    train_fake, val_fake, test_fake = split_files(fake_files)

    print(f"  Train: {len(train_real)} real, {len(train_fake)} fake")
    print(f"  Val:   {len(val_real)} real, {len(val_fake)} fake")
    print(f"  Test:  {len(test_real)} real, {len(test_fake)} fake")

    print("\nCopying files...")
    copy_files(train_real, dest_dir / "train" / "real", "Train real")
    copy_files(train_fake, dest_dir / "train" / "fake", "Train fake")
    copy_files(val_real, dest_dir / "val" / "real", "Val real")
    copy_files(val_fake, dest_dir / "val" / "fake", "Val fake")
    copy_files(test_real, dest_dir / "test" / "real", "Test real")
    copy_files(test_fake, dest_dir / "test" / "fake", "Test fake")

    print("\nDataset preparation complete!")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Prepare dataset for deepfake detection training"
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        required=True,
        help="Source directory containing the downloaded dataset"
    )
    parser.add_argument(
        "--dest", "-d",
        type=str,
        default="./data",
        help="Destination directory for prepared dataset (default: ./data)"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["kaggle_140k", "generic"],
        default="kaggle_140k",
        help="Dataset format (default: kaggle_140k)"
    )

    args = parser.parse_args()

    source_dir = Path(args.source)
    dest_dir = Path(args.dest)

    if not source_dir.exists():
        print(f"Error: Source directory does not exist: {source_dir}")
        return

    print(f"Source: {source_dir}")
    print(f"Destination: {dest_dir}")
    print(f"Format: {args.format}")
    print()

    if args.format == "kaggle_140k":
        success = prepare_from_kaggle_140k(source_dir, dest_dir)
    else:
        success = prepare_from_generic(source_dir, dest_dir)

    if success:
        print("\n" + "="*50)
        print("SUCCESS! Dataset is ready for training.")
        print("="*50)
        print("\nNext steps:")
        print("1. Train CNN model:")
        print("   python -m src.training.train_cnn --data_dir ./data --epochs 50")
        print("\n2. Train frequency model:")
        print("   python -m src.training.train_frequency --data_dir ./data --epochs 30")
        print("\n3. Train fusion module:")
        print("   python -m src.training.train_fusion --data_dir ./data \\")
        print("       --cnn_checkpoint checkpoints/cnn_detector_best.pth \\")
        print("       --freq_checkpoint checkpoints/frequency_detector_best.pth")
    else:
        print("\nDataset preparation failed. Please check the error messages above.")


if __name__ == "__main__":
    main()
