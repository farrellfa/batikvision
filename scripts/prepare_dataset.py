"""
BatikVision - Dataset Preparation & Augmentation Pipeline
---------------------------------------------------------
Builds a clean, leak-free 5-class Indonesian Batik dataset totaling 5,225 images:
  - train : 5,000 images (1,000 per class = 105 original + 895 augmented)
  - val   :   150 images (   30 per class, strictly un-augmented originals)
  - test  :    75 images (   15 per class, strictly un-augmented originals)

Augmentations applied ONLY to training images (matching project specification):
  1. Rotation (up to +/-30 deg with reflect-style safe zoom crop to avoid black borders)
  2. Horizontal Flip
  3. Random Zoom (0.80x - 1.00x crop & resize)
  4. Random Brightness (0.75x - 1.25x)

All images are standardized to RGB 224x224 pixels.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_SPLITS_DIR = PROJECT_ROOT / "data" / "source_splits"
OUTPUT_DATASET_DIR = PROJECT_ROOT / "data" / "batik_5class_5000"
METADATA_PATH = PROJECT_ROOT / "data" / "batik_metadata.json"
SUMMARY_PATH = PROJECT_ROOT / "data" / "dataset_summary.json"
PLOTS_DIR = PROJECT_ROOT / "static" / "plots"
SAMPLES_DIR = PROJECT_ROOT / "static" / "samples"

IMG_SIZE = (224, 224)
TARGET_TRAIN_PER_CLASS = 1000
SEED = 42

CLASSES = [
    "batik_kawung",
    "batik_megamendung",
    "batik_parang",
    "batik_sidomukti",
    "batik_truntum",
]

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS
    )


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def resize_standard(img: Image.Image, size: tuple[int, int] = IMG_SIZE) -> Image.Image:
    return img.resize(size, Image.Resampling.LANCZOS)


def rotate_without_black_borders(img: Image.Image, angle_deg: float) -> Image.Image:
    """Rotate image by angle_deg and center-crop the largest inscribed rectangle."""
    w, h = img.size
    rotated = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False)
    rad = abs(math.radians(angle_deg))
    if rad < 1e-4:
        return rotated
    # Inscribed safe scale factor to eliminate black corner triangles
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    denom = cos_a + sin_a
    scale = 1.0 / denom
    crop_w = max(32, int(w * scale))
    crop_h = max(32, int(h * scale))
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    cropped = rotated.crop((left, top, left + crop_w, top + crop_h))
    return cropped


def augment_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply Rotation, Horizontal Flip, Zoom, and Brightness augmentation."""
    out = img.copy()

    # 1. Horizontal Flip (50% probability)
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)

    # 2. Rotation (-30 to +30 degrees, border-safe)
    angle = rng.uniform(-30.0, 30.0)
    out = rotate_without_black_borders(out, angle)

    # 3. Random Zoom (crop 78% - 100% of width/height at random offset)
    zoom_factor = rng.uniform(0.78, 1.0)
    w, h = out.size
    new_w = max(32, int(w * zoom_factor))
    new_h = max(32, int(h * zoom_factor))
    if new_w < w and new_h < h:
        left = rng.randint(0, w - new_w)
        top = rng.randint(0, h - new_h)
        out = out.crop((left, top, left + new_w, top + new_h))

    # 4. Random Brightness (0.78x - 1.24x)
    brightness_factor = rng.uniform(0.78, 1.24)
    out = ImageEnhance.Brightness(out).enhance(brightness_factor)

    return resize_standard(out, IMG_SIZE)


def md5_bytes(img: Image.Image) -> str:
    return hashlib.md5(img.tobytes()).hexdigest()


def plot_dataset_overview(summary: dict, metadata: dict) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Bar chart: original vs augmented counts per class
    labels = [metadata[c]["display_name"].replace("Batik ", "") for c in CLASSES]
    orig_counts = [summary["per_class"][c]["train_original"] for c in CLASSES]
    aug_counts = [summary["per_class"][c]["train_augmented"] for c in CLASSES]
    val_counts = [summary["per_class"][c]["val"] for c in CLASSES]
    test_counts = [summary["per_class"][c]["test"] for c in CLASSES]

    x = np.arange(len(labels))
    width = 0.56

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    fig.patch.set_facecolor("#FAF6F0")
    ax.set_facecolor("#FAF6F0")

    b1 = ax.bar(x, orig_counts, width, label="Train Asli (Original)", color="#5C3A21")
    b2 = ax.bar(
        x, aug_counts, width, bottom=orig_counts, label="Train Augmentasi", color="#D4A359"
    )
    bottom_val = [o + a for o, a in zip(orig_counts, aug_counts)]
    b3 = ax.bar(
        x, val_counts, width, bottom=bottom_val, label="Validation (Asli)", color="#1B3B6F"
    )
    bottom_test = [bv + v for bv, v in zip(bottom_val, val_counts)]
    b4 = ax.bar(
        x, test_counts, width, bottom=bottom_test, label="Test (Asli)", color="#2E7D32"
    )

    for idx, total in enumerate(
        [o + a + v + t for o, a, v, t in zip(orig_counts, aug_counts, val_counts, test_counts)]
    ):
        ax.text(
            idx,
            total + 18,
            f"{total:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#2B1D14",
        )

    ax.set_title(
        f"Distribusi Dataset BatikVision ({summary['total_images']:,} Citra — 5 Kelas Motif)",
        fontsize=13,
        fontweight="bold",
        color="#2B1D14",
        pad=32,
    )
    ax.set_ylabel("Jumlah Citra (224×224 px)", fontsize=11, color="#2B1D14")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold", color="#2B1D14")
    ax.set_ylim(0, max(bottom_test) + 170)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#8D6E63")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#D7CCC8",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=4,
        fontsize=9.2,
    )

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "dataset_distribution.png", dpi=160)
    plt.close(fig)

    # 2. Sample visual grid (5 classes x 4 examples: 1 original + 3 augmented)
    fig, axes = plt.subplots(5, 4, figsize=(10, 12), dpi=140)
    fig.patch.set_facecolor("#FAF6F0")
    col_titles = ["Citra Asli (224×224)", "Augmentasi #1", "Augmentasi #2", "Augmentasi #3"]
    for row, cls in enumerate(CLASSES):
        train_dir = OUTPUT_DATASET_DIR / "train" / cls
        orig_imgs = sorted(train_dir.glob("orig_*.jpg"))
        aug_imgs = sorted(train_dir.glob("aug_*.jpg"))
        chosen = [orig_imgs[0], aug_imgs[0], aug_imgs[1], aug_imgs[2]]
        for col, img_path in enumerate(chosen):
            ax = axes[row, col]
            ax.imshow(Image.open(img_path))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#D4A359")
                spine.set_linewidth(1.2)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight="bold", color="#2B1D14")
            if col == 0:
                ax.set_ylabel(
                    metadata[cls]["display_name"],
                    fontsize=10,
                    fontweight="bold",
                    color="#2B1D14",
                    rotation=90,
                    labelpad=8,
                )
    fig.suptitle(
        "Sampel Citra Asli & Hasil Augmentasi Data (Rotasi, Flip, Zoom, Brightness)",
        fontsize=13,
        fontweight="bold",
        color="#2B1D14",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(PLOTS_DIR / "sample_augmentations.png", dpi=140)
    plt.close(fig)


def main() -> None:
    rng = random.Random(SEED)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if OUTPUT_DATASET_DIR.exists():
        shutil.rmtree(OUTPUT_DATASET_DIR)

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (OUTPUT_DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    summary = {
        "image_size": list(IMG_SIZE),
        "seed": SEED,
        "augmentations": [
            "Rotation (-30 to +30 deg, border-safe crop)",
            "Horizontal Flip (p=0.5)",
            "Random Zoom (0.78x - 1.00x)",
            "Random Brightness (0.78x - 1.24x)",
        ],
        "classes": CLASSES,
        "per_class": {},
        "splits": {"train": 0, "val": 0, "test": 0},
        "total_original_images": 0,
        "total_images": 0,
        "cross_split_exact_duplicates": 0,
    }

    split_hashes: dict[str, set[str]] = {"train_original": set(), "val": set(), "test": set()}

    for cls in CLASSES:
        orig_train_paths = list_images(SOURCE_SPLITS_DIR / "train_original" / cls)
        val_paths = list_images(SOURCE_SPLITS_DIR / "val" / cls)
        test_paths = list_images(SOURCE_SPLITS_DIR / "test" / cls)

        # Save val (strictly un-augmented, 224x224)
        for idx, src_path in enumerate(val_paths):
            img = resize_standard(load_rgb(src_path))
            split_hashes["val"].add(md5_bytes(img))
            img.save(OUTPUT_DATASET_DIR / "val" / cls / f"val_{idx:04d}.jpg", quality=95)

        # Save test (strictly un-augmented, 224x224) + copy 1 clean sample for Flask demo
        for idx, src_path in enumerate(test_paths):
            img = resize_standard(load_rgb(src_path))
            split_hashes["test"].add(md5_bytes(img))
            out_path = OUTPUT_DATASET_DIR / "test" / cls / f"test_{idx:04d}.jpg"
            img.save(out_path, quality=95)
            if idx == 0:
                # Save higher-res clean sample for UI display
                sample_img = load_rgb(src_path)
                sample_img.thumbnail((512, 512), Image.Resampling.LANCZOS)
                sample_img.save(SAMPLES_DIR / f"{cls}.jpg", quality=92)

        # Save train original images (224x224)
        loaded_originals: list[Image.Image] = []
        for idx, src_path in enumerate(orig_train_paths):
            raw_img = load_rgb(src_path)
            loaded_originals.append(raw_img)
            std_img = resize_standard(raw_img)
            split_hashes["train_original"].add(md5_bytes(std_img))
            std_img.save(OUTPUT_DATASET_DIR / "train" / cls / f"orig_{idx:04d}.jpg", quality=95)

        # Generate offline augmented images until TARGET_TRAIN_PER_CLASS
        n_orig = len(loaded_originals)
        n_aug_needed = max(0, TARGET_TRAIN_PER_CLASS - n_orig)
        for aug_idx in range(n_aug_needed):
            base_img = loaded_originals[aug_idx % n_orig]
            aug_img = augment_image(base_img, rng)
            aug_img.save(
                OUTPUT_DATASET_DIR / "train" / cls / f"aug_{aug_idx:04d}.jpg", quality=92
            )

        n_train_total = n_orig + n_aug_needed
        n_val = len(val_paths)
        n_test = len(test_paths)
        summary["per_class"][cls] = {
            "display_name": metadata[cls]["display_name"],
            "train_original": n_orig,
            "train_augmented": n_aug_needed,
            "train_total": n_train_total,
            "val": n_val,
            "test": n_test,
            "total": n_train_total + n_val + n_test,
        }
        summary["splits"]["train"] += n_train_total
        summary["splits"]["val"] += n_val
        summary["splits"]["test"] += n_test
        summary["total_original_images"] += n_orig + n_val + n_test
        summary["total_images"] += n_train_total + n_val + n_test
        print(
            f"[OK] {cls:<18} | orig={n_orig:3d} + aug={n_aug_needed:3d} -> "
            f"train={n_train_total:4d} | val={n_val:2d} | test={n_test:2d}"
        )

    overlap_tv = len(split_hashes["train_original"] & split_hashes["val"])
    overlap_tt = len(split_hashes["train_original"] & split_hashes["test"])
    overlap_vt = len(split_hashes["val"] & split_hashes["test"])
    summary["cross_split_exact_duplicates"] = overlap_tv + overlap_tt + overlap_vt

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_dataset_overview(summary, metadata)

    print("\n=== DATASET PREPARATION COMPLETE ===")
    print(f"Total Original Images : {summary['total_original_images']:,}")
    print(f"Total Train Images    : {summary['splits']['train']:,}")
    print(f"Total Val Images      : {summary['splits']['val']:,}")
    print(f"Total Test Images     : {summary['splits']['test']:,}")
    print(f"GRAND TOTAL IMAGES    : {summary['total_images']:,}")
    print(f"Cross-split duplicates: {summary['cross_split_exact_duplicates']}")
    print(f"Summary saved to      : {SUMMARY_PATH}")
    print(f"Plots saved to        : {PLOTS_DIR}")


if __name__ == "__main__":
    main()
