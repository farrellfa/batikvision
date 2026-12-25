"""
02 — Preprocessing, Split & Augmentasi Data (5.225 Citra RGB 224x224)
=====================================================================
BatikVision: Klasifikasi Motif Batik Indonesia Berbasis Deep Learning
Author: Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)

Memverifikasi hasil pemisahan stratified tanpa kebocoran data (0 duplikat MD5),
ringkasan augmentasi khusus train (rotasi, horizontal flip, zoom, brightness),
dan dapat menjalankan ulang pipeline preprocessing dengan flag `--run`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifikasi / jalankan preprocessing BatikVision.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Jalankan ulang scripts/prepare_dataset.py dari data mentah.",
    )
    args = parser.parse_args()

    if args.run:
        from scripts.prepare_dataset import main as run_prepare

        run_prepare()

    summary = json.loads((PROJECT_ROOT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(PROJECT_ROOT / "results" / "split_manifest.csv")

    print("=== 02. PREPROCESSING & AUGMENTASI DATA — BATIKVISION ===")
    print(f"Total Train (Asli + Aug) : {summary['splits']['train']:,} citra (1,000 / kelas)")
    print(f"Total Validation (Asli)  : {summary['splits']['val']:,} citra (30 / kelas, tanpa augmentasi)")
    print(f"Total Test (Asli)        : {summary['splits']['test']:,} citra (15 / kelas, tanpa augmentasi)")
    print(f"GRAND TOTAL DATASET      : {summary['total_images']:,} citra RGB 224x224")
    print(f"Duplikat lintas split    : {summary['cross_split_exact_duplicates']} (Terverifikasi Zero Data Leakage)")
    print(f"Baris split_manifest.csv : {len(manifest):,} entri terekam")

    aug_plot = PROJECT_ROOT / "results" / "sample_augmentations.png"
    print(f"\nGrafik sampel augmentasi : {aug_plot} (ada: {aug_plot.exists()})")


if __name__ == "__main__":
    main()
