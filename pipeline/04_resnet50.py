"""
04 — Arsitektur, Pelatihan & Evaluasi Model B (Transfer Learning ResNet50)
==========================================================================
BatikVision: Klasifikasi Motif Batik Indonesia Berbasis Deep Learning
Author: Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)

Membangun arsitektur Model B (ResNet50 pretrained ImageNet + GlobalAveragePooling2D
+ Classification Head, 24.122.757 parameter), menampilkan hasil evaluasi Test Set
(100,00% Acc, Macro F1 1,0000; 99,11% pada 225 holdout asli), dan mendukung pelatihan
ulang dengan flag `--train`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from utils.model_architectures import build_resnet50_architecture


def main() -> None:
    parser = argparse.ArgumentParser(description="Arsitektur & evaluasi Model B (ResNet50).")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Latih ulang Model B (Transfer Learning ResNet50) dari awal.",
    )
    args = parser.parse_args()

    print("=== 04. MODEL B — TRANSFER LEARNING RESNET50 ===")
    model_res = build_resnet50_architecture(num_classes=5, weights=None)
    print(f"Total parameters : {model_res.count_params():,}")

    if args.train:
        from scripts.train_models import load_split_arrays, train_resnet50_transfer

        x_tr, y_tr = load_split_arrays("train")
        x_va, y_va = load_split_arrays("val")
        x_te, y_te = load_split_arrays("test")
        train_resnet50_transfer(x_tr, y_tr, x_va, y_va, x_te, y_te)

    res_summary = json.loads((PROJECT_ROOT / "results" / "resnet50_summary.json").read_text(encoding="utf-8"))
    res_report = pd.read_csv(PROJECT_ROOT / "results" / "resnet50_classification_report.csv")

    print("\nMetrik Evaluasi Test Set (75 citra asli):")
    print(json.dumps(res_summary["test_metrics"], indent=2))
    print("\nClassification Report per Kelas (ResNet50):")
    print(res_report.to_string(index=False))
    print(f"\nGrafik akurasi/loss : {PROJECT_ROOT / 'results' / 'resnet50_accuracy_loss.png'}")
    print(f"Confusion matrix    : {PROJECT_ROOT / 'results' / 'resnet50_confusion_matrix.png'}")


if __name__ == "__main__":
    main()
