"""
03 — Arsitektur, Pelatihan & Evaluasi Model A (Custom CNN From Scratch)
=======================================================================
BatikVision: Klasifikasi Motif Batik Indonesia Berbasis Deep Learning
Author: Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)

Membangun arsitektur Model A (Custom CNN 4 blok konvolusi, 424.933 parameter),
menampilkan hasil evaluasi Test Set (93,33% Acc, Macro F1 0,9338), dan mendukung
pelatihan ulang penuh dengan flag `--train`.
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

from utils.model_architectures import build_custom_cnn_architecture


def main() -> None:
    parser = argparse.ArgumentParser(description="Arsitektur & evaluasi Model A (Custom CNN).")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Latih ulang Model A (Custom CNN) dari awal menggunakan dataset 5.000 citra.",
    )
    args = parser.parse_args()

    print("=== 03. MODEL A — CUSTOM CNN (FROM SCRATCH) ===")
    model_cnn = build_custom_cnn_architecture(num_classes=5)
    print(f"Total parameters : {model_cnn.count_params():,}")

    if args.train:
        from scripts.train_models import load_split_arrays, train_custom_cnn

        x_tr, y_tr = load_split_arrays("train")
        x_va, y_va = load_split_arrays("val")
        x_te, y_te = load_split_arrays("test")
        train_custom_cnn(x_tr, y_tr, x_va, y_va, x_te, y_te)

    cnn_summary = json.loads((PROJECT_ROOT / "results" / "cnn_summary.json").read_text(encoding="utf-8"))
    cnn_report = pd.read_csv(PROJECT_ROOT / "results" / "cnn_classification_report.csv")

    print("\nMetrik Evaluasi Test Set (75 citra asli):")
    print(json.dumps(cnn_summary["test_metrics"], indent=2))
    print("\nClassification Report per Kelas (Custom CNN):")
    print(cnn_report.to_string(index=False))
    print(f"\nGrafik akurasi/loss : {PROJECT_ROOT / 'results' / 'cnn_accuracy_loss.png'}")
    print(f"Confusion matrix    : {PROJECT_ROOT / 'results' / 'cnn_confusion_matrix.png'}")


if __name__ == "__main__":
    main()
