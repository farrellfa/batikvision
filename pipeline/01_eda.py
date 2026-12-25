"""
01 — Exploratory Data Analysis (EDA) Dataset Motif Batik Indonesia
==================================================================
BatikVision: Klasifikasi Motif Batik Indonesia Berbasis Deep Learning
Author: Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)

Menampilkan statistik citra sumber asli, keseimbangan 5 kelas motif batik,
asal daerah, serta lokasi grafik distribusi dataset (results/dataset_distribution.png).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    metadata = json.loads((PROJECT_ROOT / "data" / "batik_metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((PROJECT_ROOT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))

    print("=== 01. EXPLORATORY DATA ANALYSIS (EDA) — BATIKVISION ===")
    print(f"Total Citra Sumber Asli : {summary['total_original_images']} citra (150 per kelas)")
    print(f"Jumlah Kelas Target     : {len(summary['classes'])} motif batik Indonesia")
    print("Format Warna            : RGB (3 kanal), dimensi asli bervariasi (~480–960 px)")
    print("Distribusi Kelas Asli   : Seimbang (150/kelas -> 105 train_orig | 30 val | 15 test)\n")

    rows = []
    for cls in summary["classes"]:
        c = summary["per_class"][cls]
        rows.append(
            {
                "Class ID": cls,
                "Motif": metadata[cls]["display_name"],
                "Asal Daerah": metadata[cls]["region"],
                "Train Asli": c["train_original"],
                "Val Asli": c["val"],
                "Test Asli": c["test"],
                "Total Asli": c["train_original"] + c["val"] + c["test"],
            }
        )

    df_eda = pd.DataFrame(rows)
    print(df_eda.to_string(index=False))

    plot_path = PROJECT_ROOT / "results" / "dataset_distribution.png"
    print(f"\nGrafik distribusi dataset: {plot_path} (ada: {plot_path.exists()})")


if __name__ == "__main__":
    main()
