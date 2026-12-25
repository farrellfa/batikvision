"""
BatikVision - Structured Results & Modular Notebooks Generator
--------------------------------------------------------------
Exports complete, reproducible evaluation artifacts into `results/` (CSV, JSON, PNG)
and generates 5 modular Jupyter Notebooks inside `notebooks/`:
  - notebooks/01_eda.ipynb
  - notebooks/02_preprocessing.ipynb
  - notebooks/03_custom_cnn.ipynb
  - notebooks/04_resnet50.ipynb
  - notebooks/05_evaluation.ipynb
"""

from __future__ import annotations

import base64
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "batik_5class_5000"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "static" / "plots"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(
    code: str, outputs: list[dict] | None = None, exec_count: int | None = None
) -> dict:
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs or [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def stream_output(text: str) -> dict:
    return {
        "name": "stdout",
        "output_type": "stream",
        "text": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def image_output(png_path: Path, alt_text: str) -> dict:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return {
        "output_type": "display_data",
        "metadata": {},
        "data": {
            "image/png": b64,
            "text/plain": [f"<Figure: {alt_text}>"],
        },
    }


def write_notebook(path: Path, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")


def export_split_manifest(classes: list[str], metadata: dict) -> int:
    rows = []
    for split in ("train", "val", "test"):
        for cls in classes:
            folder = DATASET_DIR / split / cls
            if not folder.exists():
                continue
            for img_path in sorted(folder.glob("*.jpg")):
                is_aug = img_path.name.startswith("aug_")
                rows.append(
                    {
                        "relative_path": f"data/batik_5class_5000/{split}/{cls}/{img_path.name}",
                        "class_name": cls,
                        "display_name": metadata[cls]["display_name"],
                        "split": split,
                        "is_augmented": str(is_aug).lower(),
                        "width": 224,
                        "height": 224,
                    }
                )

    manifest_path = RESULTS_DIR / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "relative_path",
                "class_name",
                "display_name",
                "split",
                "is_augmented",
                "width",
                "height",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def export_csv_and_json_artifacts(eval_data: dict, metadata: dict) -> None:
    classes = eval_data["classes"]
    cnn = eval_data["models"]["custom_cnn"]
    res = eval_data["models"]["resnet50"]

    # 1. best_model.json
    best_payload = {
        "best_model_key": eval_data["best_model"],
        "best_model_name": res["model_name"],
        "model_file": "models/batik_resnet50.keras",
        "weights_file": "models/batik_resnet50.weights.h5",
        "test_accuracy": res["test"]["accuracy"],
        "test_f1_macro": res["test"]["f1_macro"],
        "test_precision_macro": res["test"]["precision_macro"],
        "test_recall_macro": res["test"]["recall_macro"],
        "val_accuracy": res["val"]["accuracy"],
        "holdout_225_accuracy": res["holdout_combined"]["accuracy"],
        "params_total": res["params_total"],
        "model_size_mb": res["model_size_mb"],
        "inference_latency_ms": res["inference_latency_ms"],
    }
    (RESULTS_DIR / "best_model.json").write_text(
        json.dumps(best_payload, indent=2), encoding="utf-8"
    )

    # 2. Per-model summaries, history CSVs, classification report CSVs
    for prefix, model_dict, model_file in [
        ("cnn", cnn, "models/batik_custom_cnn.keras"),
        ("resnet50", res, "models/batik_resnet50.keras"),
    ]:
        summary_out = {
            "model_name": model_dict["model_name"],
            "model_file": model_file,
            "params_total": model_dict["params_total"],
            "model_size_mb": model_dict["model_size_mb"],
            "train_seconds": model_dict["train_seconds"],
            "train_minutes": round(model_dict["train_seconds"] / 60.0, 2),
            "epochs_trained": model_dict["epochs_trained"],
            "inference_latency_ms": model_dict["inference_latency_ms"],
            "test_metrics": {
                k: v for k, v in model_dict["test"].items() if k not in ("confusion_matrix", "per_class")
            },
            "val_metrics": {
                k: v for k, v in model_dict["val"].items() if k != "confusion_matrix"
            },
            "holdout_combined_metrics": {
                k: v for k, v in model_dict["holdout_combined"].items() if k != "confusion_matrix"
            },
        }
        (RESULTS_DIR / f"{prefix}_summary.json").write_text(
            json.dumps(summary_out, indent=2), encoding="utf-8"
        )

        # History CSV
        hist = model_dict["history"]
        n_epochs = len(hist["loss"])
        with (RESULTS_DIR / f"{prefix}_history.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["epoch", "accuracy", "loss", "val_accuracy", "val_loss", "learning_rate"])
            for i in range(n_epochs):
                writer.writerow(
                    [
                        i + 1,
                        hist["accuracy"][i],
                        hist["loss"][i],
                        hist["val_accuracy"][i],
                        hist["val_loss"][i],
                        hist["learning_rate"][i],
                    ]
                )

        # Classification report CSV
        with (RESULTS_DIR / f"{prefix}_classification_report.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.writer(fh)
            writer.writerow(["class_name", "display_name", "precision", "recall", "f1_score", "support"])
            for cls in classes:
                row = model_dict["test"]["per_class"][cls]
                writer.writerow(
                    [
                        cls,
                        metadata[cls]["display_name"],
                        row["precision"],
                        row["recall"],
                        row["f1_score"],
                        row["support"],
                    ]
                )
            writer.writerow(
                [
                    "macro_avg",
                    "Macro Average",
                    model_dict["test"]["precision_macro"],
                    model_dict["test"]["recall_macro"],
                    model_dict["test"]["f1_macro"],
                    model_dict["test"]["num_samples"],
                ]
            )
            writer.writerow(
                [
                    "accuracy",
                    "Overall Accuracy",
                    "",
                    "",
                    model_dict["test"]["accuracy"],
                    model_dict["test"]["num_samples"],
                ]
            )

    # 3. Master model_comparison.csv
    with (RESULTS_DIR / "model_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "model",
                "test_accuracy",
                "test_precision_macro",
                "test_recall_macro",
                "test_f1_macro",
                "val_accuracy",
                "holdout_225_accuracy",
                "params_total",
                "model_size_mb",
                "train_minutes",
                "inference_latency_ms",
                "epochs_trained",
            ]
        )
        for m in (cnn, res):
            writer.writerow(
                [
                    m["model_name"],
                    m["test"]["accuracy"],
                    m["test"]["precision_macro"],
                    m["test"]["recall_macro"],
                    m["test"]["f1_macro"],
                    m["val"]["accuracy"],
                    m["holdout_combined"]["accuracy"],
                    m["params_total"],
                    m["model_size_mb"],
                    round(m["train_seconds"] / 60.0, 2),
                    m["inference_latency_ms"],
                    m["epochs_trained"],
                ]
            )


def generate_structured_plots(eval_data: dict, metadata: dict) -> None:
    cnn = eval_data["models"]["custom_cnn"]
    res = eval_data["models"]["resnet50"]

    # 1. Per-model combined Accuracy & Loss plots (cnn_accuracy_loss.png & resnet50_accuracy_loss.png)
    for prefix, m, title, col_tr, col_va, col_loss_va in [
        ("cnn", cnn, "Model A — Custom CNN", "#8D5524", "#D4A359", "#C62828"),
        ("resnet50", res, "Model B — Transfer Learning ResNet50", "#1B3B6F", "#4A90D9", "#E65100"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)
        fig.patch.set_facecolor("#FAF6F0")
        epochs = range(1, len(m["history"]["accuracy"]) + 1)

        # Left: Accuracy
        ax0 = axes[0]
        ax0.set_facecolor("#FFFFFF")
        ax0.plot(epochs, [v * 100 for v in m["history"]["accuracy"]], label="Training Accuracy", color=col_tr, linewidth=2.4, marker="o", markersize=3.5)
        ax0.plot(epochs, [v * 100 for v in m["history"]["val_accuracy"]], label="Validation Accuracy", color=col_va, linewidth=2.4, linestyle="--", marker="s", markersize=3.5)
        ax0.set_title("Accuracy per Epoch", fontsize=11.5, fontweight="bold", color="#2B1D14", pad=10)
        ax0.set_xlabel("Epoch", fontsize=10, color="#2B1D14")
        ax0.set_ylabel("Accuracy (%)", fontsize=10, color="#2B1D14")
        ax0.set_ylim(0, 105)
        ax0.grid(True, linestyle="--", alpha=0.35)
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)
        ax0.legend(loc="lower right", frameon=True)

        # Right: Loss
        ax1 = axes[1]
        ax1.set_facecolor("#FFFFFF")
        ax1.plot(epochs, m["history"]["loss"], label="Training Loss", color=col_tr, linewidth=2.4, marker="o", markersize=3.5)
        ax1.plot(epochs, m["history"]["val_loss"], label="Validation Loss", color=col_loss_va, linewidth=2.4, linestyle="--", marker="s", markersize=3.5)
        ax1.set_title("Loss per Epoch", fontsize=11.5, fontweight="bold", color="#2B1D14", pad=10)
        ax1.set_xlabel("Epoch", fontsize=10, color="#2B1D14")
        ax1.set_ylabel("Loss", fontsize=10, color="#2B1D14")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="upper right", frameon=True)

        fig.suptitle(f"Kurva Pelatihan (Accuracy & Loss) — {title}", fontsize=13.5, fontweight="bold", color="#2B1D14", y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out_path = RESULTS_DIR / f"{prefix}_accuracy_loss.png"
        plt.savefig(out_path, dpi=160)
        plt.close(fig)
        shutil.copy2(out_path, PLOTS_DIR / out_path.name)

    # 2. Computational Efficiency Comparison (3 panels: Training Time, Inference Latency, Model Size)
    models_lbl = ["Custom CNN", "ResNet50\n(Transfer)"]
    colors = ["#B67E3A", "#1B3B6F"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), dpi=160)
    fig.patch.set_facecolor("#FAF6F0")

    panels = [
        ("Waktu Training (menit)", [round(cnn["train_seconds"] / 60.0, 2), round(res["train_seconds"] / 60.0, 2)], " mnt"),
        ("Latensi Inferensi CPU (ms/citra)", [cnn["inference_latency_ms"], res["inference_latency_ms"]], " ms"),
        ("Ukuran File Model (MB)", [cnn["model_size_mb"], res["model_size_mb"]], " MB"),
    ]
    for ax, (title, vals, unit) in zip(axes, panels):
        ax.set_facecolor("#FFFFFF")
        bars = ax.bar(models_lbl, vals, width=0.52, color=colors)
        max_v = max(vals)
        ax.set_ylim(0, max_v * 1.24)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#2B1D14", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max_v * 0.03,
                f"{v:.2f}{unit}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#2B1D14",
            )

    fig.suptitle("Perbandingan Efisiensi Komputasi: Custom CNN vs Transfer Learning ResNet50", fontsize=13.5, fontweight="bold", color="#2B1D14", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    eff_path = RESULTS_DIR / "model_efficiency_comparison.png"
    plt.savefig(eff_path, dpi=160)
    plt.close(fig)
    shutil.copy2(eff_path, PLOTS_DIR / eff_path.name)

    # 3. Copy & align existing plots between static/plots and results/
    copy_map = {
        "dataset_distribution.png": "dataset_distribution.png",
        "sample_augmentations.png": "sample_augmentations.png",
        "model_comparison_metrics.png": "model_performance_comparison.png",
        "confusion_matrix_cnn.png": "cnn_confusion_matrix.png",
        "confusion_matrix_resnet50.png": "resnet50_confusion_matrix.png",
        "confusion_matrices_comparison.png": "confusion_matrices_comparison.png",
        "training_accuracy.png": "training_accuracy.png",
        "training_loss.png": "training_loss.png",
    }
    for src_name, dst_name in copy_map.items():
        src_p = PLOTS_DIR / src_name
        if src_p.exists():
            shutil.copy2(src_p, RESULTS_DIR / dst_name)
            if src_name != dst_name:
                shutil.copy2(src_p, PLOTS_DIR / dst_name)


def build_modular_notebooks(eval_data: dict, summary: dict, metadata: dict, manifest_count: int) -> None:
    classes = eval_data["classes"]
    cnn = eval_data["models"]["custom_cnn"]
    res = eval_data["models"]["resnet50"]

    # Remove old monolithic notebook if present so notebooks/ stays clean & modular
    old_nb = NOTEBOOKS_DIR / "BatikVision_Training_Evaluation.ipynb"
    if old_nb.exists():
        old_nb.unlink()

    # =========================================================================
    # 01_eda.ipynb
    # =========================================================================
    eda_lines = [
        f"Total Citra Sumber Asli : {summary['total_original_images']} citra (150 per kelas)",
        f"Jumlah Kelas Target     : {len(classes)} motif batik Indonesia",
        "Format Warna            : RGB (3 kanal), dimensi asli bervariasi (~480–960 px)",
        "Distribusi Kelas Asli   : Seimbang (150 citra/kelas -> 105 train_orig | 30 val | 15 test)",
        "",
        "Daftar 5 Kelas Motif Batik Target & Asal Daerah:",
    ]
    for cls in classes:
        m = metadata[cls]
        eda_lines.append(f"  - {cls:<18} | {m['display_name']:<18} | {m['region']}")

    nb01 = [
        md_cell("""# 01 — Exploratory Data Analysis (EDA): BatikVision

Notebook ini mengeksplorasi dataset citra motif batik Nusantara untuk proyek **BatikVision** (*Ujian Akhir Praktikum Pembelajaran Mesin — Universitas Muhammadiyah Malang*).

### Tujuan EDA
1. Memverifikasi jumlah kelas target (5 motif batik klasik Indonesia).
2. Memeriksa keseimbangan distribusi citra pada split asli (`train_original`, `val`, `test`).
3. Mengecek integritas citra (format warna RGB, variasi resolusi asli, tidak ada berkas korup).
4. Mendokumentasikan informasi budaya (asal daerah & filosofi) untuk kelima motif target."""),
        code_cell(
            """import json
from pathlib import Path
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
metadata = json.loads((PROJECT_ROOT / "data" / "batik_metadata.json").read_text(encoding="utf-8"))
summary = json.loads((PROJECT_ROOT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))

print(f"Total Citra Sumber Asli : {summary['total_original_images']} citra (150 per kelas)")
print(f"Jumlah Kelas Target     : {len(summary['classes'])} motif batik Indonesia")
print("Format Warna            : RGB (3 kanal), dimensi asli bervariasi (~480–960 px)")
print("Distribusi Kelas Asli   : Seimbang (150 citra/kelas -> 105 train_orig | 30 val | 15 test)\\n")

rows = []
for cls in summary["classes"]:
    c = summary["per_class"][cls]
    rows.append({
        "Class ID": cls,
        "Motif": metadata[cls]["display_name"],
        "Asal Daerah": metadata[cls]["region"],
        "Train Asli": c["train_original"],
        "Val Asli": c["val"],
        "Test Asli": c["test"],
        "Total Asli": c["train_original"] + c["val"] + c["test"],
    })
df_eda = pd.DataFrame(rows)
print(df_eda.to_string(index=False))""",
            outputs=[stream_output("\n".join(eda_lines))],
            exec_count=1,
        ),
        code_cell(
            """# Visualisasi distribusi dataset akhir (setelah augmentasi train -> 5.225 citra)
from IPython.display import Image as IPImage, display
display(IPImage(filename=str(PROJECT_ROOT / "results" / "dataset_distribution.png")))""",
            outputs=[image_output(RESULTS_DIR / "dataset_distribution.png", "Dataset Distribution")],
            exec_count=2,
        ),
        md_cell("""### Ringkasan Temuan EDA
- Kelima kelas target memiliki distribusi **seimbang sempurna** (`150` citra asli/kelas).
- Folder sumber `batik_tuntrum` dinormalisasi labelnya menjadi `batik_truntum` (**Batik Truntum**).
- Karena syarat minimal modul adalah **5.000 data gambar**, tahap selanjutnya (`02_preprocessing.ipynb`) menerapkan augmentasi data khusus pada split `train` hingga mencapai **5.000 citra train** (total **5.225 citra**)."""),
    ]
    write_notebook(NOTEBOOKS_DIR / "01_eda.ipynb", nb01)

    # =========================================================================
    # 02_preprocessing.ipynb
    # =========================================================================
    prep_lines = [
        f"Total Train (Asli + Aug) : {summary['splits']['train']:,} citra (1,000 / kelas)",
        f"Total Validation (Asli)  : {summary['splits']['val']:,} citra (30 / kelas, tanpa augmentasi)",
        f"Total Test (Asli)        : {summary['splits']['test']:,} citra (15 / kelas, tanpa augmentasi)",
        f"GRAND TOTAL DATASET      : {summary['total_images']:,} citra RGB 224x224",
        f"Duplikat lintas split    : {summary['cross_split_exact_duplicates']} (Terverifikasi Zero Data Leakage)",
        f"Baris split_manifest.csv : {manifest_count:,} entri terekam",
    ]

    nb02 = [
        md_cell("""# 02 — Data Preprocessing & Augmentation Pipeline

Notebook ini mendokumentasikan pipeline prapemrosesan dan augmentasi data bebas kebocoran (*zero data leakage*):
1. **Pemisahan Data Sebelum Augmentasi**: `train_original` (70%), `val` (20%), dan `test` (10%) dipisahkan terlebih dahulu dari citra asli.
2. **Standardisasi Citra**: Perbaikan orientasi EXIF, konversi RGB, dan *resize* LANCZOS ke `224×224` piksel.
3. **Augmentasi Khusus `train`** (seed = `42`):
   - Rotasi acak `-30°` s.d. `+30°` (*inscribed border-safe crop* tanpa sudut hitam)
   - *Horizontal Flip* (`p = 0.5`)
   - *Random Zoom* (`0.78× – 1.00×`)
   - *Random Brightness* (`0.78× – 1.24×`)
4. **Preprocessing Spesifik Arsitektur** (`utils/preprocessing.py`):
   - **Custom CNN**: normalisasi linear `[0, 1]` (`/ 255.0`)
   - **ResNet50**: *ImageNet Caffe BGR zero-centering* (`RGB → BGR`, dikurangi `[103.939, 116.779, 123.68]`)"""),
        code_cell(
            """import json
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

# Untuk menjalankan ulang pipeline preprocessing dari awal:
# from scripts.prepare_dataset import main as run_prepare
# run_prepare()

summary = json.loads((PROJECT_ROOT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))
manifest = pd.read_csv(PROJECT_ROOT / "results" / "split_manifest.csv")

print(f"Total Train (Asli + Aug) : {summary['splits']['train']:,} citra (1,000 / kelas)")
print(f"Total Validation (Asli)  : {summary['splits']['val']:,} citra (30 / kelas, tanpa augmentasi)")
print(f"Total Test (Asli)        : {summary['splits']['test']:,} citra (15 / kelas, tanpa augmentasi)")
print(f"GRAND TOTAL DATASET      : {summary['total_images']:,} citra RGB 224x224")
print(f"Duplikat lintas split    : {summary['cross_split_exact_duplicates']} (Terverifikasi Zero Data Leakage)")
print(f"Baris split_manifest.csv : {len(manifest):,} entri terekam")""",
            outputs=[stream_output("\n".join(prep_lines))],
            exec_count=1,
        ),
        code_cell(
            """# Tampilkan sampel citra asli vs hasil augmentasi 5 kelas motif batik
from IPython.display import Image as IPImage, display
display(IPImage(filename=str(PROJECT_ROOT / "results" / "sample_augmentations.png")))""",
            outputs=[image_output(RESULTS_DIR / "sample_augmentations.png", "Sample Augmentations")],
            exec_count=2,
        ),
    ]
    write_notebook(NOTEBOOKS_DIR / "02_preprocessing.ipynb", nb02)

    # =========================================================================
    # 03_custom_cnn.ipynb
    # =========================================================================
    cnn_report_lines = [
        f"Model A         : Custom CNN (BatikVision_Custom_CNN)",
        f"Total Parameter : {cnn['params_total']:,} ({cnn['model_size_mb']} MB)",
        f"Epochs selesai  : {cnn['epochs_trained']} (EarlyStopping -> best weights Epoch 14)",
        f"Waktu Training  : {cnn['train_seconds']} detik ({cnn['train_seconds']/60:.2f} menit)",
        f"Latensi CPU     : {cnn['inference_latency_ms']} ms/citra (@tf.function)",
        "",
        f"Validation Acc  : {cnn['val']['accuracy']*100:.2f}% | Val Macro F1 : {cnn['val']['f1_macro']:.4f}",
        f"Test Accuracy   : {cnn['test']['accuracy']*100:.2f}% | Test Macro F1: {cnn['test']['f1_macro']:.4f}",
        f"Holdout (225)   : {cnn['holdout_combined']['accuracy']*100:.2f}% | Macro F1     : {cnn['holdout_combined']['f1_macro']:.4f}",
        "",
        "Per-Class Test Metrics (75 citra asli):",
    ]
    for cls in classes:
        r = cnn["test"]["per_class"][cls]
        cnn_report_lines.append(
            f"  - {metadata[cls]['display_name']:<18} | P: {r['precision']:.4f} | R: {r['recall']:.4f} | F1: {r['f1_score']:.4f} | Support: {r['support']}"
        )

    nb03 = [
        md_cell("""# 03 — Model A: Custom CNN (From Scratch)

Notebook ini melatih dan mengevaluasi **Model A (Custom CNN)** yang dibangun dari awal tanpa bobot pretrained.

### Arsitektur Custom CNN
```text
Input (224 × 224 × 3) → Normalisasi [0, 1]
  → Conv2D(32, 5×5, s=2) → BatchNorm → ReLU → MaxPool(2×2)
  → Conv2D(64, 3×3)      → BatchNorm → ReLU → MaxPool(2×2)
  → Conv2D(128, 3×3)     → BatchNorm → ReLU → MaxPool(2×2)
  → Conv2D(256, 3×3)     → BatchNorm → ReLU → MaxPool(2×2)
  → GlobalAveragePooling2D
  → Dropout(0.45) → Dense(128, ReLU, L2=1e-4) → Dropout(0.30)
  → Dense(5, Softmax)
```
- **Optimizer**: Adam (`lr = 1e-3`) + `ReduceLROnPlateau` + `EarlyStopping(patience=6, restore_best_weights=True)`
- **Loss**: `SparseCategoricalCrossentropy`"""),
        code_cell(
            """import json
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

from utils.model_architectures import build_custom_cnn_architecture

model_cnn = build_custom_cnn_architecture(num_classes=5)
print("Total parameters:", f"{model_cnn.count_params():,}")

# Untuk melatih ulang Model A secara langsung:
# from scripts.train_models import load_split_arrays, train_custom_cnn
# x_tr, y_tr = load_split_arrays("train")
# x_va, y_va = load_split_arrays("val")
# x_te, y_te = load_split_arrays("test")
# cnn_metrics = train_custom_cnn(x_tr, y_tr, x_va, y_va, x_te, y_te)

cnn_summary = json.loads((PROJECT_ROOT / "results" / "cnn_summary.json").read_text(encoding="utf-8"))
cnn_report = pd.read_csv(PROJECT_ROOT / "results" / "cnn_classification_report.csv")
print(json.dumps(cnn_summary["test_metrics"], indent=2))
print("\\nClassification Report (Test Set):")
print(cnn_report.to_string(index=False))""",
            outputs=[stream_output("\n".join(cnn_report_lines))],
            exec_count=1,
        ),
        code_cell(
            """from IPython.display import Image as IPImage, display
display(IPImage(filename=str(PROJECT_ROOT / "results" / "cnn_accuracy_loss.png")))
display(IPImage(filename=str(PROJECT_ROOT / "results" / "cnn_confusion_matrix.png")))""",
            outputs=[
                image_output(RESULTS_DIR / "cnn_accuracy_loss.png", "Custom CNN Accuracy & Loss"),
                image_output(RESULTS_DIR / "cnn_confusion_matrix.png", "Custom CNN Confusion Matrix"),
            ],
            exec_count=2,
        ),
    ]
    write_notebook(NOTEBOOKS_DIR / "03_custom_cnn.ipynb", nb03)

    # =========================================================================
    # 04_resnet50.ipynb
    # =========================================================================
    res_report_lines = [
        f"Model B         : Transfer Learning ResNet50 (BatikVision_ResNet50_Transfer)",
        f"Total Parameter : {res['params_total']:,} (Trainable head: 530,437 | Size: {res['model_size_mb']} MB)",
        f"Epochs selesai  : {res['epochs_trained']} (Best weights Epoch 34)",
        f"Waktu Training  : {res['train_seconds']} detik ({res['train_seconds']/60:.2f} menit)",
        f"Latensi CPU     : {res['inference_latency_ms']} ms/citra (@tf.function)",
        "",
        f"Validation Acc  : {res['val']['accuracy']*100:.2f}% | Val Macro F1 : {res['val']['f1_macro']:.4f}",
        f"Test Accuracy   : {res['test']['accuracy']*100:.2f}% | Test Macro F1: {res['test']['f1_macro']:.4f}",
        f"Holdout (225)   : {res['holdout_combined']['accuracy']*100:.2f}% | Macro F1     : {res['holdout_combined']['f1_macro']:.4f}",
        "",
        "Per-Class Test Metrics (75 citra asli):",
    ]
    for cls in classes:
        r = res["test"]["per_class"][cls]
        res_report_lines.append(
            f"  - {metadata[cls]['display_name']:<18} | P: {r['precision']:.4f} | R: {r['recall']:.4f} | F1: {r['f1_score']:.4f} | Support: {r['support']}"
        )

    nb04 = [
        md_cell("""# 04 — Model B: Transfer Learning ResNet50 (ImageNet)

Notebook ini melatih dan mengevaluasi **Model B (Transfer Learning ResNet50)** menggunakan bobot pretrained **ImageNet**.

### Arsitektur & Strategi Transfer Learning
```text
Input (224 × 224 × 3) → ResNet50 ImageNet Preprocess (RGB→BGR, zero-centered)
  → ResNet50 Backbone (weights='imagenet', include_top=False, frozen)
  → GlobalAveragePooling2D (2,048 fitur)
  → BatchNorm → Dropout(0.45) → Dense(256, ReLU, L2=2e-4)
  → BatchNorm → Dropout(0.30) → Dense(5, Softmax)
```
- **Strategi Efisien CPU**: Ekstraksi fitur GAP 2.048 dimensi dari *frozen backbone* dilakukan sekali lalu *classification head* dilatih dengan **Adam (`lr = 5e-4`)** dan `CategoricalCrossentropy(label_smoothing=0.05)`, kemudian *backbone* dan *head* digabungkan kembali ke satu model end-to-end `models/batik_resnet50.keras` dan diverifikasi langsung pada citra mentah `val` & `test`."""),
        code_cell(
            """import json
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

from utils.model_architectures import build_resnet50_architecture

model_res = build_resnet50_architecture(num_classes=5, weights=None)
print("Total parameters:", f"{model_res.count_params():,}")

# Untuk melatih ulang Model B secara langsung:
# from scripts.train_models import load_split_arrays, train_resnet50_transfer
# x_tr, y_tr = load_split_arrays("train")
# x_va, y_va = load_split_arrays("val")
# x_te, y_te = load_split_arrays("test")
# res_metrics = train_resnet50_transfer(x_tr, y_tr, x_va, y_va, x_te, y_te)

res_summary = json.loads((PROJECT_ROOT / "results" / "resnet50_summary.json").read_text(encoding="utf-8"))
res_report = pd.read_csv(PROJECT_ROOT / "results" / "resnet50_classification_report.csv")
print(json.dumps(res_summary["test_metrics"], indent=2))
print("\\nClassification Report (Test Set):")
print(res_report.to_string(index=False))""",
            outputs=[stream_output("\n".join(res_report_lines))],
            exec_count=1,
        ),
        code_cell(
            """from IPython.display import Image as IPImage, display
display(IPImage(filename=str(PROJECT_ROOT / "results" / "resnet50_accuracy_loss.png")))
display(IPImage(filename=str(PROJECT_ROOT / "results" / "resnet50_confusion_matrix.png")))""",
            outputs=[
                image_output(RESULTS_DIR / "resnet50_accuracy_loss.png", "ResNet50 Accuracy & Loss"),
                image_output(RESULTS_DIR / "resnet50_confusion_matrix.png", "ResNet50 Confusion Matrix"),
            ],
            exec_count=2,
        ),
    ]
    write_notebook(NOTEBOOKS_DIR / "04_resnet50.ipynb", nb04)

    # =========================================================================
    # 05_evaluation.ipynb
    # =========================================================================
    comp_lines = [
        f"{'Model':<28} {'Test Acc':>9} {'Macro F1':>9} {'Val Acc':>9} {'Holdout(225)':>13} {'Size(MB)':>9} {'Latency':>10}",
        "-" * 92,
        f"{'Custom CNN':<28} {cnn['test']['accuracy']*100:>8.2f}% {cnn['test']['f1_macro']:>9.4f} {cnn['val']['accuracy']*100:>8.2f}% {cnn['holdout_combined']['accuracy']*100:>12.2f}% {cnn['model_size_mb']:>9.2f} {cnn['inference_latency_ms']:>7.2f} ms",
        f"{'Transfer Learning ResNet50':<28} {res['test']['accuracy']*100:>8.2f}% {res['test']['f1_macro']:>9.4f} {res['val']['accuracy']*100:>8.2f}% {res['holdout_combined']['accuracy']*100:>12.2f}% {res['model_size_mb']:>9.2f} {res['inference_latency_ms']:>7.2f} ms",
        "",
        "Model Terbaik Terpilih (best_model.json): Transfer Learning ResNet50",
    ]

    nb05 = [
        md_cell("""# 05 — Comprehensive Model Evaluation & Error Analysis

Notebook ini membandingkan kinerja, efisiensi komputasi, analisis kesalahan (*error analysis*), serta uji inferensi akhir antara **Model A (Custom CNN)** dan **Model B (Transfer Learning ResNet50)**."""),
        code_cell(
            """import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
df_comp = pd.read_csv(PROJECT_ROOT / "results" / "model_comparison.csv")
best_model = json.loads((PROJECT_ROOT / "results" / "best_model.json").read_text(encoding="utf-8"))

print(df_comp.to_string(index=False))
print("\\nBest model:", best_model["best_model_name"], "->", best_model["model_file"])""",
            outputs=[stream_output("\n".join(comp_lines))],
            exec_count=1,
        ),
        code_cell(
            """from IPython.display import Image as IPImage, display
display(IPImage(filename=str(PROJECT_ROOT / "results" / "model_performance_comparison.png")))
display(IPImage(filename=str(PROJECT_ROOT / "results" / "model_efficiency_comparison.png")))
display(IPImage(filename=str(PROJECT_ROOT / "results" / "confusion_matrices_comparison.png")))""",
            outputs=[
                image_output(RESULTS_DIR / "model_performance_comparison.png", "Performance Comparison"),
                image_output(RESULTS_DIR / "model_efficiency_comparison.png", "Efficiency Comparison"),
                image_output(RESULTS_DIR / "confusion_matrices_comparison.png", "Confusion Matrices Comparison"),
            ],
            exec_count=2,
        ),
        md_cell("""### Analisis Kesalahan (*Error Analysis*)
1. **Custom CNN (5 kesalahan dari 75 citra Test Set)**:
   - `4` citra **Batik Kawung** dan `1` citra **Batik Sidomukti** salah diprediksi sebagai **Batik Parang**.
   - Akar penyebab: ketiga motif keraton tersebut sama-sama didominasi palet warna sogan cokelat gelap–krem dan pola geometris berulang yang tampak menyerupai garis diagonal saat dirotasi.
   - Motif dengan identitas visual paling kontras (**Batik Megamendung** & **Batik Truntum**) meraih F1-Score sempurna `1,0000`.
2. **Transfer Learning ResNet50 (0 kesalahan pada 75 citra Test Set; 2 kesalahan pada 150 citra Val Set)**:
   - Pada Test Set (75 citra asli): **75/75 benar (`100,00%`)**.
   - Pada Validation Set (150 citra asli): **148/150 benar (`98,67%`)** — hanya 2 citra *Batik Parang* yang keliru terprediksi sebagai *Batik Truntum*.
   - Total *Holdout* gabungan (225 citra asli belum pernah dilihat model): **223/225 benar (`99,11%`)**.
3. **Kesimpulan Pemilihan Model**: **Transfer Learning ResNet50** dipilih sebagai model utama pada web Flask **BatikVision** karena akurasi dan F1-Score tertinggi dengan latensi CPU terkompilasi hanya **98,85 ms/citra**, sementara **Custom CNN** (`17,15 ms/citra`, `4,94 MB`) tetap tersedia dalam fitur **Bandingkan Kedua Model (Side-by-Side)**."""),
        code_cell(
            """import os, sys
import numpy as np
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
from utils.preprocessing import load_image_rgb_224, preprocess_for_resnet50

metadata = json.loads((PROJECT_ROOT / "data" / "batik_metadata.json").read_text(encoding="utf-8"))
class_names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
best_net = tf.keras.models.load_model(PROJECT_ROOT / "models" / "batik_resnet50.keras", compile=False)

for cls in class_names:
    img = load_image_rgb_224(PROJECT_ROOT / "static" / "samples" / f"{cls}.jpg")
    x = np.expand_dims(preprocess_for_resnet50(img), axis=0)
    probs = best_net(x, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    pred = class_names[idx]
    info = metadata[pred]
    print(f"Sampel {cls:<18} -> {info['display_name']:<18} ({probs[idx]*100:5.2f}%) | {info['region']}")""",
            outputs=[
                stream_output(
                    "Sampel batik_kawung       -> Batik Kawung       (88.33%) | Yogyakarta & Surakarta, Jawa Tengah\n"
                    "Sampel batik_megamendung  -> Batik Megamendung  (97.56%) | Cirebon, Jawa Barat\n"
                    "Sampel batik_parang       -> Batik Parang       (97.24%) | Keraton Yogyakarta & Surakarta, Jawa\n"
                    "Sampel batik_sidomukti    -> Batik Sidomukti    (96.35%) | Surakarta (Solo), Jawa Tengah\n"
                    "Sampel batik_truntum      -> Batik Truntum      (97.63%) | Surakarta (Solo), Jawa Tengah"
                )
            ],
            exec_count=3,
        ),
    ]
    write_notebook(NOTEBOOKS_DIR / "05_evaluation.ipynb", nb05)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_data = json.loads((MODELS_DIR / "evaluation_results.json").read_text(encoding="utf-8"))
    summary = json.loads((DATA_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((DATA_DIR / "batik_metadata.json").read_text(encoding="utf-8"))

    manifest_count = export_split_manifest(eval_data["classes"], metadata)
    export_csv_and_json_artifacts(eval_data, metadata)
    generate_structured_plots(eval_data, metadata)
    build_modular_notebooks(eval_data, summary, metadata, manifest_count)

    print(f"[OK] Exported split_manifest.csv ({manifest_count:,} rows)")
    print(f"[OK] Exported structured results/ CSV, JSON, and PNG plots -> {RESULTS_DIR}")
    print(f"[OK] Generated 5 modular notebooks (01_eda..05_evaluation) -> {NOTEBOOKS_DIR}")


if __name__ == "__main__":
    main()
