"""
BatikVision — Deep Learning Model Training & Evaluation Script
==============================================================
Judul Proyek : BatikVision: Klasifikasi Motif Batik Indonesia Berbasis Deep Learning
               (Custom CNN & Transfer Learning ResNet50) dengan Deployment Flask
Tema         : Culture (Kebudayaan)
Pengembang   : Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)
Institusi    : Laboratorium Informatika, Universitas Muhammadiyah Malang (UAP Pembelajaran Mesin)

Dataset      : 5.225 citra RGB (224x224 px), 5 kelas motif klasik Indonesia
               - Train      : 5.000 citra (525 asli + 4.475 augmentasi)
               - Validation :   150 citra asli (30 / kelas, tanpa augmentasi)
               - Test       :    75 citra asli (15 / kelas, tanpa augmentasi)
               - Duplikat lintas split: 0 (terverifikasi hash MD5)

Arsitektur   :
  1. Model A — Custom CNN (From Scratch)
     Input (224x224x3) -> [Conv2D + BatchNorm + ReLU + MaxPool] x 4 -> GAP
     -> Dropout(0.45) -> Dense(128, ReLU) -> Dropout(0.30) -> Dense(5, Softmax)
  2. Model B — Transfer Learning ResNet50 (ImageNet)
     Input (224x224x3) -> ResNet50 Backbone (frozen, GAP) -> BatchNorm
     -> Dropout(0.45) -> Dense(256, ReLU) -> BatchNorm -> Dropout(0.30) -> Dense(5, Softmax)

Cara Menjalankan:
  python train_model.py                     # Latih Model A & Model B + evaluasi + grafik
  python train_model.py --model cnn         # Latih Model A (Custom CNN) saja
  python train_model.py --model resnet50    # Latih Model B (ResNet50) saja
  python train_model.py --export-tflite     # Sekaligus ekspor ke FP16 .tflite
  python train_model.py --summary           # Tampilkan ringkasan arsitektur & hasil evaluasi
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from utils.model_architectures import (
    build_custom_cnn_architecture,
    build_resnet50_architecture,
)
from utils.preprocessing import IMAGENET_BGR_MEAN

# ==============================================================================
# Konfigurasi Global & Hyperparameter
# ==============================================================================
DATASET_DIR = PROJECT_ROOT / "data" / "batik_5class_5000"
METADATA_PATH = PROJECT_ROOT / "data" / "batik_metadata.json"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "static" / "plots"
CACHE_DIR = PROJECT_ROOT / "data" / "feature_cache"

CLASSES = [
    "batik_kawung",
    "batik_megamendung",
    "batik_parang",
    "batik_sidomukti",
    "batik_truntum",
]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CNN_EPOCHS = 25
RESNET_HEAD_EPOCHS = 35
SEED = 42

tf.keras.utils.set_random_seed(SEED)


def log(msg: str) -> None:
    print(msg, flush=True)


# ==============================================================================
# 1. Pembuatan & Prapemrosesan Dataset
# ==============================================================================
def load_split_arrays(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Memuat split ('train', 'val', 'test') menjadi array RGB uint8 (N, 224, 224, 3)."""
    images: list[np.ndarray] = []
    labels: list[int] = []
    for class_idx, cls in enumerate(CLASSES):
        folder = DATASET_DIR / split / cls
        if not folder.exists():
            raise FileNotFoundError(
                f"Folder dataset tidak ditemukan: {folder}. "
                "Jalankan `python scripts/prepare_dataset.py` terlebih dahulu."
            )
        for img_path in sorted(folder.glob("*.jpg")):
            with Image.open(img_path) as im:
                images.append(np.asarray(im.convert("RGB").resize(IMG_SIZE), dtype=np.uint8))
            labels.append(class_idx)
    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int32)


def make_cnn_dataset(x_uint8: np.ndarray, y: np.ndarray, training: bool) -> tf.data.Dataset:
    """Pipeline tf.data untuk Model A (rescaling [0, 1])."""
    ds = tf.data.Dataset.from_tensor_slices((x_uint8, y))
    if training:
        ds = ds.shuffle(buffer_size=len(x_uint8), seed=SEED, reshuffle_each_iteration=True)

    def _normalize(img, label):
        return tf.cast(img, tf.float32) / 255.0, label

    return ds.map(_normalize, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def preprocess_batch_resnet50(x_uint8: np.ndarray) -> np.ndarray:
    """Preprocessing ImageNet Caffe untuk ResNet50 (RGB -> BGR, zero-centered)."""
    x = x_uint8[..., ::-1].astype(np.float32)
    x -= IMAGENET_BGR_MEAN
    return x


# ==============================================================================
# 2. Pelatihan Model A — Custom CNN (From Scratch)
# ==============================================================================
def train_custom_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    log("\n" + "=" * 70)
    log("PELATIHAN MODEL A — Custom CNN (From Scratch)")
    log("=" * 70)

    train_ds = make_cnn_dataset(x_train, y_train, training=True)
    val_ds = make_cnn_dataset(x_val, y_val, training=False)
    test_ds = make_cnn_dataset(x_test, y_test, training=False)

    model = build_custom_cnn_architecture(num_classes=NUM_CLASSES)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
        ),
    ]

    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=CNN_EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.time() - t0
    log(f"[Model A] Selesai dilatih dalam {train_seconds:.1f} detik")

    model_path = MODELS_DIR / "batik_custom_cnn.keras"
    model.save(model_path)

    # Pengukuran latensi inferensi per citra
    sample_x = x_test[:1].astype(np.float32) / 255.0
    _ = model(sample_x, training=False)
    t_inf0 = time.time()
    for _ in range(10):
        _ = model(sample_x, training=False)
    latency_ms = ((time.time() - t_inf0) / 10.0) * 1000.0

    val_probs = model.predict(val_ds, verbose=0)
    test_probs = model.predict(test_ds, verbose=0)

    return compute_metrics(
        model_name="Custom CNN",
        y_val=y_val,
        val_probs=val_probs,
        y_test=y_test,
        test_probs=test_probs,
        history=history.history,
        params_total=int(model.count_params()),
        model_size_mb=round(model_path.stat().st_size / (1024 * 1024), 2),
        train_seconds=round(train_seconds, 1),
        latency_ms=round(latency_ms, 2),
    )


# ==============================================================================
# 3. Pelatihan Model B — Transfer Learning ResNet50 (ImageNet)
# ==============================================================================
def extract_resnet50_features(
    backbone: keras.Model,
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ekstraksi fitur 2.048-dimensi dari frozen ResNet50 backbone (GAP)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "resnet50_gap_features.npz"

    if cache_file.exists():
        data = np.load(cache_file)
        if (
            len(data["f_train"]) == len(x_train)
            and len(data["f_val"]) == len(x_val)
            and len(data["f_test"]) == len(x_test)
        ):
            log(f"[Model B] Memuat cache fitur ResNet50 GAP dari {cache_file}")
            return data["f_train"], data["f_val"], data["f_test"]

    def _extract(arr_uint8: np.ndarray, label: str) -> np.ndarray:
        n = len(arr_uint8)
        feats = np.zeros((n, 2048), dtype=np.float32)
        t0 = time.time()
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            batch = preprocess_batch_resnet50(arr_uint8[start:end])
            feats[start:end] = backbone(batch, training=False).numpy()
            if ((start // BATCH_SIZE) + 1) % 25 == 0 or end == n:
                log(f"  [{label}] {end}/{n} citra diekstrak ({time.time() - t0:.1f}s)")
        return feats

    log("[Model B] Mengekstraksi fitur frozen ResNet50 (ImageNet)...")
    f_train = _extract(x_train, "train")
    f_val = _extract(x_val, "val")
    f_test = _extract(x_test, "test")
    np.savez_compressed(cache_file, f_train=f_train, f_val=f_val, f_test=f_test)
    return f_train, f_val, f_test


def train_resnet50_transfer(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    log("\n" + "=" * 70)
    log("PELATIHAN MODEL B — Transfer Learning ResNet50 (ImageNet)")
    log("=" * 70)

    t_total0 = time.time()
    backbone = keras.applications.ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3),
    )
    backbone.trainable = False

    f_train, f_val, f_test = extract_resnet50_features(backbone, x_train, x_val, x_test)

    head_inputs = keras.Input(shape=(2048,), name="resnet50_gap_features")
    h = layers.BatchNormalization(name="head_bn1")(head_inputs)
    h = layers.Dropout(0.45, name="head_dropout1")(h)
    h = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(2e-4),
        name="head_dense",
    )(h)
    h = layers.BatchNormalization(name="head_bn2")(h)
    h = layers.Dropout(0.30, name="head_dropout2")(h)
    head_outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="head_predictions")(h)

    head_model = keras.Model(inputs=head_inputs, outputs=head_outputs, name="ResNet50_Head")
    head_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    y_train_oh = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_val_oh = keras.utils.to_categorical(y_val, NUM_CLASSES)

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
    ]

    history = head_model.fit(
        f_train,
        y_train_oh,
        validation_data=(f_val, y_val_oh),
        batch_size=64,
        epochs=RESNET_HEAD_EPOCHS,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )

    # Gabungkan backbone + classification head menjadi 1 model end-to-end (tanpa Lambda layer)
    full_inputs = keras.Input(shape=(224, 224, 3), name="input_image")
    x = backbone(full_inputs, training=False)
    for layer in head_model.layers[1:]:
        x = layer(x)
    full_model = keras.Model(
        inputs=full_inputs, outputs=x, name="BatikVision_ResNet50_Transfer"
    )
    full_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    full_model.summary()

    train_seconds = time.time() - t_total0
    log(f"[Model B] Selesai dilatih & dirakit dalam {train_seconds:.1f} detik")

    model_path = MODELS_DIR / "batik_resnet50.keras"
    full_model.save(model_path)

    x_val_pre = preprocess_batch_resnet50(x_val)
    x_test_pre = preprocess_batch_resnet50(x_test)

    sample_x = x_test_pre[:1]
    _ = full_model(sample_x, training=False)
    t_inf0 = time.time()
    for _ in range(10):
        _ = full_model(sample_x, training=False)
    latency_ms = ((time.time() - t_inf0) / 10.0) * 1000.0

    val_probs = full_model.predict(x_val_pre, batch_size=BATCH_SIZE, verbose=0)
    test_probs = full_model.predict(x_test_pre, batch_size=BATCH_SIZE, verbose=0)

    return compute_metrics(
        model_name="Transfer Learning ResNet50",
        y_val=y_val,
        val_probs=val_probs,
        y_test=y_test,
        test_probs=test_probs,
        history=history.history,
        params_total=int(full_model.count_params()),
        model_size_mb=round(model_path.stat().st_size / (1024 * 1024), 2),
        train_seconds=round(train_seconds, 1),
        latency_ms=round(latency_ms, 2),
    )


# ==============================================================================
# 4. Perhitungan Metrik Evaluasi & Visualisasi
# ==============================================================================
def compute_metrics(
    model_name: str,
    y_val: np.ndarray,
    val_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    history: dict,
    params_total: int,
    model_size_mb: float,
    train_seconds: float,
    latency_ms: float,
) -> dict:
    val_preds = np.argmax(val_probs, axis=1)
    test_preds = np.argmax(test_probs, axis=1)

    report_test = classification_report(
        y_test, test_preds, target_names=CLASSES, output_dict=True, zero_division=0
    )
    cm_test = confusion_matrix(y_test, test_preds)
    cm_val = confusion_matrix(y_val, val_preds)

    y_holdout = np.concatenate([y_val, y_test])
    holdout_preds = np.concatenate([val_preds, test_preds])
    cm_holdout = confusion_matrix(y_holdout, holdout_preds)

    result = {
        "model_name": model_name,
        "params_total": params_total,
        "model_size_mb": model_size_mb,
        "train_seconds": train_seconds,
        "inference_latency_ms": latency_ms,
        "epochs_trained": len(history["loss"]),
        "test": {
            "num_samples": int(len(y_test)),
            "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
            "precision_macro": round(float(precision_score(y_test, test_preds, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, test_preds, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, test_preds, average="macro", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(y_test, test_preds, average="weighted", zero_division=0)), 4),
            "confusion_matrix": cm_test.tolist(),
            "per_class": {
                cls: {
                    "precision": round(float(report_test[cls]["precision"]), 4),
                    "recall": round(float(report_test[cls]["recall"]), 4),
                    "f1_score": round(float(report_test[cls]["f1-score"]), 4),
                    "support": int(report_test[cls]["support"]),
                }
                for cls in CLASSES
            },
        },
        "val": {
            "num_samples": int(len(y_val)),
            "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
            "f1_macro": round(float(f1_score(y_val, val_preds, average="macro", zero_division=0)), 4),
            "confusion_matrix": cm_val.tolist(),
        },
        "holdout_combined": {
            "num_samples": int(len(y_holdout)),
            "accuracy": round(float(accuracy_score(y_holdout, holdout_preds)), 4),
            "precision_macro": round(float(precision_score(y_holdout, holdout_preds, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_holdout, holdout_preds, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_holdout, holdout_preds, average="macro", zero_division=0)), 4),
            "confusion_matrix": cm_holdout.tolist(),
        },
        "history": {
            k: [round(float(v), 5) for v in vals] for k, vals in history.items()
        },
    }

    log(
        f"\n>>> [{model_name}] "
        f"Test Acc: {result['test']['accuracy']*100:.2f}% | Test F1: {result['test']['f1_macro']:.4f} | "
        f"Val Acc: {result['val']['accuracy']*100:.2f}% | Holdout(225): {result['holdout_combined']['accuracy']*100:.2f}%"
    )
    return result


def generate_evaluation_plots(cnn_metrics: dict, res_metrics: dict, metadata: dict) -> None:
    """Membuat grafik Training Accuracy, Training Loss, dan Confusion Matrix ke results/ & static/plots/."""
    from scripts.train_models import generate_evaluation_plots as _gen_plots

    _gen_plots(cnn_metrics, res_metrics, metadata)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for fname in (
        "training_accuracy.png",
        "training_loss.png",
        "confusion_matrices_comparison.png",
    ):
        src = PLOTS_DIR / fname
        if src.exists():
            (RESULTS_DIR / fname).write_bytes(src.read_bytes())


def print_saved_summary() -> None:
    """Menampilkan arsitektur dan ringkasan hasil pelatihan tersimpan tanpa melatih ulang."""
    cnn = build_custom_cnn_architecture(num_classes=NUM_CLASSES)
    res = build_resnet50_architecture(num_classes=NUM_CLASSES, weights=None)
    eval_path = MODELS_DIR / "evaluation_results.json"

    log("=" * 70)
    log("BATIKVISION — RINGKASAN MODEL & HASIL EVALUASI")
    log("Pengembang : Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)")
    log("=" * 70)
    log(f"Model A (Custom CNN)          : {cnn.count_params():>10,} parameter")
    log(f"Model B (ResNet50 Transfer)   : {res.count_params():>10,} parameter")

    if eval_path.exists():
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        for key, label in (("custom_cnn", "Custom CNN"), ("resnet50", "Transfer Learning ResNet50")):
            m = data["models"][key]
            log(
                f"\n[{label}]\n"
                f"  Test Accuracy (75 asli)    : {m['test']['accuracy']*100:.2f}% | Macro F1: {m['test']['f1_macro']:.4f}\n"
                f"  Val Accuracy (150 asli)    : {m['val']['accuracy']*100:.2f}%\n"
                f"  Holdout Gabungan (225)     : {m['holdout_combined']['accuracy']*100:.2f}%\n"
                f"  Ukuran Model (.keras)      : {m['model_size_mb']} MB"
            )
        log(f"\nModel Terbaik                : {data['best_model']}")
    else:
        log("\nBelum ada hasil evaluasi tersimpan. Jalankan `python train_model.py` untuk melatih.")


# ==============================================================================
# 5. Entry Point Utama
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pelatihan & Evaluasi Model Deep Learning BatikVision (Custom CNN & ResNet50)"
    )
    parser.add_argument(
        "--model",
        choices=["all", "cnn", "resnet50"],
        default="all",
        help="Pilih model yang dilatih: 'all' (default), 'cnn', atau 'resnet50'.",
    )
    parser.add_argument(
        "--export-tflite",
        action="store_true",
        help="Otomatis ekspor model hasil training ke format FP16 .tflite.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Tampilkan ringkasan arsitektur & metrik evaluasi tersimpan tanpa melatih ulang.",
    )
    args = parser.parse_args()

    if args.summary:
        print_saved_summary()
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    eval_path = MODELS_DIR / "evaluation_results.json"

    existing_models: dict = {}
    if eval_path.exists():
        existing_models = json.loads(eval_path.read_text(encoding="utf-8")).get("models", {})

    log("Memuat 5.225 citra batik terstandarisasi 224x224 RGB...")
    x_train, y_train = load_split_arrays("train")
    x_val, y_val = load_split_arrays("val")
    x_test, y_test = load_split_arrays("test")
    log(f"Dimensi data -> train: {x_train.shape}, val: {x_val.shape}, test: {x_test.shape}")

    (MODELS_DIR / "class_names.json").write_text(json.dumps(CLASSES, indent=2), encoding="utf-8")

    if args.model in ("all", "cnn"):
        existing_models["custom_cnn"] = train_custom_cnn(
            x_train, y_train, x_val, y_val, x_test, y_test
        )

    if args.model in ("all", "resnet50"):
        existing_models["resnet50"] = train_resnet50_transfer(
            x_train, y_train, x_val, y_val, x_test, y_test
        )

    best_key = "resnet50"
    if "custom_cnn" in existing_models and "resnet50" in existing_models:
        best_key = (
            "resnet50"
            if existing_models["resnet50"]["test"]["f1_macro"]
            >= existing_models["custom_cnn"]["test"]["f1_macro"]
            else "custom_cnn"
        )

    evaluation_payload = {
        "classes": CLASSES,
        "display_names": [metadata[c]["display_name"] for c in CLASSES],
        "best_model": best_key,
        "dataset_splits": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
            "total": int(len(y_train) + len(y_val) + len(y_test)),
        },
        "models": existing_models,
    }
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    if "custom_cnn" in existing_models and "resnet50" in existing_models:
        generate_evaluation_plots(
            existing_models["custom_cnn"], existing_models["resnet50"], metadata
        )

    if args.export_tflite:
        from scripts.export_tflite import main as export_tflite_main

        export_tflite_main()

    log("\nPelatihan & evaluasi BatikVision selesai!")


if __name__ == "__main__":
    main()
