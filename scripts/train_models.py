"""
BatikVision - Deep Learning Training & Evaluation Pipeline
----------------------------------------------------------
Trains and evaluates two distinct Deep Learning architectures on the 5,225-image
Indonesian Batik dataset (5 classes, 224x224 RGB):
  1. Model A: Custom CNN (Conv2D + BatchNorm + ReLU + MaxPool -> GAP -> Dropout -> Dense -> Softmax)
  2. Model B: Transfer Learning ResNet50 (ImageNet Backbone -> GAP -> BatchNorm/Dropout -> Dense -> Softmax)

Usage:
  python scripts/train_models.py --only all       # Train both + generate all plots
  python scripts/train_models.py --only cnn       # Train Model A only
  python scripts/train_models.py --only resnet50  # Train Model B only + generate plots if CNN exists
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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

from utils.model_architectures import build_custom_cnn_architecture
from utils.preprocessing import IMAGENET_BGR_MEAN

DATASET_DIR = PROJECT_ROOT / "data" / "batik_5class_5000"
METADATA_PATH = PROJECT_ROOT / "data" / "batik_metadata.json"
MODELS_DIR = PROJECT_ROOT / "models"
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
BATCH_SIZE = 32
SEED = 42

tf.keras.utils.set_random_seed(SEED)


def log(msg: str) -> None:
    print(msg, flush=True)


def load_split_arrays(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a split ('train', 'val', 'test') into uint8 numpy arrays (N, 224, 224, 3) and int labels."""
    images: list[np.ndarray] = []
    labels: list[int] = []
    for class_idx, cls in enumerate(CLASSES):
        folder = DATASET_DIR / split / cls
        for img_path in sorted(folder.glob("*.jpg")):
            with Image.open(img_path) as im:
                images.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
            labels.append(class_idx)
    x = np.stack(images, axis=0)
    y = np.asarray(labels, dtype=np.int32)
    return x, y


def make_cnn_dataset(x_uint8: np.ndarray, y: np.ndarray, training: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((x_uint8, y))
    if training:
        ds = ds.shuffle(buffer_size=len(x_uint8), seed=SEED, reshuffle_each_iteration=True)

    def _map(img, label):
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def preprocess_batch_resnet(x_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB batch (N, 224, 224, 3) to float32 BGR zero-centered (ResNet50 Caffe)."""
    x = x_uint8[..., ::-1].astype(np.float32)
    x -= IMAGENET_BGR_MEAN
    return x


def build_custom_cnn() -> keras.Model:
    model = build_custom_cnn_architecture(num_classes=NUM_CLASSES)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def train_custom_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    log("\n" + "=" * 68)
    log("TRAINING MODEL A: Custom CNN")
    log("=" * 68)

    train_ds = make_cnn_dataset(x_train, y_train, training=True)
    val_ds = make_cnn_dataset(x_val, y_val, training=False)
    test_ds = make_cnn_dataset(x_test, y_test, training=False)

    model = build_custom_cnn()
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
        epochs=25,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.time() - t0
    log(f"[Model A] Finished training in {train_seconds:.1f}s")

    model_path = MODELS_DIR / "batik_custom_cnn.keras"
    weights_path = MODELS_DIR / "batik_custom_cnn.weights.h5"
    model.save(model_path)
    model.save_weights(weights_path)

    # Benchmark single-image inference latency
    sample_x = (x_test[:1].astype(np.float32)) / 255.0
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


def extract_resnet50_features(
    backbone: keras.Model,
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 2048-dim GlobalAveragePooling features from frozen ImageNet ResNet50 backbone."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "resnet50_gap_features.npz"

    if cache_file.exists():
        log(f"[Model B] Loading cached ResNet50 GAP features from {cache_file}")
        data = np.load(cache_file)
        if (
            len(data["f_train"]) == len(x_train)
            and len(data["f_val"]) == len(x_val)
            and len(data["f_test"]) == len(x_test)
        ):
            return data["f_train"], data["f_val"], data["f_test"]

    def _extract(arr_uint8: np.ndarray, label: str) -> np.ndarray:
        n = len(arr_uint8)
        feats = np.zeros((n, 2048), dtype=np.float32)
        t0 = time.time()
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            batch = preprocess_batch_resnet(arr_uint8[start:end])
            out = backbone(batch, training=False).numpy()
            feats[start:end] = out
            if ((start // BATCH_SIZE) + 1) % 25 == 0 or end == n:
                elapsed = time.time() - t0
                log(f"  [{label}] {end}/{n} images extracted ({elapsed:.1f}s)")
        return feats

    log("[Model B] Extracting frozen ResNet50 (ImageNet) GAP features...")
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
    log("\n" + "=" * 68)
    log("TRAINING MODEL B: Transfer Learning ResNet50 (ImageNet)")
    log("=" * 68)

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
        epochs=35,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )

    # Assemble clean end-to-end ResNet50 model (zero Lambda layers)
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
    log(f"[Model B] Finished training & assembly in {train_seconds:.1f}s")

    model_path = MODELS_DIR / "batik_resnet50.keras"
    weights_path = MODELS_DIR / "batik_resnet50.weights.h5"
    full_model.save(model_path)
    full_model.save_weights(weights_path)

    log("[Model B] Verifying end-to-end full_model inference on val & test images...")
    x_val_pre = preprocess_batch_resnet(x_val)
    x_test_pre = preprocess_batch_resnet(x_test)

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
        f"Val Acc: {result['val']['accuracy']*100:.2f}% | Holdout(225) Acc: {result['holdout_combined']['accuracy']*100:.2f}%"
    )
    return result


def generate_evaluation_plots(cnn_metrics: dict, res_metrics: dict, metadata: dict) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    short_labels = [metadata[c]["display_name"].replace("Batik ", "") for c in CLASSES]

    # 1. Training & Validation Accuracy Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#FAF6F0")
    for ax, m, title, color_tr, color_va in [
        (axes[0], cnn_metrics, "Model A — Custom CNN", "#8D5524", "#D4A359"),
        (axes[1], res_metrics, "Model B — Transfer Learning ResNet50", "#1B3B6F", "#4A90D9"),
    ]:
        ax.set_facecolor("#FFFFFF")
        epochs = range(1, len(m["history"]["accuracy"]) + 1)
        ax.plot(epochs, [v * 100 for v in m["history"]["accuracy"]], label="Training Accuracy", color=color_tr, linewidth=2.4, marker="o", markersize=3.5)
        ax.plot(epochs, [v * 100 for v in m["history"]["val_accuracy"]], label="Validation Accuracy", color=color_va, linewidth=2.4, linestyle="--", marker="s", markersize=3.5)
        ax.set_title(title, fontsize=12, fontweight="bold", color="#2B1D14", pad=10)
        ax.set_xlabel("Epoch", fontsize=10, color="#2B1D14")
        ax.set_ylabel("Accuracy (%)", fontsize=10, color="#2B1D14")
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True)
    fig.suptitle("Grafik Training & Validation Accuracy: Custom CNN vs ResNet50", fontsize=13.5, fontweight="bold", color="#2B1D14", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "training_accuracy.png", dpi=160)
    plt.close(fig)

    # 2. Training & Validation Loss Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#FAF6F0")
    for ax, m, title, color_tr, color_va in [
        (axes[0], cnn_metrics, "Model A — Custom CNN", "#8D5524", "#C62828"),
        (axes[1], res_metrics, "Model B — Transfer Learning ResNet50", "#1B3B6F", "#E65100"),
    ]:
        ax.set_facecolor("#FFFFFF")
        epochs = range(1, len(m["history"]["loss"]) + 1)
        ax.plot(epochs, m["history"]["loss"], label="Training Loss", color=color_tr, linewidth=2.4, marker="o", markersize=3.5)
        ax.plot(epochs, m["history"]["val_loss"], label="Validation Loss", color=color_va, linewidth=2.4, linestyle="--", marker="s", markersize=3.5)
        ax.set_title(title, fontsize=12, fontweight="bold", color="#2B1D14", pad=10)
        ax.set_xlabel("Epoch", fontsize=10, color="#2B1D14")
        ax.set_ylabel("Loss", fontsize=10, color="#2B1D14")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=True)
    fig.suptitle("Grafik Training & Validation Loss: Custom CNN vs ResNet50", fontsize=13.5, fontweight="bold", color="#2B1D14", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "training_loss.png", dpi=160)
    plt.close(fig)

    # 3. Confusion Matrices (Test Set)
    def _draw_cm(ax, cm_arr, title, cmap_name):
        ax.imshow(cm_arr, interpolation="nearest", cmap=cmap_name)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#2B1D14", pad=10)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=9.5, color="#2B1D14")
        ax.set_yticklabels(short_labels, fontsize=9.5, color="#2B1D14")
        ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold", color="#2B1D14")
        ax.set_ylabel("True Label", fontsize=10, fontweight="bold", color="#2B1D14")
        thresh = cm_arr.max() / 2.0
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(
                    j,
                    i,
                    f"{cm_arr[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white" if cm_arr[i, j] > thresh else "#2B1D14",
                )

    cm_cnn = np.array(cnn_metrics["test"]["confusion_matrix"])
    cm_res = np.array(res_metrics["test"]["confusion_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#FAF6F0")
    _draw_cm(
        axes[0],
        cm_cnn,
        f"Custom CNN (Test Acc: {cnn_metrics['test']['accuracy']*100:.2f}%)",
        "YlOrBr",
    )
    _draw_cm(
        axes[1],
        cm_res,
        f"ResNet50 Transfer (Test Acc: {res_metrics['test']['accuracy']*100:.2f}%)",
        "Blues",
    )
    fig.suptitle("Confusion Matrix pada Test Set (75 Citra Asli Tidak Terlihat)", fontsize=13.5, fontweight="bold", color="#2B1D14", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "confusion_matrices_comparison.png", dpi=160)
    plt.close(fig)

    for cm_arr, filename, title, cmap_name in [
        (cm_cnn, "confusion_matrix_cnn.png", f"Confusion Matrix — Custom CNN (Acc: {cnn_metrics['test']['accuracy']*100:.2f}%)", "YlOrBr"),
        (cm_res, "confusion_matrix_resnet50.png", f"Confusion Matrix — ResNet50 Transfer Learning (Acc: {res_metrics['test']['accuracy']*100:.2f}%)", "Blues"),
    ]:
        fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=160)
        fig.patch.set_facecolor("#FAF6F0")
        _draw_cm(ax, cm_arr, title, cmap_name)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / filename, dpi=160)
        plt.close(fig)

    # 4. Model Comparison Grouped Bar Chart
    metric_names = ["Accuracy", "Precision\n(Macro)", "Recall\n(Macro)", "F1-Score\n(Macro)"]
    cnn_vals = [
        cnn_metrics["test"]["accuracy"] * 100,
        cnn_metrics["test"]["precision_macro"] * 100,
        cnn_metrics["test"]["recall_macro"] * 100,
        cnn_metrics["test"]["f1_macro"] * 100,
    ]
    res_vals = [
        res_metrics["test"]["accuracy"] * 100,
        res_metrics["test"]["precision_macro"] * 100,
        res_metrics["test"]["recall_macro"] * 100,
        res_metrics["test"]["f1_macro"] * 100,
    ]

    x = np.arange(len(metric_names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=160)
    fig.patch.set_facecolor("#FAF6F0")
    ax.set_facecolor("#FFFFFF")
    r1 = ax.bar(x - w / 2, cnn_vals, w, label="Model A: Custom CNN", color="#B67E3A")
    r2 = ax.bar(x + w / 2, res_vals, w, label="Model B: Transfer Learning ResNet50", color="#1B3B6F")

    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#2B1D14",
            )

    ax.set_title("Perbandingan Metrik Evaluasi Test Set: Custom CNN vs ResNet50", fontsize=13, fontweight="bold", color="#2B1D14", pad=32)
    ax.set_ylabel("Skor (%)", fontsize=11, color="#2B1D14")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10.5, fontweight="bold", color="#2B1D14")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=10)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison_metrics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BatikVision Deep Learning Models")
    parser.add_argument("--only", choices=["all", "cnn", "resnet50"], default="all")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    eval_path = MODELS_DIR / "evaluation_results.json"

    existing_models: dict = {}
    if eval_path.exists():
        existing_payload = json.loads(eval_path.read_text(encoding="utf-8"))
        existing_models = existing_payload.get("models", {})

    log("Loading 5,225 preprocessed 224x224 batik images into memory...")
    x_train, y_train = load_split_arrays("train")
    x_val, y_val = load_split_arrays("val")
    x_test, y_test = load_split_arrays("test")
    log(f"Loaded shapes -> train: {x_train.shape}, val: {x_val.shape}, test: {x_test.shape}")

    (MODELS_DIR / "class_names.json").write_text(
        json.dumps(CLASSES, indent=2), encoding="utf-8"
    )

    if args.only in ("all", "cnn"):
        existing_models["custom_cnn"] = train_custom_cnn(
            x_train, y_train, x_val, y_val, x_test, y_test
        )

    if args.only in ("all", "resnet50"):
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
        log("\n" + "=" * 68)
        log("ALL TRAINING, EVALUATION & PLOTS COMPLETE!")
        cnn_m = existing_models["custom_cnn"]
        res_m = existing_models["resnet50"]
        log(f"Custom CNN  -> Test Acc: {cnn_m['test']['accuracy']*100:.2f}% | F1: {cnn_m['test']['f1_macro']:.4f}")
        log(f"ResNet50    -> Test Acc: {res_m['test']['accuracy']*100:.2f}% | F1: {res_m['test']['f1_macro']:.4f}")
        log(f"Best Model  -> {best_key}")
        log("=" * 68)
    else:
        log(f"Saved partial evaluation results to {eval_path}")


if __name__ == "__main__":
    main()
