"""
05 — Perbandingan Komprehensif Model, Error Analysis & Uji Inferensi
====================================================================
BatikVision: Klasifikasi Motif Batik Indonesia Berbasis Deep Learning
Author: Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)

Membandingkan Custom CNN vs Transfer Learning ResNet50 secara komprehensif
(Accuracy, Precision, Recall, F1-Score, efisiensi) serta menjalankan uji inferensi
langsung pada 5 citra sampel asli Test Set.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from utils.preprocessing import load_image_rgb_224, preprocess_for_resnet50


def run_sample_inference(class_names: list[str], metadata: dict) -> None:
    """Jalankan inferensi langsung menggunakan model terbaik (FP16 TFLite atau Keras)."""
    tflite_path = PROJECT_ROOT / "models" / "batik_resnet50.tflite"
    keras_path = PROJECT_ROOT / "models" / "batik_resnet50.keras"

    if tflite_path.exists():
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter

        interpreter = Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_idx = interpreter.get_input_details()[0]["index"]
        out_idx = interpreter.get_output_details()[0]["index"]

        def predict_fn(batch_np: np.ndarray) -> np.ndarray:
            interpreter.set_tensor(in_idx, batch_np.astype(np.float32))
            interpreter.invoke()
            return interpreter.get_tensor(out_idx)[0]
    else:
        import tensorflow as tf

        best_net = tf.keras.models.load_model(keras_path, compile=False)

        def predict_fn(batch_np: np.ndarray) -> np.ndarray:
            return best_net(batch_np, training=False).numpy()[0]

    print("\n=== UJI INFERENSI 5 SAMPEL TEST SET (RESNET50) ===")
    for cls in class_names:
        img = load_image_rgb_224(PROJECT_ROOT / "static" / "samples" / f"{cls}.jpg")
        x = np.expand_dims(preprocess_for_resnet50(img), axis=0)
        probs = predict_fn(x)
        idx = int(np.argmax(probs))
        pred = class_names[idx]
        info = metadata[pred]
        print(f"Sampel {cls:<18} -> {info['display_name']:<18} ({probs[idx]*100:5.2f}%) | {info['region']}")


def main() -> None:
    df_comp = pd.read_csv(PROJECT_ROOT / "results" / "model_comparison.csv")
    best_model = json.loads((PROJECT_ROOT / "results" / "best_model.json").read_text(encoding="utf-8"))
    metadata = json.loads((PROJECT_ROOT / "data" / "batik_metadata.json").read_text(encoding="utf-8"))
    class_names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))

    print("=== 05. PERBANDINGAN KOMPREHENSIF MODEL — BATIKVISION ===")
    print(df_comp.to_string(index=False))
    print(f"\nModel Terbaik : {best_model['best_model_name']} -> {best_model['model_file']}")

    run_sample_inference(class_names, metadata)

    print("\nVisualisasi evaluasi tersimpan di folder results/:")
    for fname in (
        "model_performance_comparison.png",
        "model_efficiency_comparison.png",
        "confusion_matrices_comparison.png",
    ):
        print(f" - {PROJECT_ROOT / 'results' / fname}")


if __name__ == "__main__":
    main()
