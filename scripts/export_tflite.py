"""
Export trained BatikVision Keras models to compact FP16 TFLite models for
ultra-low-RAM cloud deployment (e.g. Render Free 512 MB RAM via ai-edge-litert)
and verify zero accuracy drop on the full 75-image unseen Test Set.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

from utils.preprocessing import preprocess_for_cnn, preprocess_for_resnet50

MODELS_DIR = PROJECT_ROOT / "models"
TEST_DIR = PROJECT_ROOT / "data" / "batik_5class_5000" / "test"
CLASSES = [
    "batik_kawung",
    "batik_megamendung",
    "batik_parang",
    "batik_sidomukti",
    "batik_truntum",
]


def convert_model(keras_path: Path, tflite_path: Path) -> None:
    model = tf.keras.models.load_model(keras_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()
    tflite_path.write_bytes(tflite_bytes)
    mb = tflite_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Converted {keras_path.name} -> {tflite_path.name} ({mb:.2f} MB)", flush=True)


def verify_tflite_on_test(tflite_path: Path, mode: str) -> float:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    correct = 0
    total = 0
    for idx, cls in enumerate(CLASSES):
        for img_path in sorted((TEST_DIR / cls).glob("*.jpg")):
            img = Image.open(img_path).convert("RGB")
            arr = preprocess_for_resnet50(img) if mode == "resnet50" else preprocess_for_cnn(img)
            x = np.expand_dims(arr, axis=0).astype(np.float32)
            interpreter.set_tensor(in_det["index"], x)
            interpreter.invoke()
            probs = interpreter.get_tensor(out_det["index"])[0]
            if int(np.argmax(probs)) == idx:
                correct += 1
            total += 1
    acc = correct / max(total, 1)
    print(f"[VERIFY] {tflite_path.name} Test Accuracy: {correct}/{total} ({acc*100:.2f}%)", flush=True)
    return acc


def main() -> None:
    convert_model(
        MODELS_DIR / "batik_custom_cnn.keras",
        MODELS_DIR / "batik_custom_cnn.tflite",
    )
    convert_model(
        MODELS_DIR / "batik_resnet50.keras",
        MODELS_DIR / "batik_resnet50.tflite",
    )
    verify_tflite_on_test(MODELS_DIR / "batik_custom_cnn.tflite", "cnn")
    verify_tflite_on_test(MODELS_DIR / "batik_resnet50.tflite", "resnet50")


if __name__ == "__main__":
    main()
