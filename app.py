"""
BatikVision AI Web Application (Flask Backend)
----------------------------------------------
Klasifikasi Motif Batik Indonesia Berbasis Deep Learning
(Custom CNN & Transfer Learning ResNet50)
Author: Muh. Farrell Fawwaz Annaufal (NIM 202510370110283)
"""

from __future__ import annotations

import json
import os
import threading
import time
from io import BytesIO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from utils.preprocessing import (
    load_image_rgb_224,
    preprocess_for_cnn,
    preprocess_for_resnet50,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.jinja_env.auto_reload = True


@app.after_request
def configure_client_cache(response):
    if request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=3600"
    else:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = PROJECT_ROOT / "static" / "samples"

METADATA: dict = json.loads((DATA_DIR / "batik_metadata.json").read_text(encoding="utf-8"))
CLASS_NAMES: list[str] = (
    json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    if (MODELS_DIR / "class_names.json").exists()
    else sorted(METADATA.keys())
)

_MODEL_LOCK = threading.Lock()
_LOADED_PREDICTORS: dict[str, object] = {}


def load_json_safe(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _load_tflite_predictor(tflite_path: Path):
    """Build a thread-safe callable using LiteRT (preferred), tflite-runtime, or tf.lite."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]
    infer_lock = threading.Lock()

    def _run(batch_np: np.ndarray) -> np.ndarray:
        with infer_lock:
            interpreter.set_tensor(in_idx, batch_np.astype(np.float32))
            interpreter.invoke()
            return interpreter.get_tensor(out_idx)[0].copy()

    # Warmup once
    _ = _run(np.zeros((1, 224, 224, 3), dtype=np.float32))
    return _run


def get_predictor(model_key: str):
    """Thread-safe lazy loader returning a numpy-in/numpy-out predictor (LiteRT/TFLite or Keras)."""
    if model_key in _LOADED_PREDICTORS:
        return _LOADED_PREDICTORS[model_key]

    if model_key not in {"resnet50", "custom_cnn"}:
        raise ValueError(f"Model tidak dikenali: {model_key}")

    tflite_path = MODELS_DIR / f"batik_{model_key}.tflite"
    keras_path = MODELS_DIR / f"batik_{model_key}.keras"

    if not tflite_path.exists() and not keras_path.exists():
        raise FileNotFoundError(
            f"File model batik_{model_key} belum ditemukan. Jalankan scripts/train_models.py terlebih dahulu."
        )

    with _MODEL_LOCK:
        if model_key not in _LOADED_PREDICTORS:
            if tflite_path.exists():
                _LOADED_PREDICTORS[model_key] = _load_tflite_predictor(tflite_path)
            else:
                import tensorflow as tf
                from utils.model_architectures import (
                    build_custom_cnn_architecture,
                    build_resnet50_architecture,
                )

                try:
                    model = tf.keras.models.load_model(keras_path, compile=False)
                except Exception:
                    weights_path = MODELS_DIR / f"batik_{model_key}.weights.h5"
                    if not weights_path.exists():
                        raise
                    if model_key == "resnet50":
                        model = build_resnet50_architecture(
                            num_classes=len(CLASS_NAMES), weights=None
                        )
                    else:
                        model = build_custom_cnn_architecture(num_classes=len(CLASS_NAMES))
                    model.load_weights(weights_path)

                @tf.function(
                    input_signature=[tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32)]
                )
                def _compiled_infer(x):
                    return model(x, training=False)

                _ = _compiled_infer(tf.zeros([1, 224, 224, 3], dtype=tf.float32))

                def _run_keras(batch_np: np.ndarray) -> np.ndarray:
                    return _compiled_infer(tf.constant(batch_np, dtype=tf.float32)).numpy()[0]

                _LOADED_PREDICTORS[model_key] = _run_keras
    return _LOADED_PREDICTORS[model_key]


def predict_single_model(img_224, model_key: str) -> dict:
    predictor = get_predictor(model_key)
    if model_key == "resnet50":
        x = preprocess_for_resnet50(img_224)
        model_label = "Transfer Learning ResNet50"
    else:
        x = preprocess_for_cnn(img_224)
        model_label = "Custom CNN"

    batch = np.expand_dims(x, axis=0).astype(np.float32)
    t0 = time.perf_counter()
    probs = predictor(batch)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ranked_indices = np.argsort(probs)[::-1]
    top_idx = int(ranked_indices[0])
    top_class = CLASS_NAMES[top_idx]
    top_prob = float(probs[top_idx])
    meta = METADATA[top_class]

    all_probs = [
        {
            "class_id": CLASS_NAMES[int(i)],
            "display_name": METADATA[CLASS_NAMES[int(i)]]["display_name"],
            "probability": round(float(probs[int(i)]) * 100.0, 2),
        }
        for i in ranked_indices
    ]

    low_confidence_threshold = 65.0

    return {
        "model_key": model_key,
        "model_label": model_label,
        "predicted_class": top_class,
        "display_name": meta["display_name"],
        "confidence": round(top_prob * 100.0, 2),
        "low_confidence": (top_prob * 100.0) < low_confidence_threshold,
        "inference_ms": round(elapsed_ms, 1),
        "region": meta["region"],
        "philosophy": meta["philosophy"],
        "visual_characteristics": meta["visual_characteristics"],
        "traditional_usage": meta["traditional_usage"],
        "palette": meta["palette"],
        "probabilities": all_probs,
    }


@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(_err):
    return jsonify({"error": "Ukuran gambar melebihi batas maksimal 10 MB."}), 413


@app.route("/")
def index():
    evaluation = load_json_safe(MODELS_DIR / "evaluation_results.json")
    dataset_summary = load_json_safe(DATA_DIR / "dataset_summary.json")

    samples = []
    for cls in CLASS_NAMES:
        sample_file = SAMPLES_DIR / f"{cls}.jpg"
        if sample_file.exists():
            samples.append(
                {
                    "id": cls,
                    "display_name": METADATA[cls]["display_name"],
                    "region": METADATA[cls]["region"],
                    "url": f"/static/samples/{cls}.jpg",
                }
            )

    motifs = [
        {
            "id": cls,
            "sample_url": f"/static/samples/{cls}.jpg",
            **METADATA[cls],
        }
        for cls in CLASS_NAMES
    ]

    return render_template(
        "index.html",
        evaluation=evaluation,
        dataset_summary=dataset_summary,
        samples=samples,
        motifs=motifs,
        class_names=CLASS_NAMES,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    mode = request.form.get("model", "resnet50").strip().lower()
    if mode not in {"resnet50", "custom_cnn", "compare"}:
        return jsonify({"error": "Parameter model harus 'resnet50', 'custom_cnn', atau 'compare'."}), 400

    sample_id = request.form.get("sample_id", "").strip()
    img_224 = None
    source_name = ""

    if sample_id:
        if sample_id not in METADATA:
            return jsonify({"error": "ID sampel batik tidak valid."}), 400
        sample_path = SAMPLES_DIR / f"{sample_id}.jpg"
        if not sample_path.exists():
            return jsonify({"error": "File sampel tidak ditemukan."}), 404
        img_224 = load_image_rgb_224(sample_path)
        source_name = f"Sampel: {METADATA[sample_id]['display_name']}"
    else:
        if "image" not in request.files:
            return jsonify({"error": "Mohon unggah file gambar batik (.jpg atau .png)."}), 400
        file = request.files["image"]
        if not file or not file.filename:
            return jsonify({"error": "File gambar belum dipilih."}), 400
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify(
                {"error": "Format file tidak didukung. Gunakan format .jpg, .jpeg, .png, atau .webp."}
            ), 400
        try:
            raw_bytes = file.read()
            img_224 = load_image_rgb_224(BytesIO(raw_bytes))
            source_name = file.filename
        except (UnidentifiedImageError, OSError):
            return jsonify({"error": "File tidak dapat dibaca sebagai gambar yang valid."}), 400

    try:
        if mode == "compare":
            res_out = predict_single_model(img_224, "resnet50")
            cnn_out = predict_single_model(img_224, "custom_cnn")
            return jsonify(
                {
                    "mode": "compare",
                    "source_name": source_name,
                    "primary": res_out,
                    "secondary": cnn_out,
                    "agreement": res_out["predicted_class"] == cnn_out["predicted_class"],
                }
            )
        else:
            pred = predict_single_model(img_224, mode)
            return jsonify(
                {
                    "mode": mode,
                    "source_name": source_name,
                    "primary": pred,
                }
            )
    except Exception as exc:
        return jsonify({"error": f"Gagal melakukan prediksi: {exc}"}), 500


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify(
        {
            "evaluation": load_json_safe(MODELS_DIR / "evaluation_results.json"),
            "dataset_summary": load_json_safe(DATA_DIR / "dataset_summary.json"),
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "app": "BatikVision",
            "classes": CLASS_NAMES,
            "models_available": {
                "resnet50": (MODELS_DIR / "batik_resnet50.tflite").exists()
                or (MODELS_DIR / "batik_resnet50.keras").exists(),
                "custom_cnn": (MODELS_DIR / "batik_custom_cnn.tflite").exists()
                or (MODELS_DIR / "batik_custom_cnn.keras").exists(),
            },
            "models_loaded": list(_LOADED_PREDICTORS.keys()),
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
