"""End-to-end automated verification tests for BatikVision Flask AI Web App."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from app import CLASS_NAMES, app  # noqa: E402


def main() -> None:
    client = app.test_client()

    # 1. GET /
    r = client.get("/")
    assert r.status_code == 200, f"GET / failed: {r.status_code}"
    html = r.get_data(as_text=True)
    for token in (
        "BatikVision",
        "100.00%",
        "93.33%",
        "nusantara-canvas",
        "cursor-ring",
        "magnetic-btn",
        "spotlight-card",
        "tilt-card",
        "data-reveal",
        "sticky-header",
        "dropdown-menu",
        "back-to-top",
        "quiz-options",
        "motif-modal",
        "lightbox-modal",
        "nusantara_bg.jpg",
        "pinned-stage",
        "horizontal-sticky",
        "data-parallax-speed",
    ):
        assert token in html, f"Missing expected UI/UX token in HTML: {token}"
    print("[PASS] GET / -> 200 OK (Liquid Glass + all 10 UI/UX features verified)", flush=True)

    # Check static JS, CSS & Nusantara wallpaper served cleanly
    for asset in (
        "/static/css/style.css",
        "/static/js/nusantara_bg.js",
        "/static/js/app.js",
        "/static/images/nusantara_bg.jpg",
    ):
        ra = client.get(asset)
        assert ra.status_code == 200, f"Asset missing: {asset}"
    print("[PASS] Static CSS, JS & Nusantara wallpaper served HTTP 200", flush=True)

    # 2. GET /health & /api/metrics
    r = client.get("/health")
    health_data = r.get_json()
    assert r.status_code == 200 and health_data["status"] == "ok"
    assert health_data["models_available"]["resnet50"] is True
    assert health_data["models_available"]["custom_cnn"] is True

    r = client.get("/api/metrics")
    metrics_data = r.get_json()
    assert r.status_code == 200 and metrics_data["evaluation"]["best_model"] == "resnet50"
    print("[PASS] GET /health & /api/metrics -> 200 OK", flush=True)

    # 3. POST /api/predict across all 5 real test samples in compare mode (tests BOTH models)
    for cls in CLASS_NAMES:
        r = client.post("/api/predict", data={"model": "compare", "sample_id": cls})
        assert r.status_code == 200, f"Sample {cls} failed: {r.get_data(as_text=True)}"
        payload = r.get_json()
        p = payload["primary"]
        s = payload["secondary"]
        assert p["predicted_class"] == cls, f"ResNet50 missed {cls}: got {p['predicted_class']}"
        print(
            f"[PASS] Sample {cls:<18} | ResNet50: {p['display_name']:<17} "
            f"({p['confidence']:5.2f}%, {p['inference_ms']:5.1f}ms) | "
            f"CNN: {s['display_name']:<17} ({s['confidence']:5.2f}%, {s['inference_ms']:4.1f}ms)",
            flush=True,
        )

    # 4. POST /api/predict with real multipart file upload (.jpg)
    sample_path = PROJECT_ROOT / "static" / "samples" / "batik_megamendung.jpg"
    sample_bytes = sample_path.read_bytes()
    r = client.post(
        "/api/predict",
        data={
            "model": "resnet50",
            "image": (io.BytesIO(sample_bytes), "upload_megamendung.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, f"Multipart upload failed: {r.get_data(as_text=True)}"
    p = r.get_json()["primary"]
    assert p["predicted_class"] == "batik_megamendung" and "Cirebon" in p["region"]
    print(
        f"[PASS] Multipart upload (.jpg) -> {p['display_name']} "
        f"({p['confidence']}%) — {p['region']}",
        flush=True,
    )

    # 5. Negative test: invalid extension (.txt)
    r = client.post(
        "/api/predict",
        data={"model": "resnet50", "image": (io.BytesIO(b"hello"), "bad.txt")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400
    print("[PASS] Invalid file (.txt) cleanly rejected with HTTP 400", flush=True)

    # 6. Check all static plot files exist and are served HTTP 200
    for plot_name in (
        "dataset_distribution.png",
        "sample_augmentations.png",
        "model_performance_comparison.png",
        "model_efficiency_comparison.png",
        "cnn_accuracy_loss.png",
        "resnet50_accuracy_loss.png",
        "confusion_matrices_comparison.png",
    ):
        r = client.get(f"/static/plots/{plot_name}")
        assert r.status_code == 200, f"Missing plot: {plot_name}"
    print("[PASS] All 7 evaluation & efficiency plots served HTTP 200", flush=True)

    print("\nALL FLASK END-TO-END VERIFICATION TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
