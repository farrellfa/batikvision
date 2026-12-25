# Render Free Tier (512 MB RAM) & Universal Production Docker Image for BatikVision
# Uses Google AI Edge LiteRT (ai-edge-litert) + FP16 TFLite models -> ~130 MB RAM total!
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=10000

WORKDIR /app

# C++ & OpenMP runtime libraries required by LiteRT & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libc++1 \
    libc++abi1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Lean production dependencies (fits easily within Render Free 512 MB RAM)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    flask>=3.0.0 \
    gunicorn>=22.0.0 \
    ai-edge-litert \
    numpy>=1.26.0 \
    pillow>=10.0.0

# Copy web app, UI assets, metadata, plots, results, and compact TFLite models
COPY app.py .
COPY utils ./utils
COPY templates ./templates
COPY static ./static
COPY data/batik_metadata.json ./data/batik_metadata.json
COPY data/dataset_summary.json ./data/dataset_summary.json
COPY models/class_names.json ./models/class_names.json
COPY models/evaluation_results.json ./models/evaluation_results.json
COPY models/batik_custom_cnn.tflite ./models/batik_custom_cnn.tflite
COPY models/batik_resnet50.tflite ./models/batik_resnet50.tflite
COPY results ./results

# Build-time verification: confirm LiteRT loads both FP16 TFLite models cleanly
RUN python -c "from ai_edge_litert.interpreter import Interpreter; \
    [Interpreter(model_path=p).allocate_tensors() for p in ('models/batik_custom_cnn.tflite', 'models/batik_resnet50.tflite')]; \
    print('LiteRT + Both BatikVision TFLite Models Verified OK')"

RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 10000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 120 app:app"]
