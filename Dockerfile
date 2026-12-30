FROM --platform=linux/amd64 python:3.12-slim-bookworm

# Minimal OS runtime libraries for OpenCV / ONNX Runtime CPU / PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Harbor 0.27.0 and harness runtime dependencies (no torch needed for INT8 ONNX OCR)
RUN pip install --no-cache-dir \
    "harbor==0.27.0" \
    "openai>=1.50" \
    "pillow>=10.0" \
    "onnxruntime>=1.18" \
    "rapidocr-onnxruntime>=1.4" \
    "opencv-python-headless>=4.9" \
    "numpy>=1.26" \
    "pypdfium2>=4.30" \
    "pyyaml>=6.0" \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless>=4.9"

WORKDIR /harness

# Copy ONLY the harness source package and offline OCR weights (never COPY kit/ or .env.team)
COPY harness/src/harness /harness/harness
COPY harness/ocr_models /harness/ocr_models

# Ensure non-root grading user (uid 65534) can read all code and OCR weights
RUN chmod -R a+rX /harness

# Enable Round 2 shared-bucket rate limiting (27 RPM / 275K TPM per task, no per-tier 52K pro cap)
ENV VNPT_RATE_LIMIT_MODE=shared \
    VNPT_OCR_MODELS_DIR=/harness/ocr_models \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OPENCV_FOR_THREADS_NUM=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    PYTHONUNBUFFERED=1
