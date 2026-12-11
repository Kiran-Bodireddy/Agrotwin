FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/app/.cache/torch \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MAX_CACHED_RUNS=3

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first so Ultralytics does not pull multi-GB CUDA packages
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt && \
    pip uninstall -y opencv-python >/dev/null 2>&1 || true && \
    pip install --no-cache-dir --force-reinstall "opencv-python-headless>=4.8.0"

# Pre-cache MobileNetV3-Small weights used by the Tomato Domain Gate
RUN python -c "import torchvision.models as m; m.mobilenet_v3_small(weights=m.MobileNet_V3_Small_Weights.DEFAULT)"

COPY config.py studio_server.py ./
COPY src ./src
COPY web ./web
COPY models ./models

EXPOSE 10000

CMD ["python", "studio_server.py"]
