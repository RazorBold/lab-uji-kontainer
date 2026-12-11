# Lab uji kontainer: aplikasi Gradio di port 7860, jalan di CPU.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    IN_DOCKER=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# library sistem yang dibutuhkan OpenCV
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch versi CPU dulu (jauh lebih kecil dari versi CUDA), baru paket lain
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py label_store.py predict.py ./
COPY runs/ runs/
COPY configs/ configs/

EXPOSE 7860
CMD ["python", "app.py"]
