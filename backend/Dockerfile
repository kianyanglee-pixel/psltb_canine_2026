FROM python:3.11-slim

WORKDIR /app

# Install ffmpeg + OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch first (keeps Render image small & fast), then remaining deps
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch torchvision && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure non-root container users (e.g. Hugging Face Spaces) can write temp uploads, outputs, and YOLO cache
ENV MPLCONFIGDIR=/tmp/mpl \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    HF_HOME=/tmp/hf \
    HOME=/tmp
RUN mkdir -p /app/uploads /app/outputs && chmod -R 777 /app/uploads /app/outputs

EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
