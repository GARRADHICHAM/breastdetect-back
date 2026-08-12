FROM python:3.10-slim

WORKDIR /app

# System libs needed by opencv-python-headless / matplotlib / scikit-image
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY . .

# Bake the segmentation model weights into the image at build time, so
# container restarts don't re-download ~373MB from Google Drive on every
# cold start. (Same GDRIVE_FILE_ID used in routers/images.py.)
RUN mkdir -p routers/modele && \
    python -c "import gdown; gdown.download('https://drive.google.com/uc?id=1j2wWmGPQ9iT6O_DbEU8W3IvfcKbc5wCn', 'routers/modele/unet_mammography_best_model.h5', quiet=False)"

# Cloud Run injects the PORT env var (defaults to 8080) and requires the
# container to listen on it — shell form so ${PORT} actually expands.
ENV PORT=8080
EXPOSE 8080

CMD uvicorn main:app --host 0.0.0.0 --port ${PORT}
