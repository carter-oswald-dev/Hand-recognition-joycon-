FROM python:3.11-slim

WORKDIR /app

# System deps for Pillow (image loading) -- kept minimal
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# CPU-only torch wheel -- much smaller than default (no CUDA libs bundled)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir flask pillow

COPY model.py dataset.py server.py ./
COPY templates ./templates

# data/ is mounted as a volume at runtime, not baked into the image
RUN mkdir -p /app/data

EXPOSE 5000

CMD ["python", "server.py"]
