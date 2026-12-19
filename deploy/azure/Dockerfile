# The receipt demo (demo/server.py) on CPU: the round-5 model (SmolVLM-256M + RapidOCR row text), in fp32.
# Built from the context that deploy/azure/deploy.sh assembles (only the files the demo needs, model weights included).
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=2 \
    RAPIDOCR_THREADS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Model environment: CPU-only torch (the PyPI wheel would pull in CUDA), the rest pinned to requirements.txt.
COPY deploy/azure/requirements-server.txt requirements.txt /tmp/
RUN python -m venv .venv \
    && .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && .venv/bin/pip install -r /tmp/requirements-server.txt -c /tmp/requirements.txt

# OCR environment, separate as on the Mac (demo/server.py runs .venv-ocr/bin/python demo/rapidocr_rows.py).
COPY deploy/azure/requirements-ocr.txt /tmp/
RUN python -m venv .venv-ocr && .venv-ocr/bin/pip install -r /tmp/requirements-ocr.txt

COPY models/ models/
COPY src/ src/
COPY splits/ splits/
COPY test/ test/
COPY ocr_dataset/ ocr_dataset/
COPY demo/ demo/

# Download RapidOCR's models into the image now, not on the first upload.
RUN .venv-ocr/bin/python demo/rapidocr_rows.py test/receipt_images/receipt1.jpg > /dev/null

RUN useradd --create-home --uid 1000 app && mkdir -p demo/uploads && chown app demo/uploads
USER app

EXPOSE 8000
CMD [".venv/bin/python", "demo/server.py", "--model", "models/ft/full256_rapidocr_2560_5ep/epoch4", \
     "--device", "cpu", "--dtype", "fp32", "--host", "0.0.0.0", "--port", "8000", \
     "--where", "Azure Container Apps", "--upload-ttl", "30"]
