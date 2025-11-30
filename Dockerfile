FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEEPLEMMA_BOOKS_DIR=/app/books \
    DEEPLEMMA_PERSIST_DIR=/app/data/chroma \
    DEEPLEMMA_METADATA_PATH=/app/data/metadata.db \
    GEMINI_MODEL_NAME=gemini-1.5-pro-latest \
    GEMINI_EMBEDDING_MODEL_NAME=text-embedding-004

WORKDIR /app

# System dependencies for ocrmypdf, Tesseract (eng+rus+ukr), and DjVu conversion.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus tesseract-ocr-ukr \
        ghostscript qpdf pngquant \
        djvulibre-bin \
        libjpeg-dev zlib1g-dev libpng-dev libtiff-dev \
        libglib2.0-0 libsm6 libxrender1 libxext6 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY DeepLemma ./DeepLemma
COPY README.md .

VOLUME ["/app/books", "/app/data"]

ENTRYPOINT ["python", "-m", "DeepLemma.cli"]
CMD ["--help"]
