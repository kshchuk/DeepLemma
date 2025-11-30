# DeepLemma Library

DeepLemma Library is a local RAG application for semantic search and explanation across a personal collection of technical books (PDF and DjVu) in English, Ukrainian. It extracts text (with OCR when required), builds embeddings in a local ChromaDB store, constructs a knowledge graph with LlamaIndex, and answers questions with cited pages plus prerequisite concepts.

## Features
- OCR-aware ingestion for PDF and DjVu (PyMuPDF + ocrmypdf + ddjvu).
- Local persistent vector index (ChromaDB) and knowledge graph (LlamaIndex).
- Gemini 3.0 as the reasoning model with Gemini embeddings.
- CLI for ingestion, querying, and graph inspection.

## Prerequisites
- macOS with Python 3.11+.
- Google AI API key exported as `GOOGLE_API_KEY`.
- System tools (native install):
  - `ddjvu` for DjVu → PDF (`brew install djvulibre`)
  - `ocrmypdf` and `tesseract` with languages eng+rus+ukr (`brew install ocrmypdf tesseract`)
  - (recommended) `qpdf` / `ghostscript` for PDF fixes during OCR (`brew install qpdf ghostscript`)
- System tools (Docker image already includes):
  - `djvulibre-bin`, `ocrmypdf`, `tesseract-ocr-eng`, `tesseract-ocr-rus`, `tesseract-ocr-ukr`, `ghostscript`, `qpdf`, `pngquant`, and required image libraries.

## Setup
```bash
# Create and activate environment
conda create -n deeplemma python=3.11 -y
conda activate deeplemma

# Install Python dependencies
pip install -r requirements.txt
```

Export your Gemini key:
```bash
export GOOGLE_API_KEY="your-key-here"
```

## Usage
Create local folders for data and books at the project root:
```bash
mkdir -p data books
```

Ingest a folder of books (PDF/DjVu):
```bash
python -m DeepLemma.cli ingest ./books
```

Ask a question:
```bash
python -m DeepLemma.cli ask "Give the proof of Browder's fixed point theorem and list prerequisites."
```

Inspect related concepts in the knowledge graph:
```bash
python -m DeepLemma.cli inspect-graph "spectral theorem"
```

## Docker
Build the image (run from project root):
```bash
docker build -t deeplemma .
```

Run ingestion with mounted books/data and your API key:
```bash
docker run --rm \
  -e GOOGLE_API_KEY=$GOOGLE_API_KEY \
  -v $(pwd)/books:/app/books \
  -v $(pwd)/data:/app/data \
  deeplemma ingest /app/books
```

Ask a question via Docker:
```bash
docker run --rm \
  -e GOOGLE_API_KEY=$GOOGLE_API_KEY \
  -v $(pwd)/books:/app/books \
  -v $(pwd)/data:/app/data \
  deeplemma ask "Explain the spectral theorem for bounded self-adjoint operators"
```

Compose option:
```bash
docker compose run --rm deeplemma ask "Explain the spectral theorem"
```

## Configuration
Environment variables (optional overrides):
- `DEEPLEMMA_BOOKS_DIR` – default books directory.
- `DEEPLEMMA_PERSIST_DIR` – ChromaDB persistence directory (`./data/chroma` by default).
- `DEEPLEMMA_METADATA_PATH` – metadata SQLite path (`./data/metadata.db` by default).
- `GEMINI_MODEL_NAME`, `GEMINI_EMBEDDING_MODEL_NAME` – model overrides.

## Project Layout
- `DeepLemma/config.py` – settings and logging.
- `DeepLemma/preprocess.py` – OCR, DjVu conversion, text extraction.
- `DeepLemma/index.py` – chunking, embeddings, vector and KG index builders.
- `DeepLemma/query_engine.py` – RAG querying and prerequisite discovery.
- `DeepLemma/models/gemini_client.py` – Gemini LLM + embedding wrappers.
- `DeepLemma/storage/metadata_store.py` – SQLite-backed metadata store.
- `DeepLemma/cli.py` – CLI entry points.

## Notes
- The system runs fully locally aside from Gemini API calls.
- Index rebuilds are additive to the Chroma collection; clear `./data` to start fresh.
- Ensure OCR tools are available; errors are reported with actionable messages.


## Options
- Disable knowledge graph build: pass `--no-kg` to `deep-lemma ingest` or set `DEEPLEMMA_DISABLE_KG=true` to skip KG (avoids LLM calls/quota).
- Use a local LLM for chat/KG: set `LOCAL_LLM_ENDPOINT` (e.g., `http://localhost:11434/api/chat`) and `LOCAL_LLM_MODEL` (e.g., `qwen3:30b-a3b-thinking-2507-q4_K_M`). Example curl payload:
```bash
curl http://localhost:11434/api/chat -d '{
  "model": "qwen3:30b-a3b-thinking-2507-q4_K_M",
  "messages": [{"role": "user", "content": "Знайди цю теорему..."}],
  "stream": false
}'
```
- Model defaults: `GEMINI_MODEL_NAME=gemini-1.5-pro-latest`, `GEMINI_EMBEDDING_MODEL_NAME=text-embedding-004`.
