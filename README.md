# DeepLemma Library

DeepLemma is a local RAG stack for technical books (PDF/DjVu) with OCR, embeddings in Chroma, a LlamaIndex knowledge graph, and a Gemini-based answerer. It runs on macOS and Linux, keeps all data local (vector DB + metadata), and can optionally build a knowledge graph with a local LLM while using Gemini for answering.

## What it does
- Ingests PDF/DjVu books, runs OCR when needed (text + optional math OCR via Texo), extracts per-page text, and stores metadata.
- Splits pages into chunks, embeds with Gemini embeddings (`text-embedding-004`) into a persistent ChromaDB store, and (optionally) builds a KG from chunks.
- Answers questions with citations (book, page, snippet) and lists prerequisite concepts pulled from the KG when available.
- CLI for ingestion, asking questions, and inspecting the graph.

## Requirements
- Python 3.11+
- macOS or Linux with the following system tools:
  - `ddjvu` (DjVu → PDF) — macOS: `brew install djvulibre`; Linux: `sudo apt-get install djvulibre-bin`
  - `ocrmypdf` + `tesseract` with `eng`, `rus`, `ukr` language packs — macOS: `brew install ocrmypdf tesseract`; Linux: `sudo apt-get install ocrmypdf tesseract-ocr tesseract-ocr-rus tesseract-ocr-ukr`
  - Recommended: `qpdf` and `ghostscript` for PDF repair (same package managers as above)
- Google AI key for Gemini: export `GOOGLE_API_KEY`
- Optional Texo math OCR service (HTTP endpoint)
- Optional local LLM endpoint (e.g., Ollama) for KG triplet extraction

## Install
```bash
# create env
conda create -n deeplemma python=3.11 -y
conda activate deeplemma

# install deps
pip install -r requirements.txt
```

## Configuration (env vars)
- `GOOGLE_API_KEY` (required for answering/embeddings unless only local LLM is used)
- `GEMINI_MODEL_NAME` (default `gemini-3.0-preview`)
- `GEMINI_EMBEDDING_MODEL_NAME` (default `text-embedding-004`)
- `DEEPLEMMA_BOOKS_DIR` (default `./books`)
- `DEEPLEMMA_PERSIST_DIR` (default `./data/chroma`)
- `DEEPLEMMA_METADATA_PATH` (default `./data/metadata.db`)
- `DEEPLEMMA_DISABLE_KG=true` to skip KG build
- Local KG LLM: `LOCAL_LLM_ENDPOINT`, `LOCAL_LLM_MODEL`, optional `LOCAL_LLM_TIMEOUT` (seconds)
- Math OCR (Texo): `MATH_OCR_ENABLED=true`, `TEXO_ENDPOINT`, optional `TEXO_TIMEOUT` (default 120), `TEXO_CACHE_DIR` (default `./data/math_ocr`), `TEXO_SAVE_IMAGES=true` to keep cropped formulas

## Usage
Prepare folders:
```bash
mkdir -p books data
```

Ingest (Gemini embeddings, KG via local LLM if provided, else Gemini):
```bash
python -m DeepLemma.cli ingest /path/to/books
```
Skip KG to save LLM calls:
```bash
python -m DeepLemma.cli ingest /path/to/books --no-kg
```

Ask a question (uses Gemini for answer synthesis):
```bash
python -m DeepLemma.cli ask "Explain the spectral theorem for bounded self-adjoint operators"
```

Inspect graph neighbors:
```bash
python -m DeepLemma.cli inspect-graph "spectral theorem"
```

## Local LLM for KG
To build the knowledge graph with a local model (e.g., Ollama):
```bash
export LOCAL_LLM_ENDPOINT="http://localhost:11434/api/chat"
export LOCAL_LLM_MODEL="qwen3:30b-a3b-thinking-2507-q4_K_M"
python -m DeepLemma.cli ingest ./books  # KG calls go to the local endpoint
```
Querying (`ask`) still uses Gemini; KG traversal is used when present.

## Math OCR (Texo)
- Enable with `MATH_OCR_ENABLED=true` and set `TEXO_ENDPOINT` pointing to the Texo HTTP API.
- Each detected formula image is sent to Texo; returned LaTeX is inserted into text as `[[MATH:<latex>]]` and cached under `TEXO_CACHE_DIR`.
- If Texo times out or is unreachable, ingestion continues with the text layer only.

## Docker (macOS/Linux)
Build:
```bash
docker build -t deeplemma .
```
Run ingestion:
```bash
docker run --rm \
  -e GOOGLE_API_KEY=$GOOGLE_API_KEY \
  -e MATH_OCR_ENABLED=${MATH_OCR_ENABLED:-false} \
  -e TEXO_ENDPOINT="$TEXO_ENDPOINT" \
  -e LOCAL_LLM_ENDPOINT="$LOCAL_LLM_ENDPOINT" \
  -e LOCAL_LLM_MODEL="$LOCAL_LLM_MODEL" \
  -v $(pwd)/books:/app/books \
  -v $(pwd)/data:/app/data \
  deeplemma ingest /app/books
```
Ask:
```bash
docker run --rm \
  -e GOOGLE_API_KEY=$GOOGLE_API_KEY \
  -v $(pwd)/books:/app/books \
  -v $(pwd)/data:/app/data \
  deeplemma ask "Give the proof of Browder's fixed point theorem"
```

## Project layout
- `DeepLemma/config.py` – settings + env overrides
- `DeepLemma/preprocess.py` – PDF/DjVu prep, OCR, optional Texo math OCR
- `DeepLemma/index.py` – chunking, embeddings (Gemini), Chroma vector index, KG build (local LLM if set)
- `DeepLemma/query_engine.py` – RAG answering with Gemini, KG-assisted prerequisites
- `DeepLemma/models/gemini_client.py` – Gemini + local LLM adapters
- `DeepLemma/storage/metadata_store.py` – SQLite metadata
- `DeepLemma/cli.py` – CLI (`ingest`, `ask`, `inspect-graph`)
- `scripts/test_local_llm.py` – quick ping for your local LLM endpoint

## Tips
- Large books: use `--no-kg` to avoid many KG LLM calls; rebuild KG later when ready.
- If Chroma dimension errors occur, clear `./data/chroma` and re-ingest.
- Ensure Tesseract language packs (`eng`, `rus`, `ukr`) are installed to avoid OCR language errors.
- For math-heavy texts, enable Texo and keep `TEXO_SAVE_IMAGES=true` to debug formula crops.
- Linux GPU/VRAM monitoring: `watch -n1 nvidia-smi` (if NVIDIA). On Apple Silicon, use Activity Monitor (GPU tab).

## License
MIT
