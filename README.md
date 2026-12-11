# DeepLemma

**Local retrieval-augmented question answering over a personal library of mathematical and technical books.**

DeepLemma ingests scanned and digital books (PDF, DjVu), recovers their text with OCR (including optional LaTeX recognition of formulas), indexes them in a local vector store and a knowledge graph, and answers questions with page-level citations and a list of prerequisite concepts.

> **Status:** research prototype (v0.1.0). The ingestion → indexing → answering pipeline works end to end; there is no test suite yet and the APIs may change.

---

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Optional components](#optional-components)
- [Docker](#docker)
- [Project layout](#project-layout)
- [Data and storage](#data-and-storage)
- [Limitations and roadmap](#limitations-and-roadmap)

## Features

- **Multi-format ingestion** — PDF and DjVu (DjVu is converted via `ddjvu`).
- **Automatic OCR** — scanned PDFs are detected and passed through `ocrmypdf` + Tesseract (`eng+rus+ukr`).
- **Math OCR (optional)** — formula images are sent to a [Texo](#math-ocr-texo) service; the returned LaTeX is inlined into the text as `[[MATH:…]]`.
- **Vector search** — sentence-aware chunking (1024 tokens, 150 overlap) with Gemini embeddings in a persistent ChromaDB collection.
- **Knowledge graph** — LlamaIndex `KnowledgeGraphIndex` built from the same chunks (up to 10 triplets per chunk); extraction can run on a **local LLM** (e.g. Ollama) to avoid API costs.
- **Grounded answers** — Gemini synthesises answers strictly from the retrieved context, citing *(book, page)*, and lists prerequisite concepts found by graph traversal.
- **Local data** — books, vectors, graph and metadata stay on your machine; only embedding and answer requests go to the Gemini API.

## Architecture

```mermaid
flowchart LR
    A[PDF / DjVu] --> B[Preprocessor<br/>DjVu→PDF · OCR · Math OCR]
    B --> C[Pages + metadata<br/>SQLite]
    B --> D[Sentence chunker]
    D --> E[Gemini embeddings]
    E --> F[(ChromaDB)]
    D --> G[KG triplet extraction<br/>local LLM or Gemini]
    G --> H[(Knowledge graph)]
    Q[Question] --> R[Query engine]
    F --> R
    H --> R
    R --> S[Gemini answer<br/>+ citations + prerequisites]
```

| Stage       | Module                                | Backend                                   |
|-------------|---------------------------------------|-------------------------------------------|
| Preprocess  | `DeepLemma/preprocess.py`             | PyMuPDF, ocrmypdf, Tesseract, ddjvu, Texo |
| Metadata    | `DeepLemma/storage/metadata_store.py` | SQLite                                    |
| Indexing    | `DeepLemma/index.py`                  | LlamaIndex, ChromaDB, Gemini embeddings   |
| KG          | `DeepLemma/index.py`                  | LlamaIndex KG + local LLM / Gemini        |
| Answering   | `DeepLemma/query_engine.py`           | Gemini                                    |
| LLM clients | `DeepLemma/models/gemini_client.py`   | Gemini, HTTP chat endpoint (Ollama)       |

## Requirements

- Python **3.11+**
- macOS or Linux
- A Google AI Studio API key (`GOOGLE_API_KEY`)
- System tools:

| Tool                    | Purpose                  | macOS                                            | Debian/Ubuntu                                                            |
|-------------------------|--------------------------|--------------------------------------------------|--------------------------------------------------------------------------|
| `ddjvu`                 | DjVu → PDF               | `brew install djvulibre`                         | `apt install djvulibre-bin`                                              |
| `ocrmypdf`, `tesseract` | OCR of scanned PDFs      | `brew install ocrmypdf tesseract tesseract-lang` | `apt install ocrmypdf tesseract-ocr tesseract-ocr-rus tesseract-ocr-ukr` |
| `qpdf`, `ghostscript`   | PDF repair (recommended) | `brew install qpdf ghostscript`                  | `apt install qpdf ghostscript`                                           |

## Installation

```bash
git clone https://github.com/kshchuk/DeepLemma.git
cd DeepLemma

conda create -n deeplemma python=3.11 -y
conda activate deeplemma

pip install -e .          # installs the `deep-lemma` command
# or: pip install -r requirements.txt

export GOOGLE_API_KEY="..."
```

## Configuration

All settings are read from environment variables; CLI flags override them where available.

| Variable                      | Default                  | Description                           |
|-------------------------------|--------------------------|---------------------------------------|
| `GOOGLE_API_KEY`              | —                        | **Required.** Gemini API key          |
| `GEMINI_MODEL_NAME`           | `gemini-3.0-pro-preview` | Model for answer synthesis            |
| `GEMINI_EMBEDDING_MODEL_NAME` | `gemini-embedding-001`   | Embedding model                       |
| `DEEPLEMMA_BOOKS_DIR`         | `./books`                | Default library folder                |
| `DEEPLEMMA_PERSIST_DIR`       | `./data/chroma`          | Vector store and knowledge graph      |
| `DEEPLEMMA_METADATA_PATH`     | `./data/metadata.db`     | SQLite metadata database              |
| `DEEPLEMMA_DISABLE_KG`        | `false`                  | Skip knowledge-graph build and lookup |
| `LOCAL_LLM_ENDPOINT`          | —                        | Chat endpoint for KG extraction       |
| `LOCAL_LLM_MODEL`             | —                        | Local model name                      |
| `LOCAL_LLM_TIMEOUT`           | `1200`                   | Local LLM request timeout, seconds    |
| `MATH_OCR_ENABLED`            | `false`                  | Enable Texo formula recognition       |
| `TEXO_ENDPOINT`               | —                        | Texo HTTP endpoint                    |
| `TEXO_TIMEOUT`                | `120`                    | Texo request timeout, seconds         |
| `TEXO_CACHE_DIR`              | `./data/math_ocr`        | Cache for cropped formula images      |
| `TEXO_SAVE_IMAGES`            | `false`                  | Keep every cropped formula image      |

> Gemini model names change over time. If a request fails with *model not found*, set `GEMINI_MODEL_NAME` / `GEMINI_EMBEDDING_MODEL_NAME` to currently available models.

## Usage

```text
deep-lemma [-v] {ingest,ask,inspect-graph} ...
```

`python -m DeepLemma.cli` is equivalent to `deep-lemma`. Add `-v/--verbose` for debug logging.

### Ingest a library

```bash
deep-lemma ingest ~/books                 # vectors + knowledge graph
deep-lemma ingest ~/books --no-kg         # vectors only (fast, no LLM calls)
deep-lemma ingest ~/books \
  --local-llm-endpoint http://localhost:11434/api/chat \
  --local-llm-model qwen3:30b-a3b-thinking-2507-q4_K_M
```

### Ask a question

```bash
deep-lemma ask "State the spectral theorem for bounded self-adjoint operators" --top-k 8
```

The output has three parts:

1. **Answer** — synthesised only from retrieved passages;
2. **Cited pages** — `book | page | snippet`;
3. **Prerequisite concepts** — neighbours of the query concept in the knowledge graph (if built).

### Explore the knowledge graph

```bash
deep-lemma inspect-graph "compact operator" --depth 2
```

## Optional components

### Local LLM for the knowledge graph

KG extraction makes one LLM call per chunk, which is expensive on a large library. Point it at any Ollama-compatible `/api/chat` endpoint:

```bash
export LOCAL_LLM_ENDPOINT="http://localhost:11434/api/chat"
export LOCAL_LLM_MODEL="qwen3:30b-a3b-thinking-2507-q4_K_M"

# smoke test the endpoint
python scripts/test_local_llm.py --endpoint "$LOCAL_LLM_ENDPOINT" --model "$LOCAL_LLM_MODEL"

deep-lemma ingest ~/books
```

The local model is used **only** for triplet extraction; embeddings and answers always use Gemini.

### Math OCR (Texo)

```bash
export MATH_OCR_ENABLED=true
export TEXO_ENDPOINT="http://localhost:8000/predict"
```

Every image region on a page is posted to Texo as `multipart/form-data` (field `file`); the response field `latex`, `result` or `text` is appended to the page text as `[[MATH:<latex>]]`. If Texo is unreachable, ingestion continues with the plain text layer.

## Docker

```bash
docker compose build
docker compose run --rm deeplemma ingest /app/books --no-kg
docker compose run --rm deeplemma ask "What is a Banach space?"
```

`./books` and `./data` are mounted as volumes; `GOOGLE_API_KEY` is taken from the host environment. The image includes Tesseract (eng/rus/ukr), ghostscript, qpdf and djvulibre.

## Project layout

```text
DeepLemma/
├── DeepLemma/
│   ├── cli.py                # command-line interface
│   ├── config.py             # settings from environment
│   ├── preprocess.py         # DjVu conversion, OCR, math OCR, page extraction
│   ├── index.py              # chunking, vector index, knowledge graph
│   ├── query_engine.py       # retrieval, answering, prerequisites
│   ├── models/
│   │   └── gemini_client.py  # Gemini LLM/embeddings, local HTTP LLM
│   └── storage/
│       └── metadata_store.py # SQLite document metadata
├── scripts/
│   └── test_local_llm.py     # local LLM endpoint smoke test
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Data and storage

```text
data/
├── metadata.db           # documents: id, title, path, authors, language
├── chroma/               # ChromaDB collection `deeplemma_books`
│   ├── vector_store/     # LlamaIndex docstore / index store
│   └── knowledge_graph/  # persisted KG index
└── math_ocr/             # Texo image cache
```

`books/` and `data/` are git-ignored. Re-running `ingest` upserts metadata; if the embedding dimension changes, the Chroma collection is recreated automatically.

## Limitations and roadmap

- [ ] Test suite (`tests/` is empty)
- [ ] Incremental ingestion (skip already indexed books)
- [ ] Prerequisite lookup uses substring matching on graph nodes; move to embedding-based entity linking
- [ ] Async support in the local LLM client
- [ ] Align Docker default model names with `config.py`
- [ ] Optional local embedding model for fully offline operation
