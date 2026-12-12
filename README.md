# Bilingual-University-RAG-Assistant 🎓
A bilingual (Arabic and English) university assistant. It answers questions from course and university policy PDFs using retrieval-augmented generation (RAG), accepts voice questions, and shows page-level citations with page previews.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid%20RRF-DC244C)
![OpenAI](https://img.shields.io/badge/OpenAI-Vision%20%7C%20Structured%20Outputs%20%7C%20STT-412991)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)

It answers university students' questions—by **text or voice** in **Arabic, English, or code-switched speech**—over academic course materials and university regulations PDFs. Every grounded answer includes **page-level citations** with rendered PDF page image previews.

---

## Why Bilingual-University-RAG-Assistant?

Academic and administrative PDFs frequently break standard text-only RAG pipelines:
- **Scanned Arabic pages** (where traditional PDF text extraction returns empty text)
- **Arabic Presentation Forms-B ligatures** (broken glyphs that fail exact keyword matching)
- **Embedded flowcharts, UML diagrams, and charts** (critical information locked inside images)
- **Right-to-left (RTL) Arabic & mixed bilingual tables** (scrambled columns when extracted naively)
- **Cross-lingual questions** (e.g., asking in Arabic about an English Machine Learning textbook, or in English about Arabic rules)

It solves these end-to-end with **Vision-Language Model (VLM) layout-aware JSON extraction**, **Arabic Unicode/BM25 normalization**, **cross-lingual query rewriting**, and **Qdrant hybrid search (Dense + BM25 RRF)**.

---

## Key Features

- **Layout-Aware VLM OCR & JSON Extraction:** Renders each PDF page to PNG (`200 DPI` via PyMuPDF) and uses OpenAI Vision with Pydantic Structured Outputs (`PageExtraction`) to extract clean UTF-8 prose, numbered rules, RTL/LTR Markdown tables, chart values, and diagram flows—plus bilingual search keywords per block.
- **Bilingual Hybrid Search with Qdrant:** Combines `text-embedding-3-large` dense vectors and local `Qdrant/bm25` sparse vectors (IDF-weighted via `fastembed`) using Reciprocal Rank Fusion (`RRF`), with metadata filters for `doc_category`, `subject_name`, `language` (automatically matching `bilingual` docs), and `doc_id`.
- **Smart Query Router & Cross-Category Recovery:** Routes incoming questions between `general_query`, `subject_material`, and `university_rules` using Pydantic Structured Outputs; if an auto-routed category returns no grounded evidence, the pipeline retries across all categories before falling back.
- **Bilingual Query Rewriting:** Resolves follow-up pronouns from conversation history and generates standalone, Arabic, English, and keyword variants for retrieval.
- **Strict Grounding & Page-Level Visual Citations:** Answers strictly from retrieved chunks in the student's question language (or UI override), refuses unsupported claims with a localized not-found message, and serves cached page PNGs alongside verbatim excerpts.
- **Speech-to-Text (Voice Questions):** Transcribes Arabic, English, and mixed academic voice input via `gpt-4o-transcribe` (with automatic `whisper-1` fallback) directly from the Streamlit microphone widget.
- **Persistent SQLite Memory:** Stores document metadata, multi-turn chat sessions, citations, and rolling conversation summaries (`sliding window + periodic summarization`).

---

## Architecture

```mermaid
flowchart TD
    Student["Student (Text or Voice / AR or EN)"] --> UI["Streamlit Frontend (RTL/LTR + Mic + Page Preview)"]
    UI -->|"POST /api/v1/audio/transcribe"| STT["OpenAI STT (gpt-4o-transcribe / whisper-1)"]
    UI -->|"POST /api/v1/chat"| API["FastAPI Backend"]
    UI -->|"POST /api/v1/documents/ingest"| Ingest["Ingestion Pipeline"]

    subgraph Ingestion["Layout-Aware PDF Ingestion"]
        Ingest --> Render["PyMuPDF Page Renderer (200 DPI PNG)"]
        Render --> VLM["OpenAI Vision -> PageExtraction JSON"]
        VLM --> Chunker["Arabic Normalizer & Layout-Aware Chunker"]
        Chunker --> Embed["Dense (text-embedding-3-large) + Sparse (Qdrant/bm25)"]
        Embed --> Qdrant[("Qdrant Hybrid Collection")]
        Render --> PageCache[("Cached Page PNGs")]
    end

    subgraph RAG["Bilingual RAG Pipeline"]
        API --> MemLoad["Load SQLite History & Summary"]
        MemLoad --> Router["Query Router (general / subject_material / university_rules)"]
        Router -->|"general_query"| Direct["Direct Answer"]
        Router -->|"subject_material / university_rules"| Rewriter["Bilingual Query Rewriter (Standalone + AR + EN)"]
        Rewriter --> Hybrid["Qdrant Hybrid Search (Dense + BM25 RRF + Metadata Filters)"]
        Qdrant --> Hybrid
        Hybrid --> Generator["Grounded Answer + Page Citations (Pydantic)"]
        Direct --> MemSave["Save Turn & Rolling Summary (SQLite)"]
        Generator --> MemSave
    end

    MemSave --> UI
    PageCache -->|"GET /api/v1/documents/{doc_id}/pages/{page}"| UI
```

---

## Sample Dataset Included

The repository includes three sample PDFs in the root directory to test every pipeline capability out of the box:

| File | Category | Language | Challenges Covered |
| --- | --- | --- | --- |
| `ML_English.pdf` | `subject_material` | `en` | Digital English textbook + ML taxonomy & pipeline diagrams |
| `اخلاقيات_مهنية.pdf` | `subject_material` | `ar` | Digital Arabic text with Presentation Forms-B ligatures |
| `Rules.pdf` | `university_rules` | `bilingual` | Scanned Arabic rules, line chart, English UML diagram, RTL & mixed tables |

---

## Prerequisites

- **Python 3.11+**
- **OpenAI API key** with access to `gpt-4.1`, `gpt-4.1-mini`, `text-embedding-3-large`, and `gpt-4o-transcribe` / `whisper-1`
- **Docker & Docker Compose** (optional, for containerized Qdrant + API + UI)

---

## Quick Start (Local Development)

1. **Clone the repository and configure `.env`:**

   ```powershell
   # Windows PowerShell
   Copy-Item .env.example .env
   ```

   ```bash
   # macOS / Linux
   cp .env.example .env
   ```

   Open `.env` and set your `OPENAI_API_KEY`. By default, local mode uses embedded Qdrant (`./data/qdrant_local`) and SQLite (`./data/campus_mind.db`)—no external database server required.

2. **Create a virtual environment and install dependencies:**

   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```

   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```

3. **Ingest the sample PDFs:**

   ```bash
   python scripts/ingest_samples.py
   ```

   Options: `--root <directory>` to point to another folder, `--force` to re-ingest files even if their SHA-256 hash is already indexed.

4. **Start the FastAPI backend and Streamlit frontend (in two terminals):**

   ```bash
   # Terminal 1 — FastAPI Backend
   uvicorn campus_mind.api.main:app --host 127.0.0.1 --port 8000
   ```

   ```bash
   # Terminal 2 — Streamlit UI
   streamlit run src/campus_mind/ui/app.py
   ```

5. Open the app:
   - **Streamlit UI:** <http://localhost:8501>
   - **FastAPI Interactive Docs:** <http://localhost:8000/docs>
   - **Health Check:** <http://localhost:8000/health>

---

## Quick Start (Docker Compose)

Make sure `.env` exists with `OPENAI_API_KEY` set, then run:

```bash
docker compose up --build
```

This starts three connected services (`qdrant`, `api`, and `ui`) with persisted `./data` and `qdrant_storage` volumes:
- **Streamlit UI:** <http://localhost:8501>
- **FastAPI Docs:** <http://localhost:8000/docs>
- **Qdrant Dashboard:** <http://localhost:6333/dashboard>

---

## Configuration

All settings are loaded from `.env` or environment variables via `pydantic-settings` ([`src/campus_mind/config.py`](src/campus_mind/config.py)). See [`.env.example`](.env.example) for the complete template.

| Variable | Description | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI API key | *(required)* |
| `OPENAI_VLM_MODEL` | Vision model for PDF page extraction | `gpt-4.1` |
| `OPENAI_LLM_MODEL` | Model for grounded RAG answers | `gpt-4.1` |
| `OPENAI_FAST_MODEL` | Model for routing, query rewriting, and summarization | `gpt-4.1-mini` |
| `OPENAI_EMBEDDING_MODEL` | Dense embedding model | `text-embedding-3-large` |
| `OPENAI_EMBEDDING_DIMS` | Dense embedding dimensionality | `3072` |
| `OPENAI_STT_MODEL` | Primary speech-to-text model | `gpt-4o-transcribe` |
| `OPENAI_STT_FALLBACK_MODEL` | Fallback speech-to-text model | `whisper-1` |
| `QDRANT_MODE` | `local`, `server`, or `memory` | `local` |
| `QDRANT_URL` | Qdrant server URL (when `QDRANT_MODE=server`) | `http://localhost:6333` |
| `QDRANT_PATH` | On-disk Qdrant path (when `QDRANT_MODE=local`) | `./data/qdrant_local` |
| `QDRANT_COLLECTION` | Qdrant collection name | `campus_mind_chunks` |
| `DATA_DIR` | Root directory for uploads and rendered page images | `./data` |
| `SQLITE_DB_PATH` | SQLite database file path | `./data/campus_mind.db` |
| `RETRIEVAL_TOP_K` | Number of hybrid search chunks returned | `8` |
| `RETRIEVAL_MIN_SCORE` | Minimum RRF score threshold for grounding | `0.01` |
| `MEMORY_WINDOW_TURNS` | Recent turns kept verbatim in prompt context | `6` |
| `MEMORY_SUMMARY_INTERVAL` | Turns between rolling SQLite summary updates | `6` |
| `VLM_MAX_CONCURRENCY` | Max concurrent OpenAI Vision page requests | `2` |
| `PDF_RENDER_DPI` | DPI used when rendering PDF pages to PNG | `200` |
| `CAMPUS_MIND_API_URL` | FastAPI base URL used by Streamlit | `http://localhost:8000` |

---

## HTTP API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health check |
| `POST` | `/api/v1/chat` | Run routing, bilingual rewriting, hybrid RAG, and memory persistence |
| `POST` | `/api/v1/audio/transcribe` | Transcribe Arabic/English audio upload via OpenAI STT |
| `POST` | `/api/v1/documents/ingest` | Upload a PDF with metadata (`doc_category`, `subject_name`, `language`) |
| `GET` | `/api/v1/documents` | List indexed documents |
| `DELETE` | `/api/v1/documents/{doc_id}` | Remove document vectors, SQLite record, and cached page images |
| `GET` | `/api/v1/documents/{doc_id}/pages/{page_number}` | Serve rendered PNG image for a cited PDF page |
| `GET` | `/api/v1/sessions` | List persistent chat sessions |
| `POST` | `/api/v1/sessions` | Create a new chat session |
| `GET` | `/api/v1/sessions/{session_id}/messages` | Retrieve message history and citations for a session |
| `DELETE` | `/api/v1/sessions/{session_id}` | Delete a chat session |

---

## Project Structure

```text
Compus_Mind/
├── src/campus_mind/
│   ├── api/            # FastAPI app and HTTP endpoints
│   ├── audio/          # OpenAI Speech-to-Text service (gpt-4o-transcribe / whisper-1)
│   ├── ingestion/      # PyMuPDF page renderer, VLM extractor, layout-aware chunker
│   ├── memory/         # Async SQLite store for documents, sessions, messages, summaries
│   ├── rag/            # Query router, bilingual rewriter, grounded generator, pipeline
│   ├── retrieval/      # Qdrant hybrid dense + BM25 RRF store & metadata filter builder
│   ├── ui/             # Streamlit RTL/LTR chat, mic input, citation viewer, PDF uploader
│   ├── utils/          # Arabic Unicode NFKC & BM25 normalization + language detection
│   ├── config.py       # Pydantic Settings
│   ├── container.py    # Shared dependency wiring
│   └── schemas.py      # Pydantic v2 models for Structured Outputs & API contracts
├── scripts/
│   └── ingest_samples.py
├── eval/
│   ├── golden_qa.json  # 10 bilingual test cases across all 3 sample PDFs
│   └── run_eval.py     # End-to-end RAG evaluation runner
├── tests/              # Offline unit & API tests (mocked OpenAI + real PyMuPDF/Qdrant/SQLite)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## Testing, Linting & Evaluation

Run the offline unit and API integration tests (uses mocked OpenAI clients with real PyMuPDF rendering, `:memory:` Qdrant + `Qdrant/bm25`, SQLite, and FastAPI `TestClient`):

```bash
pytest -v
```

Run the linter:

```bash
ruff check src tests eval scripts
```

Run the live 10-case bilingual evaluation suite (requires `OPENAI_API_KEY` and ingested sample PDFs):

```bash
python eval/run_eval.py
```

---

## License

No license file is currently included in this repository. Add a `LICENSE` file (e.g., MIT) before publishing if you want to specify reuse terms.
