# ArabicRAG Docs

**Grounded Bilingual (Arabic / English) Enterprise Document RAG** with exact **page-level citations**, **hybrid BM25 + character n-gram retrieval**, **strict out-of-scope refusals**, optional **Groq LLM synthesis**, and a dark RTL/LTR React interface.

> Flagship AI Engineering project by **Buthaina Mohsen** — integrating hands-on Arabic NLP, hybrid retrieval, and enterprise policy workflows inspired by [Sentibank](https://github.com/buthainajamalmohsen/senitbankps) and evaluated with [groundguard](https://github.com/buthainajamalmohsen/groundguard).

## Architecture

```mermaid
flowchart LR
    U["User (AR / EN)"] --> FE["React + Vite Frontend (RTL/LTR)"]
    FE --> API["FastAPI REST API"]
    API --> ING["PDF / TXT / MD Page Chunker"]
    ING --> DB["SQLite Store (pgvector-ready)"]
    API --> RET["Hybrid Retriever (BM25 + Char N-Gram)"]
    DB --> RET
    RET --> GATE{"Confidence Gate"}
    GATE -- "Below Threshold" --> REF["Strict Refusal (No Hallucination)"]
    GATE -- "Grounded" --> SYN["Groq LLM Synthesis / Local Extractive"]
    SYN --> CIT["Answer + Exact Page Citations"]
```

## Key Features

- **Arabic-Aware Normalization & Stemming:** Strips diacritics, normalizes alef/ta-marbuta/ya, and handles attached Arabic proclitics (`و`، `ب`، `ل`، `ف`، `ك`، `لل`, `ال`) so queries match inflected document terms.
- **Page-Preserving Chunking:** Keeps exact page numbers for `.pdf`, `.txt`, and `.md` uploads with overlapping windows.
- **Zero-API Local Mode + Optional Groq LLM:** Runs 100% offline in extractive grounded mode out of the box, and seamlessly upgrades to Groq LLM synthesis when `GROQ_API_KEY` is set.
- **Strict Out-of-Scope Refusal:** Refuses unanswerable questions instead of hallucinating, returning an amber `Out of Scope` badge and empty citations.
- **Bilingual RTL/LTR UI:** One-click English/Arabic toggle with clickable citation pills and a live excerpt drawer.
- **Preloaded Samples:** Includes Arabic banking security policy (`Oracle 19c / RMAN / Active Directory`) and English network hardening standard (`Cisco VLAN 999 / ACL / ISE / Splunk`).

## Quick Start

### Option 1: Docker Compose

```bash
cp .env.example .env
docker compose up --build
# Frontend: http://localhost:3000 | API Docs: http://localhost:8000/docs
```

### Option 2: Run Locally

```bash
# Terminal 1 — FastAPI Backend
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Terminal 2 — React + Vite Frontend
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Health & active synthesis mode (`llm-groq` / `extractive-local`) |
| `GET` | `/api/documents` | List indexed documents with page & chunk counts |
| `POST` | `/api/documents/upload` | Upload & index `.pdf`, `.txt`, or `.md` (max 15 MB) |
| `DELETE` | `/api/documents/{id}` | Remove a document and its chunks |
| `POST` | `/api/chat` | Query with `document_id` filter & `top_k`, returns citations + refusal flag |

## Verified Benchmarks & Tests

- **Backend Unit & API Suite (`pytest`):** `6 / 6 passed` (Arabic NFKC & visual-order PDF decoding, Arabic punctuation & proclitic stemming, article-aware chunking, upload/chat/delete flow, refusal gate)
- **`groundguard` Eval Suite:** `4 / 4 (100.0%)` — `0` hallucination leaks
- **Real-World Arabic Legal PDF Test (`241.pdf` — 31 pages, 165 article-aware chunks):** `10 / 10 (100.0%)` across Articles 14, 16, 17, 18, 19, 23, 24, 25 + 2 out-of-scope refusals

```bash
# Backend unit & API tests
cd backend && PYTHONPATH=. pytest -v

# Groundedness eval suite (compatible with groundguard)
groundguard evals/arabic_rag_eval.json
```

## License

MIT © 2026 [Buthaina Mohsen](https://github.com/buthainajamalmohsen)
