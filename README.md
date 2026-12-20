# AI Research Paper Analyzer

<p align="center">
  <strong>A production-grade, paper-scoped Retrieval-Augmented Generation system for evidence-grounded research analysis and question answering.</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-RAG-1C3C3C">
  <img alt="NVIDIA" src="https://img.shields.io/badge/NVIDIA-AI_Endpoints-76B900?logo=nvidia&logoColor=white">
  <img alt="FAISS" src="https://img.shields.io/badge/FAISS-Vector_Search-0467DF">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-yellow.svg">
</p>

---

## Overview

**AI Research Paper Analyzer** is an end-to-end RAG system for ingesting, indexing, analyzing, and querying multiple research papers with strict per-paper evidence isolation.

Every query is scoped to a single `paper_id`, so evidence from one paper is never blended with another — a core correctness guarantee, not an incidental feature. The system is domain-independent: it makes no assumption that a paper contains ML models, datasets, or experiments, and works equally well on theoretical, qualitative, review, and case-study papers.

**Core techniques:**
- Hierarchical parent-child chunking for precision-recall balance
- Multi-query expansion with Reciprocal Rank Fusion (RRF)
- NVIDIA-hosted embeddings and RRF-ranked parent retrieval
- Structured, citation-grounded generation with page-level provenance
- Map-reduce full-paper analysis with Pydantic-validated outputs

---

## Why This Architecture

| Problem | Naive Approach | This System |
|---|---|---|
| Small chunks retrieve precisely but lack context | Use large chunks only | **Parent-child split**: embed small children, generate from larger parents |
| Single query misses relevant phrasing | One embedding query | **Multi-query expansion** + RRF across rewrites |
| Vector similarity ≠ true relevance | Trust raw cosine scores | RRF-ranked parent selection as a final relevance pass |
| Cross-paper contamination in multi-doc corpora | Global retrieval | **Hard `paper_id` metadata filtering** at every stage |
| Unstructured, unverifiable LLM output | Free-text generation | **Pydantic schema validation** on every structured response |

---

## System Architecture

```mermaid
flowchart TD
    A[Research PDFs] --> B[PDF Ingestion]
    B --> C[Text Cleaning & Metadata]
    C --> D[Parent-Child Chunking]
    D --> E[Child Chunks]
    D --> F[Parent Documents]
    E --> G[NVIDIA Embeddings]
    G --> H[FAISS Index]
    F --> I[Parent JSON Store]
    H --> J[Paper-Filtered Retrieval]
    I --> J
    J --> K[Top ranked parent selection]
    K --> L[RAG Answer + Citations]
    I --> M[Map-Reduce Paper Analysis]
    L --> N[FastAPI]
    M --> N
    N --> O[Streamlit / Postman]
```

### Retrieval Flow

```mermaid
flowchart TD
    A[Paper ID + Question] --> B[Query Expansion]
    B --> C[Original + Rewritten Queries]
    C --> D[FAISS Child Retrieval]
    D --> E[paper_id Metadata Filter]
    E --> F[Reciprocal Rank Fusion]
    F --> G[Parent Aggregation]
    G --> H[Top ranked parent selection]
    H --> I[Top Parent Contexts]
    I --> J[Grounded Answer]
    J --> K[Page Citations]
```

### Parent-Child Retrieval

| Document Type | Role | Typical Size |
|---|---|---|
| Child chunk | Embedded and retrieved (FAISS) | ~500 chars/tokens |
| Parent chunk | Returned as generation context | ~2,000 chars/tokens |

Only child chunks live in the FAISS index. On retrieval, each child's `parent_id` is resolved to load its full parent document for generation — giving precise retrieval with rich generation context.

---

## Project Structure

```
AI_Paper_analyser_using_RAG/
├── app/
│   ├── api/
│   │   ├── routes/
│   │   │   ├── analysis.py
│   │   │   ├── health.py
│   │   │   ├── papers.py
│   │   │   └── query.py
│   │   ├── dependencies.py
│   │   ├── main.py
│   │   └── schemas.py
│   └── streamlit_app.py
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   │   ├── analysis/
│   │   └── debug/
│   ├── evaluation/
│   └── sample/
├── src/
│   ├── analysis/
│   │   ├── paper_analyzer.py
│   │   └── prompts.py
│   ├── evaluation/
│   ├── indexing/
│   │   ├── embeddings.py
│   │   ├── parent_child_chunker.py
│   │   ├── parent_store.py
│   │   └── vector_store.py
│   ├── ingestion/
│   │   ├── loader.py
│   │   ├── preprocessor.py
│   │   └── validator.py
│   ├── models/
│   │   └── schemas.py
│   ├── rag/
│   │   ├── answer_generator.py
│   │   ├── citation_generator.py
│   │   ├── pipeline.py
│   │   ├── prompts.py
│   │   ├── query_rewriter.py
│   │   ├── reranker.py
│   │   └── retriever.py
│   └── utils/
│       ├── config_loader.py
│       └── logger.py
├── storage/
│   ├── faiss/
│   └── metadata/
│       └── parent_documents.json
├── scripts/
│   ├── analyze.py
│   ├── evaluate.py
│   ├── ingest.py
│   └── query.py
├── tests/
│   ├── integration/
│   └── unit/
├── .env.example
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| LLM Orchestration | LangChain |
| Model Provider | NVIDIA AI Endpoints |
| Vector Database | FAISS |
| Structured Validation | Pydantic |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| PDF Processing | PyPDF / LangChain PDF loader |
| Configuration | YAML + environment variables |

### Model Roles

Model IDs are entirely configuration-driven — swapping a model requires zero application-code changes.

| Stage | Responsibility |
|---|---|
| Generation model | Citation-grounded question answering |
| Map model | Section-level structured extraction |
| Reduce model | Full-paper aggregation |
| Query rewriter | Alternative semantic-search queries |
| Embedding model | Child-chunk vector representations |
| Reranker | Final parent-document relevance ranking |

<details>
<summary><strong>Example configuration (config/config.yaml)</strong></summary>

```yaml
project:
  name: "research-paper-analyzer"
  version: "1.0.0"

models:
  generation:
    provider: "nvidia"
    model: "nvidia/nemotron-3.5-lightning-30b-a3b"
    temperature: 0.0
    max_tokens: 2048

  analysis:
    map_model: "nvidia/nemotron-3.5-lightning-30b-a3b"
    reduce_model: "nvidia/nemotron-3.5-lightning-30b-a3b"
    temperature: 0.1
    map_max_tokens: 1000
    reduce_max_tokens: 4096

  query_rewriter:
    provider: "nvidia"
    model: "nvidia/nemotron-3.5-lightning-30b-a3b"
    temperature: 0.1
    max_tokens: 400
    number_of_queries: 3

  embeddings:
    provider: "nvidia"
    model: "nvidia/nemotron-3.5-embed-1b"
    dimensions: 2048

  reranker:
    provider: "nvidia"
    model: "(deprecated hosted endpoint; disabled by default)"
    top_n: 5

chunking:
  strategy: "parent_child"
  parent:
    chunk_size: 2000
    chunk_overlap: 200
  child:
    chunk_size: 500
    chunk_overlap: 75
  separators:
    - "\n\n"
    - "\n"
    - ". "
    - " "

retrieval:
  search_type: "mmr"
  child_top_k: 25
  fetch_k: 60
  lambda_mult: 0.65
  parent_top_k: 8
  final_top_k: 5
  use_reranker: true

paths:
  raw_documents: "data/raw"
  processed_documents: "data/processed"
  faiss_index: "storage/faiss"
  metadata: "storage/metadata"
```

> NVIDIA-hosted model availability can change over time. If a configured model is retired, update the model ID in `config/config.yaml` — no code changes required.

</details>

---

## Getting Started

### Prerequisites
- Python 3.11 or 3.12
- An NVIDIA API key
- Git

### 1. Clone the repository
```bash
git clone <your-repository-url>
cd AI_Paper_analyser_using_RAG
```

### 2. Create a virtual environment

**macOS/Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Core packages: `fastapi`, `uvicorn[standard]`, `streamlit`, `requests`, `python-dotenv`, `pyyaml`, `pydantic`, `faiss-cpu`, `langchain`, `langchain-core`, `langchain-nvidia-ai-endpoints`

### 4. Configure environment variables

Create a `.env` file in the project root:
```
NVIDIA_API_KEY=your_nvidia_api_key
API_BASE_URL=http://127.0.0.1:8000/api/v1
```
> Never commit `.env` files or API keys to version control.

### 5. Add research papers

Place PDFs into `data/raw/`:
```
data/raw/
├── SentimentProjec45.pdf
└── TestPaper2.pdf
```

### 6. Run ingestion
```bash
PYTHONPATH=. python scripts/ingest.py
```

Expected output:
```
Total PDF pages: 13
Parent chunks: 36
Child chunks: 155
Parents saved: storage/metadata/parent_documents.json
FAISS index saved: storage/faiss
Ingestion completed successfully
```

> Re-run ingestion whenever you add PDFs or change chunking, embedding, or metadata configuration. After switching the embedding model, rebuild the FAISS index from the original PDFs; do not reuse vectors generated by the previous model.

---

## Command-Line Usage

**Ask a paper-specific question**
```bash
PYTHONPATH=. python scripts/query.py
```
```
Enter paper ID: TestPaper2
Ask a question about the research paper: What is the main objective of this research?
```
Returns: grounded answer, source citations, page numbers, expanded queries, parent candidate count, and reranked parent count.

**Generate a complete paper analysis**
```bash
PYTHONPATH=. python scripts/analyze.py
```
```
Enter paper ID: TestPaper2
```
Output is saved to `data/processed/analysis/`.

---

## Running the API

```bash
PYTHONPATH=. uvicorn app.api.main:app --reload
```

- Base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

### Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/papers` | List indexed papers |
| GET | `/api/v1/papers/{paper_id}` | Get indexed-paper details |
| POST | `/api/v1/query` | Ask a paper-specific question |
| POST | `/api/v1/analysis/{paper_id}` | Generate complete analysis |
| GET | `/api/v1/analysis/{paper_id}` | Load saved analysis |

### Example query request
```bash
curl -X POST \
  http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "paper_id": "TestPaper2",
    "question": "What is the main objective of this research?"
  }'
```

**Example response:**
```json
{
  "paper_id": "TestPaper2",
  "answer": "The paper develops an automated waste-classification system...",
  "citations": [
    {
      "source_id": "S1",
      "paper_id": "TestPaper2",
      "file_name": "TestPaper2.pdf",
      "page_number": 4,
      "parent_id": "parent_de2fd74a6a32ba72",
      "relevance_score": -2.1035
    }
  ],
  "retrieval": {
    "paper_id": "TestPaper2",
    "queries_executed": 4,
    "parent_candidates": 8,
    "reranked_parents": 5
  }
}
```

> Reranker scores are relative relevance logits and can be negative. Ranking order matters — a higher score is more relevant even when both are negative.

### Postman usage
1. Method: `POST`
2. URL: `http://127.0.0.1:8000/api/v1/query`
3. Body → raw → JSON:
```json
{
  "paper_id": "TestPaper2",
  "question": "What dataset was used in this research?"
}
```
> Use `/query` for Q&A. `/analysis/{paper_id}` analyzes the entire paper and can take several minutes.

---

## Running the Streamlit Frontend

With FastAPI running, open a second terminal:
```bash
PYTHONPATH=. streamlit run app/streamlit_app.py
```
Open `http://localhost:8501`.

**Provides:**
- API health status
- Indexed-paper selector
- Paper-specific Q&A with citation table
- Retrieval diagnostics
- Saved-analysis loading and full-analysis generation
- Structured paper-analysis rendering

---

## Metadata Contract

Every child and parent document must satisfy a stable metadata contract:
```json
{
  "paper_id": "TestPaper2",
  "file_name": "TestPaper2.pdf",
  "page_number": 4,
  "parent_id": "parent_de2fd74a6a32ba72",
  "chunk_type": "parent"
}
```
Child documents additionally require a unique `child_id` and `chunk_type: "child"`.

> Paper-specific retrieval depends entirely on `paper_id`. If existing FAISS documents lack it, fix ingestion metadata and rebuild the index.

---

## Full-Paper Analysis Pipeline

Map-reduce processing:
1. Load every parent chunk belonging to the selected paper
2. Analyze each section with the configured **map** model
3. Validate each response against the section schema
4. Combine section analyses with the **reduce** model
5. Validate the final `PaperAnalysis` object
6. Persist the result as JSON

**Prompt design goals:**
- No domain-specific assumptions
- Preserve only explicitly supported evidence
- Separate current-paper findings from cited studies
- Never invent missing fields
- Associate every claim with a page number

---

## Testing

```bash
PYTHONPATH=. pytest -q
```

**Recommended coverage:**
- Metadata propagation
- Parent-child relationships
- Paper-level filtering
- Query deduplication
- Reciprocal Rank Fusion
- Parent aggregation
- Citation generation
- Empty retrieval behavior
- API request validation
- Saved-analysis loading

---

## Evaluation Roadmap

| Category | Metrics |
|---|---|
| Retrieval | Hit Rate@K, Recall@K, MRR, MAP, NDCG@K |
| Generation | Answer relevance, faithfulness, citation correctness, citation completeness, context utilization |
| Operational | Retrieval latency, reranking latency, generation latency, end-to-end latency, failure rate, token consumption |

---

## Troubleshooting

| Issue | Resolution |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from repo root with `PYTHONPATH=. python scripts/query.py` |
| `NVIDIA_API_KEY is missing` | Confirm `.env` exists in the project root with `NVIDIA_API_KEY=your_key` |
| Model reached end of life | Use a currently supported NVIDIA model ID in `config/config.yaml`; rebuild FAISS after changing embeddings |
| Query rewriter returns invalid JSON | Use NVIDIA structured output, disable thinking traces, fall back to the original question; expansion is optional and retrieval continues without it |
| `/v1` endpoint warning | Non-blocking if inference succeeds; review the configured NVIDIA base URL before upgrading |
| API returns `{"detail":"Not Found"}` | Confirm the `/api/v1` prefix, e.g. `http://127.0.0.1:8000/api/v1/papers` |
| Streamlit cannot connect | Start FastAPI first, verify `http://127.0.0.1:8000/api/v1/health`, and confirm the Streamlit sidebar points to `http://127.0.0.1:8000/api/v1` |

---

## Security Notes

- Never commit `.env` files or API keys
- Validate uploaded file types and sizes before ingestion
- Sanitize paper IDs used in filesystem paths
- Restrict CORS origins in production
- Never expose raw model errors or secrets in production API responses
- Add authentication and rate limiting before public deployment
- Treat PDF text as untrusted input and defend prompts against instruction injection

---

## Production Roadmap

**Shipped**
- Multi-PDF ingestion & parent-child indexing
- NVIDIA embeddings and paper-specific retrieval with RRF-ranked parent selection
- Query expansion, citation-grounded answers
- Structured full-paper analysis
- FastAPI backend + Streamlit frontend

**Planned**
- Automated RAG evaluation harness
- Expanded unit and integration test coverage
- Background analysis jobs + Redis caching
- Persistent production-grade vector database
- Authentication and rate limiting
- Docker Compose deployment
- Observability and distributed tracing
- CI/CD pipeline

---

## Design Principles

- **Evidence over fluency** — every answer must be supported by retrieved pages
- **Paper isolation** — retrieval never mixes evidence across papers
- **Configuration over hard-coding** — models and retrieval parameters live in YAML
- **Fail gracefully** — optional query rewriting never blocks retrieval
- **Typed boundaries** — Pydantic validates all structured model and API outputs
- **Separation of concerns** — ingestion, retrieval, generation, analysis, API, and UI stay independent
- **Domain independence** — prompts make no assumptions about research discipline

---

## Author

**Narottam Kumar**
An end-to-end applied AI engineering project spanning document processing, information retrieval, LLM orchestration, backend API design, and interactive application development.

## License

This project is not yet licensed. Add a license (e.g. [MIT](https://opensource.org/licenses/MIT)) before public distribution.
