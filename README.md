AI Research Paper Analyzer

<p align="center">
  <strong>Production-oriented, paper-specific RAG for research analysis and evidence-grounded question answering.</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-RAG-1C3C3C">
  <img alt="NVIDIA" src="https://img.shields.io/badge/NVIDIA-AI_Endpoints-76B900?logo=nvidia&logoColor=white">
  <img alt="FAISS" src="https://img.shields.io/badge/FAISS-Vector_Search-0467DF">
</p>

Overview

AI Research Paper Analyzer is an end-to-end Retrieval-Augmented Generation system for ingesting, indexing, analyzing, and querying multiple research papers.

The project combines hierarchical parent-child retrieval, multi-query expansion, reciprocal rank fusion, NVIDIA reranking, structured paper analysis, and page-level citations. Every question is scoped to a selected paper_id, preventing evidence from different papers from being mixed.

The analyzer is domain-independent. It can process experimental, theoretical, qualitative, quantitative, review, survey, and case-study papers without assuming that every paper contains machine-learning models or datasets.

Key features

Multi-PDF ingestion and indexing

Stable paper IDs and document metadata

Parent-child recursive chunking

NVIDIA embeddings

FAISS vector search with paper-level metadata filtering

Multi-query expansion for better recall

Reciprocal Rank Fusion across rewritten queries

Parent-context reconstruction

NVIDIA document reranking

Evidence-grounded answers with page citations

Map-reduce full-paper analysis

Pydantic structured outputs

FastAPI backend with interactive OpenAPI documentation

Postman-ready API endpoints

Streamlit frontend

Defensive validation and graceful fallbacks

System architecture

flowchart TD
    A[Research PDFs] --> B[PDF ingestion]
    B --> C[Text cleaning and metadata]
    C --> D[Parent-child chunking]
    D --> E[Child chunks]
    D --> F[Parent documents]
    E --> G[NVIDIA embeddings]
    G --> H[FAISS index]
    F --> I[Parent JSON store]
    H --> J[Paper-filtered retrieval]
    I --> J
    J --> K[NVIDIA reranker]
    K --> L[RAG answer and citations]
    I --> M[Map-reduce paper analysis]
    L --> N[FastAPI]
    M --> N
    N --> O[Streamlit and Postman]

Retrieval flow

flowchart TD
    A[Paper ID and question] --> B[Query expansion]
    B --> C[Original plus rewritten queries]
    C --> D[FAISS child retrieval]
    D --> E[Paper ID metadata filter]
    E --> F[Reciprocal Rank Fusion]
    F --> G[Parent aggregation]
    G --> H[NVIDIA reranking]
    H --> I[Top parent contexts]
    I --> J[Grounded answer]
    J --> K[Page citations]

Why parent-child retrieval?

Small chunks improve embedding precision, but they often lack enough context for answer generation. Large chunks preserve context, but their embeddings are less precise.

This project uses both:

Document type

Role

Typical size

Child chunk

Embedded and retrieved

500 characters/tokens

Parent chunk

Returned as generation context

2,000 characters/tokens

Only child chunks are stored in FAISS. After retrieval, their parent_id values are used to load the corresponding parent documents.

Project structure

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

Technology stack

Layer

Technology

Language

Python

LLM orchestration

LangChain

Model provider

NVIDIA AI Endpoints

Vector database

FAISS

Structured validation

Pydantic

API

FastAPI and Uvicorn

Frontend

Streamlit

PDF processing

PyPDF/LangChain PDF loader

Configuration

YAML and environment variables

Model roles

Model IDs are configuration-driven and can be replaced without modifying application code.

Stage

Responsibility

Generation model

Citation-grounded question answering

Map model

Section-level structured extraction

Reduce model

Full-paper aggregation

Query rewriter

Alternative semantic-search queries

Embedding model

Child-chunk vector representations

Reranker

Final parent-document relevance ranking

Example configuration:

project:
  name: "research-paper-analyzer"
  version: "1.0.0"

models:
  generation:
    provider: "nvidia"
    model: "nvidia/nemotron-3-nano-30b-a3b"
    temperature: 0.0
    max_tokens: 2048

  analysis:
    map_model: "nvidia/nemotron-3-nano-30b-a3b"
    reduce_model: "nvidia/nemotron-3-super-120b-a12b"
    temperature: 0.1
    map_max_tokens: 1000
    reduce_max_tokens: 4096

  query_rewriter:
    provider: "nvidia"
    model: "nvidia/nemotron-3-nano-30b-a3b"
    temperature: 0.1
    max_tokens: 400
    number_of_queries: 3

  embeddings:
    provider: "nvidia"
    model: "nvidia/nemotron-3-embed-1b"
    dimensions: 2048

  reranker:
    provider: "nvidia"
    model: "nvidia/llama-nemotron-rerank-vl-1b-v2"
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

NVIDIA-hosted model availability can change. If a configured model is retired, replace its ID in config/config.yaml with another compatible model available to your account.

Getting started

Prerequisites

Python 3.11 or 3.12 recommended

NVIDIA API key

Git

1. Clone the repository

git clone <your-repository-url>
cd AI_Paper_analyser_using_RAG

2. Create a virtual environment

macOS/Linux:

python3 -m venv .venv
source .venv/bin/activate

Windows PowerShell:

python -m venv .venv
.venv\Scripts\Activate.ps1

3. Install dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt

Core packages include:

fastapi
uvicorn[standard]
streamlit
requests
python-dotenv
pyyaml
pydantic
faiss-cpu
langchain
langchain-core
langchain-nvidia-ai-endpoints

4. Configure environment variables

Create .env in the project root:

NVIDIA_API_KEY=your_nvidia_api_key
API_BASE_URL=http://127.0.0.1:8000/api/v1

Never commit .env or API keys to version control.

5. Add research papers

Place PDFs inside:

data/raw/

Example:

data/raw/
├── SentimentProjec45.pdf
└── TestPaper2.pdf

6. Run ingestion

PYTHONPATH=. python scripts/ingest.py

Expected output:

Total PDF pages: 13
Parent chunks: 36
Child chunks: 155
Parents saved: storage/metadata/parent_documents.json
FAISS index saved: storage/faiss
Ingestion completed successfully

Re-run ingestion after adding PDFs or changing chunking, embedding, or document-metadata configuration.

Command-line usage

Ask a paper-specific question

PYTHONPATH=. python scripts/query.py

Example:

Enter paper ID: TestPaper2
Ask a question about the research paper: What is the main objective of this research?

The response includes:

Grounded answer

Source citations

Page numbers

Expanded queries

Parent candidate count

Reranked parent count

Generate a complete paper analysis

PYTHONPATH=. python scripts/analyze.py

Example:

Enter paper ID: TestPaper2

Generated analyses are stored under:

data/processed/analysis/

Running the API

Start FastAPI from the project root:

PYTHONPATH=. uvicorn app.api.main:app --reload

Available locally at:

http://127.0.0.1:8000

Interactive documentation:

Swagger UI: http://127.0.0.1:8000/docs

OpenAPI JSON: http://127.0.0.1:8000/openapi.json

API endpoints

Method

Endpoint

Purpose

GET

/

Service information

GET

/api/v1/health

Health check

GET

/api/v1/papers

List indexed papers

GET

/api/v1/papers/{paper_id}

Get indexed-paper details

POST

/api/v1/query

Ask a paper-specific question

POST

/api/v1/analysis/{paper_id}

Generate complete analysis

GET

/api/v1/analysis/{paper_id}

Load saved analysis

Query request

curl -X POST \
  http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "paper_id": "TestPaper2",
    "question": "What is the main objective of this research?"
  }'

Example response:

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

Reranker scores can be negative because they are relative relevance logits. Ranking order matters: a higher score is more relevant, even when both scores are negative.

Postman usage

For paper question answering:

Select POST.

Enter http://127.0.0.1:8000/api/v1/query.

Select Body → raw → JSON.

Send:

{
  "paper_id": "TestPaper2",
  "question": "What dataset was used in this research?"
}

Use /query for questions. The /analysis/{paper_id} endpoint intentionally analyzes the entire paper and can take several minutes.

Running the Streamlit frontend

Keep FastAPI running in the first terminal. Open another terminal and run:

PYTHONPATH=. streamlit run app/streamlit_app.py

Open:

http://localhost:8501

The frontend provides:

API health status

Indexed-paper selector

Paper-specific question answering

Citation table

Retrieval diagnostics

Saved-analysis loading

Complete-analysis generation

Structured paper-analysis rendering

Metadata contract

Every child and parent document must include a stable metadata contract:

{
  "paper_id": "TestPaper2",
  "file_name": "TestPaper2.pdf",
  "page_number": 4,
  "parent_id": "parent_de2fd74a6a32ba72",
  "chunk_type": "parent"
}

Child documents additionally require a unique child_id and chunk_type: child.

Paper-specific retrieval depends on paper_id. If existing FAISS documents do not contain it, fix ingestion metadata and rebuild the index.

Full-paper analysis

The analysis pipeline uses map-reduce processing:

Load every parent chunk belonging to the selected paper.

Analyze each section using the configured map model.

Validate each response against the section schema.

Combine section analyses using the reduce model.

Validate the final PaperAnalysis object.

Save the result as JSON.

The prompts are designed to:

Avoid domain-specific assumptions

Preserve explicitly supported evidence

Separate current-paper findings from cited studies

Avoid inventing missing fields

Associate evidence with page numbers

Testing

Run the complete test suite:

PYTHONPATH=. pytest -q

Recommended coverage:

Metadata propagation

Parent-child relationships

Paper-level filtering

Query deduplication

Reciprocal Rank Fusion

Parent aggregation

Citation generation

Empty retrieval behavior

API request validation

Saved-analysis loading

Evaluation roadmap

The evaluation layer should report both retrieval and generation quality.

Retrieval metrics

Hit Rate@K

Recall@K

Mean Reciprocal Rank

Mean Average Precision

NDCG@K

Generation metrics

Answer relevance

Faithfulness

Citation correctness

Citation completeness

Context utilization

Operational metrics

Retrieval latency

Reranking latency

Generation latency

End-to-end latency

Failure rate

Token consumption

Troubleshooting

ModuleNotFoundError: No module named 'src'

Run commands from the repository root with:

PYTHONPATH=. python scripts/query.py

NVIDIA_API_KEY is missing

Confirm .env exists in the project root:

NVIDIA_API_KEY=your_key

Model reached end of life

Replace the unavailable model ID in config/config.yaml. Model selection is configuration-driven, so application code does not need to change.

Query rewriter returns invalid JSON

Use NVIDIA structured output, disable thinking traces, and retain the original question as a fallback. Query expansion is optional; retrieval should continue when rewriting fails.

/v1 endpoint warning

This warning is non-blocking when inference succeeds. Review the configured NVIDIA base URL before upgrading the integration package.

API returns {"detail":"Not Found"}

Confirm the /api/v1 prefix is present:

http://127.0.0.1:8000/api/v1/papers

Streamlit cannot connect

Start FastAPI first and confirm:

http://127.0.0.1:8000/api/v1/health

Then verify the Streamlit sidebar uses:

http://127.0.0.1:8000/api/v1

Security notes

Never commit .env files or API keys.

Validate uploaded file types and sizes before ingestion.

Sanitize paper IDs used in filesystem paths.

Restrict CORS origins in production.

Do not expose raw model errors or secrets in production API responses.

Add authentication and rate limiting before public deployment.

Treat PDF text as untrusted input and defend prompts against instruction injection.

Production roadmap

Multi-PDF ingestion

Parent-child indexing

NVIDIA embeddings

Paper-specific retrieval

Query expansion

NVIDIA reranking

Citation-grounded answers

Structured full-paper analysis

FastAPI backend

Streamlit frontend

Automated RAG evaluation

Unit and integration test coverage

Background analysis jobs

Redis caching

Persistent production vector database

Authentication and rate limiting

Docker Compose deployment

Observability and tracing

CI/CD pipeline

Design principles

Evidence over fluency — answers must be supported by retrieved pages.

Paper isolation — retrieval never mixes selected-paper evidence with other documents.

Configuration over hard-coding — models and retrieval parameters live in YAML.

Fail gracefully — optional query rewriting must not stop retrieval.

Typed boundaries — Pydantic validates structured model and API outputs.

Separation of concerns — ingestion, retrieval, generation, analysis, API, and UI remain independent.

Domain independence — prompts do not assume a specific research discipline.

Author

Narottam Kumar

Built as an end-to-end applied AI engineering project covering document processing, information retrieval, LLM orchestration, backend APIs, and interactive application development.

License

Add a license before distributing the project publicly. The MIT License is a common choice for open-source educational projects.
