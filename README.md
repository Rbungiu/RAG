# Intelligent Research Assistant using Retrieval-Augmented Generation (RAG)

A Python RAG system built with **LangChain**, **ChromaDB**, **PyMuPDF**, **SentenceTransformers / BGE**, **BM25 Hybrid Search**, and **Streamlit** for answering scientific questions across a collection of research articles with verifiable citations and hallucination guardrails.

## Implemented Features (FR1–FR9)

- **FR1 — Multi-PDF Support**: Upload multiple PDFs via Streamlit or drop them into `data/papers/` (tracks progress toward the 20+ scientific articles requirement).
- **FR2 — Document Ingestion Pipeline**: Page-level PDF text extraction via PyMuPDF (`fitz`), scientific text cleaning (Unicode NFKC normalization, hyphenation repair, header/footer noise removal), and metadata extraction (`title`, `authors`, `total_pages`, SHA-256 hash).
- **FR3 — Chunking Strategies & Comparison**: Implements both **Fixed-Size Chunking** (`CharacterTextSplitter`) and **Recursive Chunking** (`RecursiveCharacterTextSplitter`) with deterministic `chunk_id`s and comparative statistics.
- **FR4 — Embedding Generation**: Defaults to local `BAAI/bge-small-en-v1.5` via `HuggingFaceEmbeddings`, with optional `OpenAIEmbeddings`. BGE models use their official query-side retrieval instruction (configurable via `RAG_EMBEDDING_QUERY_PREFIX`), which improves dense Recall@5 without changing indexed documents.
- **FR5 — Persistent Vector Database**: Stores separate ChromaDB collections (`papers_fixed`, `papers_recursive`) with cosine similarity.
- **FR6 & FR7 — Grounded Q&A with Mandatory Citations**: Every answer includes `filename`, `page_number`, and `chunk_id` inline and in structured source cards. Numeric references (`[1, 3]`) and malformed tags (`[1 | p. 2 | Chunk ID: ...]`) are normalized to the canonical citation format. If an answer contains no citations, the pipeline retries once with a citation-repair prompt. If that retry fails, the substantive answer is kept with a citation warning and the UI/CLI shows the retrieved passages as fallback sources.
- **FR8 — Hallucination Mitigation**: A retrieval relevance threshold rejects queries with no sufficiently similar context. When retrieval passes the gate but the model still abstains, one evidence-focused recovery attempt is made before abstaining; a cited answer also overrides a contradictory `"abstained": true` flag.
- **FR9 — Evaluation Module**: Computes `Precision@K`, `Recall@K`, `MRR`, and `Abstention Accuracy` across **Fixed Chunking**, **Recursive Chunking**, and **Hybrid Search** (Dense + BM25 via Reciprocal Rank Fusion, plus optional Cross-Encoder reranking). The expanded `validation_set_v2.json` covers all 37 papers with 67 queries (57 answerable, 10 unanswerable), including 20 theorem-level and cross-page queries; q41-q60 target exact statements, formulas, and multi-page methods rather than abstracts, and q61-q67 cover the 7 longer papers added to the corpus; `results/validation_set_v1/` preserves the original 20-query artifacts. Metrics are page-level by default so the same ground truth applies to both chunking strategies; chunk IDs are strategy-specific and are not used as cross-strategy targets.

## Project Structure

```text
.
├── app.py                              # Streamlit web UI
├── download_arxiv.py                   # Standalone arXiv paper downloader script
├── main.py                             # CLI entry point (ingest, ask, evaluate, stats)
├── requirements.txt
├── pyproject.toml
├── .env.example
├── data/
│   ├── papers/                         # Place >= 20 scientific PDFs here
│   └── eval/
│       ├── validation_set.json         # Core 20-query set (16 answerable + 4 unanswerable)
│       ├── validation_set_v2.json      # Expanded 67-query set (57 answerable + 10 unanswerable)
│       └── validation_set.sample.json  # Validation query schema & sample
├── src/rag_assistant/
│   ├── config.py
│   ├── models.py
│   ├── utils.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── qa_pipeline.py
│   └── evaluation.py
└── tests/
```

## Installation

1. Create and activate a Python virtual environment (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to set `OPENAI_API_KEY` (or configure `RAG_LLM_PROVIDER=ollama` for a local Ollama model).

## Usage

### Option 1: Streamlit Web App (Recommended for Demo)

```bash
streamlit run app.py
```

### Option 2: Download Papers from arXiv + CLI

```bash
# 0. Download 20-50 scientific papers for any topic (e.g., Machine Learning, Differential Geometry, Biological Chemistry)
python download_arxiv.py --topic "Machine Learning" --count 25
python download_arxiv.py --list-topics

# 1. Ingest all PDFs in data/papers/ and index Fixed + Recursive collections
python main.py ingest --papers-dir data/papers --max-papers 50

# 2. Ask a question using Recursive chunking + Hybrid Search
python main.py ask "What are the key advantages of Retrieval-Augmented Generation?" --strategy recursive --mode hybrid --k 5

# 3. Run the evaluation benchmark (Fixed vs. Recursive vs. Hybrid Search)
#    validation_set_v2.json: 67 queries, all 37 papers covered
#    (57 answerable + 10 unanswerable)
python main.py evaluate --eval-file data/eval/validation_set_v2.json --k 5

# Include LLM answers for every query in results/benchmark_responses.csv
python main.py evaluate --eval-file data/eval/validation_set_v2.json --k 5 --with-llm

# Use the legacy evaluation flow (LLM abstention checks only, no responses CSV)
python main.py evaluate --eval-file data/eval/validation_set_v2.json --k 5 --with-llm --legacy-eval

# The original 20-query benchmark artifacts are preserved in
# results/validation_set_v1/ for comparison.

# 4. Inspect indexed statistics
python main.py stats
```

## Development Checks

Install the development tooling once:

```bash
pip install -e ".[dev]"
```

Then run linting, formatting verification, and tests:

```bash
ruff check .
ruff format --check .
pytest
```
