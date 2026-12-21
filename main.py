"""Command-line interface for the Intelligent Research Assistant."""

import argparse
import sys
from pathlib import Path

# Allow running `python main.py` directly without installing the package first
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Scientific answers frequently contain Greek letters and math symbols. Reconfigure the
# console streams so Windows does not fail with UnicodeEncodeError on cp1252 terminals.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from rag_assistant.chunking import chunk_pages, compute_chunking_stats
from rag_assistant.config import Settings, get_settings
from rag_assistant.embeddings import create_embeddings
from rag_assistant.evaluation import (
    load_validation_set,
    results_to_dataframe,
    run_benchmark_suite,
    save_benchmark_report,
    save_benchmark_responses,
)
from rag_assistant.ingestion import ingest_directory
from rag_assistant.models import ChunkingStrategy, RetrievalMode
from rag_assistant.qa_pipeline import ResearchQAPipeline, create_llm
from rag_assistant.retriever import ResearchRetriever
from rag_assistant.utils import configure_logging
from rag_assistant.vector_store import VectorStoreManager


def _build_services(settings: Settings) -> tuple[VectorStoreManager, ResearchRetriever]:
    """Initialize embedding model, vector store, and retriever."""
    embeddings = create_embeddings(settings)
    vector_store = VectorStoreManager(
        persist_dir=settings.chroma_dir,
        embedding_function=embeddings,
    )
    retriever = ResearchRetriever(
        vector_store=vector_store,
        dense_weight=settings.hybrid_dense_weight,
        rrf_k=settings.rrf_k,
        use_reranker=settings.use_reranker,
        reranker_model=settings.reranker_model,
    )
    return vector_store, retriever


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    """Ingest PDFs and index both fixed and recursive chunks."""
    papers_dir = Path(args.papers_dir) if args.papers_dir else settings.papers_dir
    max_papers = args.max_papers if args.max_papers is not None else settings.max_papers
    pages, report = ingest_directory(
        papers_dir=papers_dir,
        min_required_papers=settings.min_required_papers,
        max_papers=max_papers,
    )

    print(f"PDF files found:      {report.total_files_found}")
    print(
        f"Succeeded papers:     {len(report.succeeded_papers)} "
        f"(min {settings.min_required_papers}, max {max_papers})"
    )
    print(f"Failed files:         {len(report.failed_files)}")
    if report.skipped_excess_files:
        print(f"Skipped (above max):  {len(report.skipped_excess_files)}")
    print(f"Total pages extracted:{report.total_pages_extracted}")

    if not report.meets_minimum_papers:
        print(
            f"[WARNING] Corpus has {len(report.succeeded_papers)} papers, "
            f"below the required minimum of {settings.min_required_papers}."
        )

    for fail in report.failed_files:
        print(f"  - Failed: {fail.filename}: {fail.error}")

    if not pages:
        print("No pages extracted. Exiting.")
        return 1

    fixed_chunks = chunk_pages(
        pages=pages,
        strategy=ChunkingStrategy.FIXED,
        chunk_size=settings.fixed_chunk_size,
        chunk_overlap=settings.fixed_chunk_overlap,
    )
    recursive_chunks = chunk_pages(
        pages=pages,
        strategy=ChunkingStrategy.RECURSIVE,
        chunk_size=settings.recursive_chunk_size,
        chunk_overlap=settings.recursive_chunk_overlap,
    )

    fixed_stats = compute_chunking_stats(
        fixed_chunks,
        ChunkingStrategy.FIXED,
        settings.fixed_chunk_size,
        settings.fixed_chunk_overlap,
    )
    recursive_stats = compute_chunking_stats(
        recursive_chunks,
        ChunkingStrategy.RECURSIVE,
        settings.recursive_chunk_size,
        settings.recursive_chunk_overlap,
    )

    print("\n--- Chunking Comparison ---")
    for st in (fixed_stats, recursive_stats):
        print(
            f"{st.strategy.value:10s} | chunks={st.total_chunks:5d} | "
            f"avg_chars={st.avg_char_length:7.1f} | avg_words={st.avg_word_count:6.1f} | "
            f"size={st.chunk_size}, overlap={st.chunk_overlap}"
        )

    vector_store, _ = _build_services(settings)
    n_fixed = vector_store.index_chunks(fixed_chunks, ChunkingStrategy.FIXED, replace=True)
    n_rec = vector_store.index_chunks(recursive_chunks, ChunkingStrategy.RECURSIVE, replace=True)
    print(
        f"\nIndexed {n_fixed} fixed chunks and {n_rec} recursive chunks into {settings.chroma_dir}."
    )
    return 0


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    """Answer a natural language question with source citations."""
    _, retriever = _build_services(settings)
    llm = create_llm(settings)
    pipeline = ResearchQAPipeline(
        retriever=retriever,
        llm=llm,
        min_relevance_score=settings.min_relevance_score,
    )

    response = pipeline.answer_question(
        question=args.question,
        strategy=ChunkingStrategy(args.strategy),
        mode=RetrievalMode(args.mode),
        top_k=args.k,
    )

    print(f"\nQuestion: {response.question}")
    print(f"Strategy: {response.strategy_used.value} | Mode: {response.retrieval_mode.value}")
    if response.is_abstained:
        print(f"\n[ABSTAINED] {response.answer}")
        if response.abstention_reason:
            print(f"Reason: {response.abstention_reason}")
        return 0

    print(f"\nAnswer:\n{response.answer}\n")
    if response.has_citation_warning:
        print("[WARNING] LLM response did not include inline citation tags; verify sources below.")

    print("Sources:")
    if response.citations:
        for idx, cite in enumerate(response.citations, start=1):
            print(
                f"  [{idx}] {cite.filename} | Page {cite.page_number} | "
                f"Chunk: {cite.chunk_id} | Score: {cite.relevance_score:.3f}"
            )
    else:
        print("  No inline citations were extracted from the answer.")
        if response.retrieved_chunks:
            print("\nRetrieved passages used as context (fallback verification):")
            for idx, chunk in enumerate(response.retrieved_chunks, start=1):
                print(
                    f"  [{idx}] {chunk.filename} | Page {chunk.page_number} | "
                    f"Chunk: {chunk.chunk_id}"
                )
    return 0


def cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    """Run Precision@K, Recall@K, abstention, and per-query answer benchmarks."""
    eval_path = Path(args.eval_file) if args.eval_file else settings.eval_file
    queries = load_validation_set(eval_path)
    _, retriever = _build_services(settings)

    qa_pipeline = None
    if args.with_llm:
        llm = create_llm(settings)
        qa_pipeline = ResearchQAPipeline(
            retriever=retriever,
            llm=llm,
            min_relevance_score=settings.min_relevance_score,
        )

    capture_answers = args.with_llm and not args.legacy_eval
    results = run_benchmark_suite(
        retriever=retriever,
        queries=queries,
        k=args.k,
        min_relevance_score=settings.min_relevance_score,
        qa_pipeline=qa_pipeline,
        capture_answers=capture_answers,
    )

    df = results_to_dataframe(results)
    print("\n--- Experimental Results ---")
    print(df.to_string(index=False))

    csv_path, json_path = save_benchmark_report(results, settings.results_dir)
    print(f"\nSaved summary CSV to: {csv_path}")
    print(f"Saved detailed JSON to: {json_path}")
    if capture_answers:
        responses_path = save_benchmark_responses(results, settings.results_dir)
        print(f"Saved per-query responses CSV to: {responses_path}")
    elif args.legacy_eval:
        print("Legacy mode: per-query responses CSV not written.")
    else:
        print("Pass --with-llm to capture per-query responses.")
    return 0


def cmd_stats(settings: Settings) -> int:
    """Print current ChromaDB collection statistics."""
    vector_store, _ = _build_services(settings)
    for strategy in (ChunkingStrategy.FIXED, ChunkingStrategy.RECURSIVE):
        count = vector_store.get_chunk_count(strategy)
        files = vector_store.get_indexed_filenames(strategy)
        print(f"{strategy.value:10s} | papers={len(files):3d} | chunks={count:6d}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Intelligent Research Assistant (RAG) CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Ingest PDFs and build vector indexes.")
    ingest_p.add_argument("--papers-dir", type=str, default=None, help="Directory with PDF papers.")
    ingest_p.add_argument(
        "--max-papers",
        type=int,
        choices=list(range(20, 55, 5)),
        default=None,
        help="Maximum papers to ingest (20 to 50, incrementing by 5).",
    )

    ask_p = subparsers.add_parser("ask", help="Ask a scientific question.")
    ask_p.add_argument("question", type=str, help="Natural language question.")
    ask_p.add_argument("--strategy", choices=["fixed", "recursive"], default="recursive")
    ask_p.add_argument("--mode", choices=["dense", "hybrid"], default="hybrid")
    ask_p.add_argument("--k", type=int, default=5)

    eval_p = subparsers.add_parser("evaluate", help="Run evaluation benchmark suite.")
    eval_p.add_argument("--eval-file", type=str, default=None, help="Validation JSON path.")
    eval_p.add_argument("--k", type=int, default=5)
    eval_p.add_argument(
        "--with-llm",
        action="store_true",
        help=(
            "Generate LLM answers during evaluation. In the default per-query mode this "
            "answers every query; in legacy mode it only checks unanswerable queries."
        ),
    )
    eval_p.add_argument(
        "--legacy-eval",
        action="store_true",
        help=(
            "Use the legacy evaluation flow: LLM abstention checks only for unanswerable "
            "queries and no per-query responses CSV."
        ),
    )

    subparsers.add_parser("stats", help="Show indexed corpus statistics.")
    return parser


def main() -> int:
    """CLI entry point."""
    configure_logging()
    settings = get_settings()
    settings.ensure_directories()

    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        return cmd_ingest(args, settings)
    if args.command == "ask":
        return cmd_ask(args, settings)
    if args.command == "evaluate":
        return cmd_evaluate(args, settings)
    if args.command == "stats":
        return cmd_stats(settings)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
