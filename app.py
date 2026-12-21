
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure src/ is importable when launched via `streamlit run app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rag_assistant.arxiv_downloader import download_arxiv_papers
from rag_assistant.chunking import chunk_pages, compute_chunking_stats
from rag_assistant.config import Settings, get_settings
from rag_assistant.embeddings import create_embeddings
from rag_assistant.evaluation import (
    load_validation_set,
    responses_to_dataframe,
    results_to_dataframe,
    run_benchmark_suite,
    save_benchmark_report,
    save_benchmark_responses,
)
from rag_assistant.ingestion import compute_corpus_statistics, ingest_directory
from rag_assistant.models import ChunkingStrategy, RetrievalMode, ValidationQuery
from rag_assistant.qa_pipeline import ResearchQAPipeline, create_llm
from rag_assistant.retriever import ResearchRetriever
from rag_assistant.utils import configure_logging
from rag_assistant.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


@st.cache_resource
def load_vector_store(
    chroma_dir: str,
    embedding_provider: str,
    embedding_model: str,
    openai_api_key: str | None,
) -> VectorStoreManager:
    """Create and cache the VectorStoreManager across Streamlit reruns."""
    settings = Settings(
        RAG_CHROMA_DIR=Path(chroma_dir),
        RAG_EMBEDDING_PROVIDER=embedding_provider,  # type: ignore[arg-type]
        RAG_EMBEDDING_MODEL=embedding_model,
        OPENAI_API_KEY=openai_api_key,
    )
    embeddings = create_embeddings(settings)
    return VectorStoreManager(
        persist_dir=settings.chroma_dir,
        embedding_function=embeddings,
    )


def build_retriever(
    vector_store: VectorStoreManager,
    settings: Settings,
    use_reranker: bool,
) -> ResearchRetriever:
    """Instantiate ResearchRetriever with current UI settings."""
    return ResearchRetriever(
        vector_store=vector_store,
        dense_weight=settings.hybrid_dense_weight,
        rrf_k=settings.rrf_k,
        use_reranker=use_reranker,
        reranker_model=settings.reranker_model,
    )


def save_uploaded_pdfs(uploaded_files: list, target_dir: Path) -> list[Path]:
    """Save uploaded Streamlit PDF buffers safely into ``target_dir``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for uploaded in uploaded_files:
        safe_name = Path(uploaded.name).name
        dest = target_dir / safe_name
        dest.write_bytes(uploaded.getvalue())
        saved_paths.append(dest)
    return saved_paths


def main() -> None:
    """Render the Streamlit Intelligent Research Assistant UI."""
    configure_logging()
    st.set_page_config(
        page_title="Intelligent Research Assistant (RAG)",
        layout="wide",
    )

    base_settings = get_settings()
    base_settings.ensure_directories()

    st.title("Intelligent Research Assistant")
    st.caption(
        "Retrieval-Augmented Generation for scientific literature with grounded citations, "
        "chunking comparison, hybrid search, and automated evaluation."
    )

    # --- Sidebar Configuration ---
    with st.sidebar:
        st.header("Configuration")

        strategy_choice = st.selectbox(
            "Chunking Strategy (FR3)",
            options=[ChunkingStrategy.RECURSIVE.value, ChunkingStrategy.FIXED.value],
            index=0,
        )
        retrieval_choice = st.selectbox(
            "Retrieval Mode",
            options=[RetrievalMode.HYBRID.value, RetrievalMode.DENSE.value],
            index=0,
            help="Hybrid combines Dense Vector Search + BM25 via Reciprocal Rank Fusion.",
        )
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=15, value=base_settings.top_k)
        min_rel = st.slider(
            "Hallucination Gate Threshold (FR8)",
            min_value=0.0,
            max_value=0.95,
            value=float(base_settings.min_relevance_score),
            step=0.05,
            help="Abstain if top retrieved relevance falls below this score.",
        )
        use_reranker = st.checkbox(
            "Enable Cross-Encoder Reranking",
            value=base_settings.use_reranker,
        )

        st.divider()
        st.subheader("LLM Settings (FR6)")
        llm_provider = st.selectbox(
            "LLM Provider",
            options=["openai", "openai_compatible", "ollama"],
            index=["openai", "openai_compatible", "ollama"].index(base_settings.llm_provider),
        )
        llm_model = st.text_input("LLM Model", value=base_settings.llm_model)
        api_key_input = st.text_input(
            "API Key (if required)",
            value=base_settings.openai_api_key or "",
            type="password",
        )
        base_url_input = st.text_input(
            "Custom Base URL (optional)",
            value=base_settings.openai_base_url or "",
        )

    runtime_settings = Settings(
        RAG_PAPERS_DIR=base_settings.papers_dir,
        RAG_CHROMA_DIR=base_settings.chroma_dir,
        RAG_EMBEDDING_PROVIDER=base_settings.embedding_provider,
        RAG_EMBEDDING_MODEL=base_settings.embedding_model,
        RAG_LLM_PROVIDER=llm_provider,  # type: ignore[arg-type]
        RAG_LLM_MODEL=llm_model,
        OPENAI_API_KEY=api_key_input or None,
        RAG_OPENAI_BASE_URL=base_url_input or None,
        RAG_OLLAMA_BASE_URL=base_settings.ollama_base_url,
        RAG_TOP_K=top_k,
        RAG_MIN_RELEVANCE_SCORE=min_rel,
        RAG_USE_RERANKER=use_reranker,
    )

    vector_store = load_vector_store(
        chroma_dir=str(runtime_settings.chroma_dir),
        embedding_provider=runtime_settings.embedding_provider,
        embedding_model=runtime_settings.embedding_model,
        openai_api_key=runtime_settings.openai_api_key,
    )
    retriever = build_retriever(vector_store, runtime_settings, use_reranker=use_reranker)

    tab_qa, tab_ingest, tab_chunking, tab_eval = st.tabs(
        [
            "Research Q&A",
            "Corpus & Ingestion",
            "Chunking Comparison",
            "Evaluation & Hallucination",
        ]
    )

    # --- Tab 1: Q&A Interface (FR6, FR7, FR8) ---
    with tab_qa:
        selected_strategy = ChunkingStrategy(strategy_choice)
        indexed_count = vector_store.get_chunk_count(selected_strategy)
        indexed_files = vector_store.get_indexed_filenames(selected_strategy)

        col1, col2, col3 = st.columns(3)
        col1.metric("Indexed Papers", len(indexed_files))
        col2.metric(f"Indexed Chunks ({selected_strategy.value})", indexed_count)
        col3.metric("Retrieval Mode", retrieval_choice.upper())

        if indexed_count == 0:
            st.info(
                "No chunks indexed yet for this strategy. Go to the **Corpus & Ingestion** tab "
                "to upload and index your scientific PDFs."
            )

        if "qa_history" not in st.session_state:
            st.session_state.qa_history = []

        question = st.chat_input("Ask a scientific question across your uploaded papers...")
        if question:
            if indexed_count == 0:
                st.warning("Please ingest and index PDF documents before asking questions.")
            else:
                with st.spinner("Retrieving relevant scientific passages and generating answer..."):
                    try:
                        llm = create_llm(runtime_settings)
                        pipeline = ResearchQAPipeline(
                            retriever=retriever,
                            llm=llm,
                            min_relevance_score=min_rel,
                        )
                        response = pipeline.answer_question(
                            question=question,
                            strategy=selected_strategy,
                            mode=RetrievalMode(retrieval_choice),
                            top_k=top_k,
                        )
                        st.session_state.qa_history.append(response)
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("Failed to generate an answer.")
                        st.error(f"Error generating answer: {exc}")

        for item in reversed(st.session_state.qa_history):
            with st.container(border=True):
                st.markdown(f"**Question:** {item.question}")
                if item.is_abstained:
                    st.warning(f"**Abstained (Hallucination Guardrail):** {item.answer}")
                    if item.abstention_reason:
                        st.caption(f"Reason: {item.abstention_reason}")
                else:
                    st.markdown(item.answer)
                    if item.has_citation_warning:
                        st.info(
                            "Note: Inline citations were sparse in the generated prose; "
                            "verify the exact retrieved sources below."
                        )

                if item.citations:
                    with st.expander(f"Source Citations ({len(item.citations)})", expanded=True):
                        for idx, cite in enumerate(item.citations, start=1):
                            st.markdown(
                                f"**[{idx}] `{cite.filename}`** - Page **{cite.page_number}** "
                                f"| Chunk ID: `{cite.chunk_id}` "
                                f"| Score: `{cite.relevance_score:.3f}`"
                            )
                            st.caption(cite.excerpt)
                elif not item.is_abstained and item.retrieved_chunks:
                    with st.expander("Retrieved Sources (Fallback)", expanded=False):
                        st.caption(
                            "No inline citations were found in the generated answer. "
                            "These are the retrieved passages the answer was conditioned on; "
                            "verify that they support each claim."
                        )
                        for idx, chunk in enumerate(item.retrieved_chunks, start=1):
                            st.markdown(
                                f"**[{idx}] `{chunk.filename}`** - Page **{chunk.page_number}** "
                                f"| Chunk ID: `{chunk.chunk_id}`"
                            )
                            excerpt = chunk.text[:400].strip()
                            if len(chunk.text) > 400:
                                excerpt += "..."
                            st.caption(excerpt)

    # --- Tab 2: Corpus & Ingestion (FR1, FR2) ---
    with tab_ingest:
        st.subheader("Upload & Index Scientific Articles (FR1, FR2)")
        paper_limit = st.slider(
            "Maximum Scientific Papers to Use (min 20, max 50, step 5)",
            min_value=20,
            max_value=50,
            value=runtime_settings.max_papers,
            step=5,
            help=(
                "Configure how many scientific PDFs to ingest and index "
                "(minimum 20, maximum 50, incrementing by 5)."
            ),
        )

        existing_pdfs = sorted(runtime_settings.papers_dir.glob("*.pdf"))
        progress_val = min(1.0, len(existing_pdfs) / runtime_settings.min_required_papers)
        st.progress(
            progress_val,
            text=(
                f"Papers in corpus directory: {len(existing_pdfs)} "
                f"(minimum {runtime_settings.min_required_papers}, selected max {paper_limit})"
            ),
        )
        if len(existing_pdfs) > paper_limit:
            st.info(
                f"Found {len(existing_pdfs)} PDFs in `{runtime_settings.papers_dir}`; "
                f"ingestion will use the first {paper_limit} files alphabetically."
            )

        uploaded = st.file_uploader(
            "Upload scientific PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded:
            saved = save_uploaded_pdfs(uploaded, runtime_settings.papers_dir)
            st.success(f"Saved {len(saved)} PDF(s) to `{runtime_settings.papers_dir}`.")

        with st.expander("Download Scientific Papers from arXiv"):
            arxiv_topic = st.text_input(
                "Scientific Domain / Topic",
                value="Machine Learning",
                help=(
                    "Examples: Machine Learning, Differential Geometry, Biological Chemistry, "
                    "math.DG, Quantum Computing."
                ),
            )
            arxiv_sort = st.selectbox(
                "Sort arXiv Results By",
                options=["relevance", "submittedDate", "lastUpdatedDate"],
                index=0,
            )
            if st.button(f"Download {paper_limit} Papers from arXiv"):
                if not arxiv_topic.strip():
                    st.warning("Please enter a scientific topic or arXiv category.")
                else:
                    with st.spinner(
                        f"Downloading up to {paper_limit} '{arxiv_topic}' papers from arXiv..."
                    ):
                        try:
                            dl_report = download_arxiv_papers(
                                topic=arxiv_topic,
                                count=int(paper_limit),
                                output_dir=runtime_settings.papers_dir,
                                sort_by=arxiv_sort,
                            )
                            st.success(
                                f"Downloaded {len(dl_report.downloaded_paths)} new paper(s), "
                                f"skipped {len(dl_report.skipped_existing)} existing. "
                                f"(Query: `{dl_report.resolved_query}`)"
                            )
                            if dl_report.failed_items:
                                st.warning(
                                    f"{len(dl_report.failed_items)} item(s) failed to download."
                                )
                        except Exception as exc:  # noqa: BLE001
                            logger.exception("arXiv download failed.")
                            st.error(f"arXiv download failed: {exc}")

        col_chunk_size, col_overlap = st.columns(2)
        chunk_size = col_chunk_size.number_input(
            "Chunk Size (characters)",
            min_value=200,
            max_value=4000,
            value=runtime_settings.recursive_chunk_size,
            step=100,
        )
        chunk_overlap = col_overlap.number_input(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=1000,
            value=runtime_settings.recursive_chunk_overlap,
            step=50,
        )

        if st.button("Run Ingestion & Index Both Strategies", type="primary"):
            with st.spinner("Extracting, cleaning, chunking, and embedding PDFs..."):
                try:
                    pages, report = ingest_directory(
                        papers_dir=runtime_settings.papers_dir,
                        min_required_papers=runtime_settings.min_required_papers,
                        max_papers=int(paper_limit),
                    )
                    if not report.meets_minimum_papers:
                        st.warning(
                            f"Found {len(report.succeeded_papers)} valid papers "
                            f"(minimum requirement is {runtime_settings.min_required_papers}, "
                            f"maximum {paper_limit})."
                        )

                    if report.skipped_excess_files:
                        with st.expander(
                            f"Skipped {len(report.skipped_excess_files)} Excess PDF(s) "
                            f"Above Limit ({paper_limit})"
                        ):
                            for skipped in report.skipped_excess_files:
                                st.write(skipped)

                    if report.failed_files:
                        with st.expander("Failed Files", expanded=True):
                            for fail in report.failed_files:
                                st.error(f"{fail.filename}: {fail.error}")

                    if pages:
                        fixed_chunks = chunk_pages(
                            pages=pages,
                            strategy=ChunkingStrategy.FIXED,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                        )
                        rec_chunks = chunk_pages(
                            pages=pages,
                            strategy=ChunkingStrategy.RECURSIVE,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                        )
                        vector_store.index_chunks(
                            fixed_chunks, ChunkingStrategy.FIXED, replace=True
                        )
                        vector_store.index_chunks(
                            rec_chunks, ChunkingStrategy.RECURSIVE, replace=True
                        )
                        retriever.invalidate_bm25_cache()

                        st.session_state.last_chunk_stats = [
                            compute_chunking_stats(
                                fixed_chunks,
                                ChunkingStrategy.FIXED,
                                int(chunk_size),
                                int(chunk_overlap),
                            ),
                            compute_chunking_stats(
                                rec_chunks,
                                ChunkingStrategy.RECURSIVE,
                                int(chunk_size),
                                int(chunk_overlap),
                            ),
                        ]
                        st.session_state.last_papers = [
                            p.model_dump() for p in report.succeeded_papers
                        ]
                        st.session_state.last_file_stats = [
                            s.model_dump() for s in compute_corpus_statistics(pages)
                        ]
                        st.success(
                            f"Indexed {len(fixed_chunks)} Fixed chunks and "
                            f"{len(rec_chunks)} Recursive chunks from "
                            f"{len(report.succeeded_papers)} papers."
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Ingestion failed.")
                    st.error(f"Ingestion failed: {exc}")

        if "last_papers" in st.session_state and st.session_state.last_papers:
            st.subheader("Extracted Paper Metadata")
            papers_df = pd.DataFrame(st.session_state.last_papers)[
                ["filename", "title", "authors", "total_pages"]
            ]
            st.dataframe(papers_df, use_container_width=True)

        if "last_file_stats" in st.session_state and st.session_state.last_file_stats:
            st.subheader("Document Size and Text Statistics (FR2)")
            stats_df = pd.DataFrame(st.session_state.last_file_stats)
            display_df = stats_df.rename(
                columns={
                    "filename": "File",
                    "size_mb": "Size (MB)",
                    "total_pages": "Pages",
                    "word_count": "Words",
                    "character_count": "Characters",
                }
            )[["File", "Size (MB)", "Pages", "Words", "Characters"]]
            st.dataframe(display_df, use_container_width=True)

            totals = stats_df[["size_mb", "total_pages", "word_count", "character_count"]].sum()
            col_size, col_pages, col_words, col_chars = st.columns(4)
            col_size.metric("Total Size (MB)", f"{totals['size_mb']:.2f}")
            col_pages.metric("Total Pages", int(totals["total_pages"]))
            col_words.metric("Total Words", f"{int(totals['word_count']):,}")
            col_chars.metric("Total Characters", f"{int(totals['character_count']):,}")

    # --- Tab 3: Chunking Strategy Comparison (FR3) ---
    with tab_chunking:
        st.subheader("Fixed-Size vs. Recursive Chunking Comparison (FR3)")
        fixed_all = vector_store.get_all_chunks(ChunkingStrategy.FIXED)
        rec_all = vector_store.get_all_chunks(ChunkingStrategy.RECURSIVE)

        if not fixed_all and not rec_all:
            st.info("Index documents first to inspect and compare chunking statistics.")
        else:
            stats_list = [
                compute_chunking_stats(
                    fixed_all,
                    ChunkingStrategy.FIXED,
                    runtime_settings.fixed_chunk_size,
                    runtime_settings.fixed_chunk_overlap,
                ),
                compute_chunking_stats(
                    rec_all,
                    ChunkingStrategy.RECURSIVE,
                    runtime_settings.recursive_chunk_size,
                    runtime_settings.recursive_chunk_overlap,
                ),
            ]
            stats_df = pd.DataFrame([s.model_dump() for s in stats_list])
            st.dataframe(stats_df, use_container_width=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Sample Fixed-Size Chunks**")
                for chunk in fixed_all[:3]:
                    with st.expander(f"{chunk.chunk_id} ({len(chunk.text)} chars)"):
                        st.text(chunk.text)
            with col_b:
                st.markdown("**Sample Recursive Chunks**")
                for chunk in rec_all[:3]:
                    with st.expander(f"{chunk.chunk_id} ({len(chunk.text)} chars)"):
                        st.text(chunk.text)

    # --- Tab 4: Evaluation & Hallucination Analysis (FR9) ---
    with tab_eval:
        st.subheader("Evaluation Benchmark: Fixed vs. Recursive vs. Hybrid Search (FR9)")

        eval_upload = st.file_uploader(
            "Upload Validation Set JSON (or leave empty to use default sample)",
            type=["json"],
        )
        eval_k = st.number_input("Evaluation K", min_value=1, max_value=20, value=5)
        eval_with_llm = st.checkbox(
            "Use LLM for evaluation (requires a configured LLM)",
            value=False,
        )
        eval_version = st.radio(
            "Benchmark version",
            options=[
                "Per-query responses (new)",
                "Abstention only (legacy)",
            ],
            index=0,
            disabled=not eval_with_llm,
            help=(
                "New mode captures an answer for every query and exports a per-query "
                "responses CSV. Legacy mode keeps the previous behavior: the LLM is "
                "only consulted to check abstention on unanswerable queries."
            ),
        )
        capture_answers = eval_with_llm and eval_version.startswith("Per-query")

        if st.button("Run Evaluation Suite", type="primary"):
            try:
                if eval_upload is not None:
                    raw = json.loads(eval_upload.getvalue().decode("utf-8"))
                    queries = [ValidationQuery.model_validate(item) for item in raw]
                else:
                    queries = load_validation_set(runtime_settings.eval_file)

                qa_pipe = None
                if eval_with_llm:
                    llm = create_llm(runtime_settings)
                    qa_pipe = ResearchQAPipeline(
                        retriever=retriever,
                        llm=llm,
                        min_relevance_score=min_rel,
                    )

                with st.spinner("Running Fixed Chunking, Recursive Chunking, and Hybrid Search..."):
                    results = run_benchmark_suite(
                        retriever=retriever,
                        queries=queries,
                        k=int(eval_k),
                        min_relevance_score=min_rel,
                        qa_pipeline=qa_pipe,
                        capture_answers=capture_answers,
                    )
                    save_benchmark_report(results, runtime_settings.results_dir)
                    if capture_answers:
                        save_benchmark_responses(results, runtime_settings.results_dir)
                    st.session_state.eval_results = results
                    st.session_state.eval_capture_answers = capture_answers

            except Exception as exc:  # noqa: BLE001
                logger.exception("Evaluation failed.")
                st.error(f"Evaluation failed: {exc}")

        if "eval_results" in st.session_state:
            results = st.session_state.eval_results
            df = results_to_dataframe(results)
            st.dataframe(df, use_container_width=True)

            best_recall = max(r.mean_recall_at_k for r in results)
            if best_recall >= 0.80:
                st.success(
                    f"Target achieved: Best Recall@{results[0].k} = {best_recall:.2%} (>= 80%)."
                )
            else:
                st.warning(
                    f"Best Recall@{results[0].k} = {best_recall:.2%}. "
                    "Verify your validation_set.json filenames/pages match your ingested PDFs."
                )

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Experimental Results CSV",
                data=csv_bytes,
                file_name="experimental_results.csv",
                mime="text/csv",
            )

            if st.session_state.get("eval_capture_answers", False):
                responses_df = responses_to_dataframe(results)
                responses_bytes = responses_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Per-Query Responses CSV",
                    data=responses_bytes,
                    file_name="benchmark_responses.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
