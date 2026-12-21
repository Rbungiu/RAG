"""Standalone script to download scientific papers from arXiv by topic."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rag_assistant.arxiv_downloader import (
    TOPIC_QUERY_MAP,
    download_arxiv_papers,
)
from rag_assistant.utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the arXiv downloader CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Download scientific papers from arXiv by domain/topic "
            "(e.g., 'Machine Learning', 'Differential Geometry', 'Biological Chemistry')."
        )
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Scientific topic or arXiv category (e.g., 'Machine Learning', 'math.DG').",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of papers to download (recommended: 20 to 50 in steps of 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/papers",
        help="Target directory where downloaded PDFs are saved.",
    )
    parser.add_argument(
        "--sort-by",
        choices=["relevance", "submittedDate", "lastUpdatedDate"],
        default="relevance",
        help="arXiv API sort order.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to wait between PDF downloads (default: 1.0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if they already exist in output-dir.",
    )
    parser.add_argument(
        "--list-topics",
        action="store_true",
        help="List built-in topic aliases and exit.",
    )
    return parser


def main() -> int:
    """Run the arXiv paper downloader script."""
    configure_logging()
    parser = build_parser()
    args = parser.parse_args()

    if args.list_topics:
        print("Built-in scientific topic aliases (any custom topic string also works):")
        for alias, query in sorted(TOPIC_QUERY_MAP.items()):
            print(f"  - {alias:28s} -> {query}")
        return 0

    if not args.topic:
        parser.error("--topic is required unless --list-topics is specified.")

    report = download_arxiv_papers(
        topic=args.topic,
        count=args.count,
        output_dir=Path(args.output_dir),
        sort_by=args.sort_by,
        delay_seconds=args.delay,
        overwrite=args.overwrite,
    )

    print(f"\nTopic:            {report.topic}")
    print(f"arXiv Query:      {report.resolved_query}")
    print(f"Requested Count:  {report.requested_count}")
    print(f"Downloaded:       {len(report.downloaded_paths)}")
    print(f"Skipped Existing: {len(report.skipped_existing)}")
    print(f"Failed:           {len(report.failed_items)}")
    print(f"Saved to:         {Path(args.output_dir).resolve()}")

    if report.failed_items:
        print("\nFailed downloads:")
        for arxiv_id, err in report.failed_items:
            print(f"  - {arxiv_id}: {err}")

    total_ready = len(report.downloaded_paths) + len(report.skipped_existing)
    if total_ready == 0:
        print("\nNo papers were downloaded. Try broadening your topic or checking network access.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
