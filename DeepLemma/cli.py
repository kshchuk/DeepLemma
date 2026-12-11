"""Command-line interface for DeepLemma Library."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from DeepLemma.config import Settings, configure_logging
from DeepLemma.index import build_indexes
from DeepLemma.query_engine import DeepLemmaQueryEngine

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-lemma", description="DeepLemma Library CLI"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG) logging for progress details.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest and index a folder of books"
    )
    ingest_parser.add_argument("books_dir", type=str, help="Path to directory of books")
    ingest_parser.add_argument("--no-kg", action="store_true", help="Skip knowledge graph build")
    ingest_parser.add_argument("--local-llm-endpoint", type=str, help="Local LLM chat endpoint (e.g., http://localhost:11434/api/chat)")
    ingest_parser.add_argument("--local-llm-model", type=str, help="Local LLM model name")
    ingest_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG) logging for progress details.",
    )

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the library")
    ask_parser.add_argument("question", type=str, help="Natural language question")
    ask_parser.add_argument(
        "--top-k", type=int, default=5, help="Number of similar chunks to retrieve"
    )
    ask_parser.add_argument("--local-llm-endpoint", type=str, help="Local LLM chat endpoint (e.g., http://localhost:11434/api/chat)")
    ask_parser.add_argument("--local-llm-model", type=str, help="Local LLM model name")
    ask_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG) logging for progress details.",
    )

    inspect_parser = subparsers.add_parser(
        "inspect-graph", help="Inspect knowledge graph neighbors for a concept"
    )
    inspect_parser.add_argument("concept", type=str, help="Concept name to inspect")
    inspect_parser.add_argument(
        "--depth", type=int, default=2, help="Traversal depth for inspection"
    )

    return parser


def _handle_ingest(args: argparse.Namespace) -> None:
    settings = Settings.from_env(
        books_dir=Path(args.books_dir),
        disable_kg=args.no_kg,
        local_llm_endpoint=args.local_llm_endpoint,
        local_llm_model=args.local_llm_model,
    )
    build_indexes(settings.books_dir, settings)


def _handle_ask(args: argparse.Namespace) -> None:
    settings = Settings.from_env(
        local_llm_endpoint=args.local_llm_endpoint,
        local_llm_model=args.local_llm_model,
    )
    engine = DeepLemmaQueryEngine(settings)
    result = engine.answer_question(args.question, top_k=args.top_k)
    logger.info("Answer:\n%s", result.answer_text)
    logger.info("Cited pages:")
    for citation in result.citations:
        logger.info(
            "- %s | page %s | %s",
            citation.book_title,
            citation.page_number,
            citation.snippet.replace("\n", " ")[:240],
        )
    logger.info("Prerequisite concepts:")
    for concept in result.prerequisites:
        logger.info("- %s: %s", concept.name, concept.description)


def _handle_inspect(args: argparse.Namespace) -> None:
    settings = Settings.from_env(
        local_llm_endpoint=args.local_llm_endpoint,
        local_llm_model=args.local_llm_model,
    )
    engine = DeepLemmaQueryEngine(settings)
    nodes = engine.get_prerequisites(args.concept, max_depth=args.depth)
    logger.info("Concept neighbors for %s:", args.concept)
    for node in nodes:
        logger.info("- %s | relations: %s", node.name, ", ".join(node.relations))


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    configure_logging(level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO)
    if args.command == "ingest":
        _handle_ingest(args)
    elif args.command == "ask":
        _handle_ask(args)
    elif args.command == "inspect-graph":
        _handle_inspect(args)
    else:
        logger.info(parser.format_help())


if __name__ == "__main__":
    main()
