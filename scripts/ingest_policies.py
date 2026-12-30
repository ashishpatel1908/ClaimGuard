"""Index sample motor & health policy documents from data/policies/ into ChromaDB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings
from src.rag import PolicyRAG


def ingest_policies(
    policies_dir: Path | str | None = None,
    persist_dir: Path | str | None = None,
    embedding_provider: str | None = None,
    reset: bool = True,
) -> dict:
    """Ingest policy documents into ChromaDB and return indexing telemetry."""
    cfg = get_settings()
    rag = PolicyRAG(
        persist_dir=persist_dir or cfg.chroma_persist_dir,
        embedding_provider=embedding_provider,
        settings=cfg,
    )
    return rag.index_directory(policies_dir=policies_dir or cfg.policies_dir, reset=reset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ClaimGuard policy documents into ChromaDB.")
    parser.add_argument("--no-reset", action="store_true", help="Upsert without wiping existing collection.")
    parser.add_argument("--embedding-provider", default=None, help="Override embedding provider (local|gemini|openai|onnx).")
    args = parser.parse_args()
    summary = ingest_policies(
        embedding_provider=args.embedding_provider,
        reset=not args.no_reset,
    )
    print(f"ClaimGuard ChromaDB ingestion complete: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
