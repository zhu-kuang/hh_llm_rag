from pathlib import Path

import config
from ingest.pdf_ingest import (
    IngestResult,
    export_chunks_jsonl,
    file_md5,
    mark_ingested,
    should_skip_ingest,
    split_documents,
    to_documents,
)
from retrieval.vector_store import VectorStoreService


def build_index(pdf_path: Path, force: bool = False) -> None:
    config.ensure_dirs()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not force and should_skip_ingest(pdf_path):
        print(f"[skip] source not changed: {pdf_path}")
        return

    page_docs = to_documents(pdf_path)
    chunks = split_documents(page_docs)

    vs = VectorStoreService()
    vs.reset_and_add(chunks)
    export_chunks_jsonl(chunks)

    result = IngestResult(
        source=pdf_path.name,
        file_md5=file_md5(pdf_path),
        page_count=len(page_docs),
        chunk_count=len(chunks),
    )
    mark_ingested(result, pdf_path)

    print(f"[ok] source={result.source}")
    print(f"[ok] pages={result.page_count}, chunks={result.chunk_count}")
    print(f"[ok] chunk dump: {config.CHUNK_EXPORT_FILE}")
    print(f"[ok] vector index: {config.INDEX_DIR}")


if __name__ == "__main__":
    build_index(config.NAV_RULES_PDF, force=False)
