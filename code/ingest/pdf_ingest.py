import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


RULE_PATTERN = re.compile(r"\bRule\s+(\d+[A-Za-z]?)\b", re.IGNORECASE)
DOT_LEADER_PATTERN = re.compile(r"\.{5,}")


@dataclass
class IngestResult:
    source: str
    file_md5: str
    page_count: int
    chunk_count: int


def file_md5(path: Path) -> str:
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def load_ingest_records() -> dict:
    if not config.INGEST_RECORD_FILE.exists():
        return {}
    with config.INGEST_RECORD_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_ingest_records(records: dict) -> None:
    with config.INGEST_RECORD_FILE.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def clean_text(text: str) -> str:
    text = re.sub(r"\r", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_rule_ids(text: str) -> List[str]:
    ids = sorted({m.group(1).upper() for m in RULE_PATTERN.finditer(text)})
    return ids


def is_index_like_chunk(text: str, rule_ids: List[str]) -> bool:
    """
    Filter obvious TOC/index-like chunks that often hurt retrieval quality.
    Keep this conservative to avoid dropping real rule content.
    """
    t = text.strip()
    if not t:
        return True

    upper = t.upper()
    leader_hits = len(DOT_LEADER_PATTERN.findall(t))

    # Common front-matter/TOC indicators
    toc_markers = [
        "CONTENTS",
        "INTRODUCTION",
        "LEGAL CITATIONS",
        "CONVERSION TABLE",
    ]
    marker_hits = sum(1 for m in toc_markers if m in upper)

    # Example: "RULE 5 .... 12 RULE 6 .... 14" style TOC line
    looks_like_rule_index = (
        leader_hits >= 2
        and len(rule_ids) >= 3
        and upper.count("RULE") >= 3
        and len(t) < 1200
    )

    # Generic index page pattern
    looks_like_front_toc = marker_hits >= 2 and leader_hits >= 1

    # Pure heading pages with no clear sentence structure
    very_short_heading_like = len(t) < 80 and marker_hits >= 1

    return looks_like_rule_index or looks_like_front_toc or very_short_heading_like


def to_documents(pdf_path: Path) -> List[Document]:
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    docs = []
    for d in pages:
        text = clean_text(d.page_content)
        if not text:
            continue
        page = int(d.metadata.get("page", 0)) + 1
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path.name,
                    "source_path": str(pdf_path),
                    "page": page,
                },
            )
        )
    return docs


def split_documents(docs: Iterable[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=config.SEPARATORS,
        length_function=len,
    )
    raw_chunks = splitter.split_documents(list(docs))

    chunks: List[Document] = []
    dropped = 0
    for chunk in raw_chunks:
        rule_ids = extract_rule_ids(chunk.page_content)
        if is_index_like_chunk(chunk.page_content, rule_ids):
            dropped += 1
            continue

        chunk.metadata["rule_ids"] = ",".join(rule_ids)
        chunk.metadata["has_rule_ref"] = bool(rule_ids)
        chunks.append(chunk)

    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = idx

    if dropped:
        print(f"[ingest] filtered index-like chunks: {dropped}")

    return chunks


def export_chunks_jsonl(chunks: Iterable[Document]) -> None:
    with config.CHUNK_EXPORT_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            payload = {
                "text": c.page_content,
                "metadata": c.metadata,
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def should_skip_ingest(pdf_path: Path) -> bool:
    records = load_ingest_records()
    current = file_md5(pdf_path)
    prev = records.get(str(pdf_path), {}).get("file_md5")
    return current == prev


def mark_ingested(result: IngestResult, pdf_path: Path) -> None:
    records = load_ingest_records()
    records[str(pdf_path)] = {
        "source": result.source,
        "file_md5": result.file_md5,
        "page_count": result.page_count,
        "chunk_count": result.chunk_count,
    }
    save_ingest_records(records)
