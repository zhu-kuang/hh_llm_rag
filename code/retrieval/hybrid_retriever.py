import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_core.documents import Document

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except ImportError:  # pragma: no cover
    BM25Okapi = None

import config
from retrieval.vector_store import VectorStoreService

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
RULE_PATTERN = re.compile(r"\bRule\s*(\d+[A-Za-z]?)\b", re.IGNORECASE)


class HybridRetriever:
    """Hybrid retriever: vector recall + BM25 recall + RRF fusion."""

    def __init__(
        self,
        vector_service: VectorStoreService,
        chunk_path: Path | None = None,
    ) -> None:
        self.vector_service = vector_service
        self.chunk_path = chunk_path or config.CHUNK_EXPORT_FILE

        self._bm25: BM25Okapi | None = None
        self._bm25_docs: List[Document] = []
        self._bm25_tokens: List[List[str]] = []

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [t.lower() for t in TOKEN_PATTERN.findall(text)]

    @staticmethod
    def _doc_key(doc: Document) -> str:
        chunk_id = doc.metadata.get("chunk_id")
        page = doc.metadata.get("page")
        src = doc.metadata.get("source")
        lead = doc.page_content[:80]
        return f"{src}|{page}|{chunk_id}|{lead}"

    def _load_bm25_docs(self) -> None:
        if not self.chunk_path.exists():
            self._bm25_docs = []
            self._bm25_tokens = []
            self._bm25 = None
            return

        docs: List[Document] = []
        with self.chunk_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                docs.append(
                    Document(
                        page_content=data.get("text", ""),
                        metadata=data.get("metadata", {}),
                    )
                )

        tokens = [self._tokenize(d.page_content) for d in docs]
        if not docs:
            self._bm25 = None
            self._bm25_docs = []
            self._bm25_tokens = []
            return

        self._bm25_docs = docs
        self._bm25_tokens = tokens
        if BM25Okapi is None:
            # 轻量回退：未安装 rank_bm25 时仍可运行（得分质量会较弱）
            self._bm25 = None
        else:
            self._bm25 = BM25Okapi(tokens)

    def _ensure_bm25(self) -> None:
        if self._bm25 is None:
            self._load_bm25_docs()

    def bm25_recall(self, query: str, top_k: int) -> List[Document]:
        self._ensure_bm25()
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        if self._bm25 is not None:
            scores = self._bm25.get_scores(q_tokens)
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
            return [self._bm25_docs[idx] for idx, _ in ranked]

        # 回退打分：按词重叠计数
        q_set = set(q_tokens)
        scored = []
        for idx, tokens in enumerate(self._bm25_tokens):
            overlap = len(q_set.intersection(tokens))
            scored.append((idx, overlap))
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]
        return [self._bm25_docs[idx] for idx, _ in ranked]

    def vector_recall(self, query: str, top_k: int) -> List[Document]:
        try:
            return self.vector_service.recall(query, top_k=top_k)
        except Exception:
            # 网络受限或 embedding 服务异常时，自动降级到 BM25-only
            return []

    @staticmethod
    def _extract_rule_hints(query: str) -> List[str]:
        return [m.group(1).upper() for m in RULE_PATTERN.finditer(query)]

    def _rule_hint_boost(self, query: str, docs: List[Document]) -> List[Document]:
        hints = self._extract_rule_hints(query)
        if not hints:
            return docs

        strong: List[Document] = []
        rest: List[Document] = []
        for d in docs:
            rule_ids = str(d.metadata.get("rule_ids", ""))
            if any(h in rule_ids for h in hints):
                strong.append(d)
            else:
                rest.append(d)
        return strong + rest

    def recall(
        self,
        query: str,
        vector_k: int = 10,
        bm25_k: int = 10,
        fusion_k: int = 20,
        rrf_k: int = 60,
        use_vector: bool = True,
        use_bm25: bool = True,
    ) -> List[Document]:
        # 原版仅向量召回保留如下，便于回退：
        # return self.vector_recall(query, top_k=vector_k)

        vector_docs = self.vector_recall(query, top_k=vector_k) if use_vector else []
        bm25_docs = self.bm25_recall(query, top_k=bm25_k) if use_bm25 else []

        fused: Dict[str, Tuple[float, Document]] = {}

        def add_ranked(docs: List[Document]) -> None:
            for rank, d in enumerate(docs, start=1):
                key = self._doc_key(d)
                score = 1.0 / (rrf_k + rank)
                if key in fused:
                    fused[key] = (fused[key][0] + score, fused[key][1])
                else:
                    fused[key] = (score, d)

        add_ranked(vector_docs)
        add_ranked(bm25_docs)

        merged = [v for _, v in sorted(fused.values(), key=lambda x: x[0], reverse=True)]
        merged = self._rule_hint_boost(query, merged)
        return merged[:fusion_k]
