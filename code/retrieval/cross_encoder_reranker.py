from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from langchain_core.documents import Document


@dataclass
class CrossEncoderConfig:
    model_name: str
    device: str
    batch_size: int


class CrossEncoderReranker:
    """Cross-encoder reranker with lazy loading and graceful fallback."""

    def __init__(self, cfg: CrossEncoderConfig):
        self.cfg = cfg
        self._model = None
        self._import_error: Optional[Exception] = None

    def _load_model(self) -> bool:
        if self._model is not None:
            return True
        if self._import_error is not None:
            return False

        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.cfg.model_name, device=self.cfg.device)
            return True
        except Exception as e:  # pragma: no cover
            self._import_error = e
            return False

    def rerank(self, query: str, docs: List[Document], top_k: int) -> Tuple[List[Document], bool]:
        if not docs:
            return [], True

        ok = self._load_model()
        if not ok:
            return docs[:top_k], False

        assert self._model is not None
        pairs = [(query, d.page_content) for d in docs]

        try:
            scores = self._model.predict(pairs, batch_size=self.cfg.batch_size)
        except Exception:
            return docs[:top_k], False

        scored = list(zip(scores, docs))
        scored.sort(key=lambda x: float(x[0]), reverse=True)
        return [d for _, d in scored[:top_k]], True
