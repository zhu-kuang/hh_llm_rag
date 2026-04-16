import re
from typing import Dict, List, Set, Tuple

from langchain_core.documents import Document

import config
from retrieval.cross_encoder_reranker import CrossEncoderConfig, CrossEncoderReranker


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
RULE_PATTERN = re.compile(r"\bRule\s*(\d+[A-Za-z]?)\b", re.IGNORECASE)
_CE_RERANKER: CrossEncoderReranker | None = None
_INDEX_MARKERS = ("contents", "conversion table", "legal citations", "introduction")
_SCENARIO_PRIORS: Dict[str, Set[str]] = {
    "交叉": {"15", "16", "17"},
    "crossing": {"15", "16", "17"},
    "对遇": {"14"},
    "迎头": {"14"},
    "相向": {"14"},
    "head-on": {"14"},
    "追越": {"13"},
    "overtaking": {"13"},
    "让路": {"16"},
    "直航": {"17"},
    "能见度": {"19", "6", "7", "8"},
    "雾": {"19", "6", "7", "8"},
    "restricted visibility": {"19", "6", "7", "8"},
}


def tokenize(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_PATTERN.findall(text)}


def _normalize_rule_id(raw: str) -> str:
    return raw.strip().upper().replace("RULE", "").strip()


def _doc_rule_set(doc: Document) -> Set[str]:
    raw = str(doc.metadata.get("rule_ids", "")).strip()
    if not raw:
        return set()
    out: Set[str] = set()
    for item in raw.split(","):
        rid = _normalize_rule_id(item)
        if rid:
            out.add(rid)
    return out


def _scenario_prior_rules(query: str) -> Set[str]:
    q = query.lower()
    priors: Set[str] = set()
    for keyword, rules in _SCENARIO_PRIORS.items():
        if keyword in q:
            priors.update(rules)
    return priors


def _is_index_like_text(text: str) -> bool:
    low = text.lower()
    marker_hits = sum(1 for m in _INDEX_MARKERS if m in low)
    dot_leader_hits = len(re.findall(r"\.{5,}", text))
    return marker_hits >= 1 and (dot_leader_hits >= 1 or len(text) < 220)


def score_doc(query: str, doc: Document) -> float:
    q_tokens = tokenize(query)
    d_tokens = tokenize(doc.page_content)
    if not q_tokens or not d_tokens:
        return 0.0

    overlap = len(q_tokens & d_tokens) / len(q_tokens)

    bonus = 0.0
    if doc.metadata.get("has_rule_ref"):
        bonus += 0.05
    if "rule" in q_tokens and doc.metadata.get("rule_ids"):
        bonus += 0.1
    if any(k in query for k in ("让路", "直航", "避让")) and doc.metadata.get("has_rule_ref"):
        bonus += 0.05

    rule_ids = str(doc.metadata.get("rule_ids", ""))
    rule_set = _doc_rule_set(doc)
    q_hints = [m.group(1).upper() for m in RULE_PATTERN.finditer(query)]
    if q_hints and any(h in rule_ids for h in q_hints):
        bonus += 0.2

    # Scenario prior boost: crossing/head-on/overtaking/etc.
    prior_rules = _scenario_prior_rules(query)
    if prior_rules and (rule_set & prior_rules):
        bonus += 0.25

    # Penalize obvious TOC/index chunks that can pollute top results
    penalty = 0.0
    if _is_index_like_text(doc.page_content):
        penalty += 0.35

    return overlap + bonus - penalty


def _keyword_rerank(query: str, docs: List[Document], top_k: int) -> List[Document]:
    scored: List[Tuple[float, Document]] = [(score_doc(query, d), d) for d in docs]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:top_k]]


def _get_ce_reranker() -> CrossEncoderReranker:
    global _CE_RERANKER
    if _CE_RERANKER is None:
        _CE_RERANKER = CrossEncoderReranker(
            CrossEncoderConfig(
                model_name=config.RERANK_CE_MODEL_NAME,
                device=config.RERANK_CE_DEVICE,
                batch_size=config.RERANK_CE_BATCH_SIZE,
            )
        )
    return _CE_RERANKER


def rerank_docs(
    query: str,
    docs: List[Document],
    top_k: int | None = None,
    mode: str | None = None,
) -> List[Document]:
    k = top_k or config.RERANK_TOP_K
    rerank_mode = (mode or config.RERANK_MODE).lower()

    # 原版关键词重排逻辑保留：_keyword_rerank(...)
    if rerank_mode == "keyword":
        return _keyword_rerank(query, docs, k)

    if rerank_mode == "cross_encoder":
        ranked, ok = _get_ce_reranker().rerank(query, docs, k)
        if ok:
            return ranked
        return _keyword_rerank(query, docs, k)

    # hybrid: CE 优先，失败自动回落 keyword
    if rerank_mode == "hybrid":
        ranked, ok = _get_ce_reranker().rerank(query, docs, k)
        if ok:
            return ranked
        return _keyword_rerank(query, docs, k)

    return _keyword_rerank(query, docs, k)
