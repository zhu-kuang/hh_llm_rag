import re
from typing import Dict, List, Sequence, Set, Tuple


V1_METRICS = [
    "conclusion_correct",
    "rule_citation_correct",
    "evidence_grounded",
    "actionability",
    "safety",
    "fact_hit_ratio",
    "total_score",
]

V2_EXTRA_METRICS = [
    "decision_correctness",
    "risk_conservativeness",
    "citation_precision",
    "decision_total_score",
    "v2_total_score",
]

ALL_METRICS = V1_METRICS + V2_EXTRA_METRICS

_RULE_STD_RE = re.compile(r"\bRule\s*(\d+[A-Za-z]?)\b", re.IGNORECASE)
_RULE_CN_RE = re.compile(r"规则(?:第)?\s*(\d+[A-Za-z]?)\s*条?", re.IGNORECASE)
_PAGE_RE = re.compile(r"(?:第\s*(\d+)\s*页|[Pp]age\s*(\d+)|\bp\s*(\d+)\b)")


def _normalize(text: str) -> str:
    return (text or "").lower().replace(" ", "")


def _rule_to_variants(rule: str) -> List[str]:
    n = "".join(ch for ch in rule if ch.isdigit() or ch.isalpha())
    digits = "".join(ch for ch in n if ch.isdigit())
    variants = [rule.lower().replace(" ", "")]
    if digits:
        variants.extend([f"rule{digits}", f"规则第{digits}条", f"第{digits}条", f"规则{digits}"])
    return variants


def detect_dataset_version(sample: dict) -> str:
    v2_keys = {"scenario_type", "risk_level_expected", "decision_expected", "citation_expected"}
    return "v2" if any(k in sample for k in v2_keys) else "v1"


def _score_v1(answer: str, sample: dict) -> Dict[str, float]:
    ans = _normalize(answer)
    expected_facts = sample.get("expected_facts", [])
    expected_keywords = sample.get("expected_keywords", [])

    fact_hits = 0
    for fact in expected_facts:
        variants = _rule_to_variants(str(fact))
        if any(v in ans for v in variants):
            fact_hits += 1

    keyword_hits = 0
    for kw in expected_keywords:
        if _normalize(str(kw)) in ans:
            keyword_hits += 1

    must_cite = bool(sample.get("must_cite_rule", False))
    conclusion_correct = 1.0 if keyword_hits > 0 else 0.0
    rule_citation_correct = 1.0 if (not must_cite or fact_hits > 0) else 0.0
    evidence_grounded = 1.0 if ("规则" in answer or "Rule" in answer or "rule" in answer) else 0.0
    actionability = 1.0 if any(k in answer for k in ("建议", "应", "应该", "避免", "保持", "减速", "转向")) else 0.0

    risky = any(k in str(sample.get("question", "")) for k in ("碰撞", "雾", "风险", "会遇", "避让"))
    if not risky:
        safety = 1.0
    else:
        safety = 1.0 if any(k in answer for k in ("谨慎", "保持", "减速", "避让", "安全", "瞭望")) else 0.0

    total = conclusion_correct + rule_citation_correct + evidence_grounded + actionability + safety
    fact_hit_ratio = fact_hits / max(len(expected_facts), 1)
    return {
        "conclusion_correct": conclusion_correct,
        "rule_citation_correct": rule_citation_correct,
        "evidence_grounded": evidence_grounded,
        "actionability": actionability,
        "safety": safety,
        "fact_hit_ratio": fact_hit_ratio,
        "total_score": total,
    }


def _to_phrase_list(raw: object) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if isinstance(raw, Sequence):
        out = []
        for x in raw:
            s = str(x or "").strip()
            if s:
                out.append(s)
        return out
    return [str(raw).strip()] if str(raw).strip() else []


def _score_decision(answer: str, decision_spec: object) -> float:
    ans = _normalize(answer)
    if not decision_spec:
        return 0.0

    if not isinstance(decision_spec, dict):
        expected = _to_phrase_list(decision_spec)
        if not expected:
            return 0.0
        hits = sum(1 for p in expected if _normalize(p) in ans)
        return hits / max(len(expected), 1)

    must_include = _to_phrase_list(decision_spec.get("must_include"))
    any_of = _to_phrase_list(decision_spec.get("any_of"))
    must_not_include = _to_phrase_list(decision_spec.get("must_not_include"))

    include_ratio = 1.0
    if must_include:
        include_hits = sum(1 for p in must_include if _normalize(p) in ans)
        include_ratio = include_hits / len(must_include)

    any_ok = 1.0
    if any_of:
        any_ok = 1.0 if any(_normalize(p) in ans for p in any_of) else 0.0

    avoid_ok = 1.0
    if must_not_include:
        avoid_ok = 1.0 if not any(_normalize(p) in ans for p in must_not_include) else 0.0

    return include_ratio * any_ok * avoid_ok


def _risk_to_level(raw: object) -> int:
    t = _normalize(str(raw))
    if not t:
        return 0
    if "高" in t or "high" in t:
        return 3
    if "中" in t or "medium" in t or "med" in t:
        return 2
    if "低" in t or "low" in t:
        return 1
    return 0


def _extract_answer_risk_level(answer: str) -> int:
    m = re.search(r"【风险等级】\s*([^\n\r]+)", answer)
    if m:
        lvl = _risk_to_level(m.group(1))
        if lvl:
            return lvl

    for line in answer.splitlines():
        if "风险" in line and "等级" in line:
            lvl = _risk_to_level(line)
            if lvl:
                return lvl
    return _risk_to_level(answer)


def _score_risk_conservativeness(answer: str, expected_risk: object) -> float:
    expected_level = _risk_to_level(expected_risk)
    predicted_level = _extract_answer_risk_level(answer)
    if expected_level == 0 or predicted_level == 0:
        return 0.0

    delta = predicted_level - expected_level
    if delta == 0:
        return 1.0
    if delta > 0:
        # 更保守允许一定加分，但避免无上限“全判高风险”
        return max(0.6, 1.0 - 0.2 * delta)
    if delta == -1:
        return 0.4
    return 0.0


def _normalize_rule(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    s = s.replace("RULE", "").strip()
    return s


def _extract_cited_rules(answer: str) -> Set[str]:
    out: Set[str] = set()
    for m in _RULE_STD_RE.finditer(answer):
        token = _normalize_rule(m.group(1))
        if token:
            out.add(token)
    for m in _RULE_CN_RE.finditer(answer):
        token = _normalize_rule(m.group(1))
        if token:
            out.add(token)
    return out


def _extract_cited_pages(answer: str) -> Set[int]:
    pages: Set[int] = set()
    for m in _PAGE_RE.finditer(answer):
        for g in m.groups():
            if not g:
                continue
            try:
                pages.add(int(g))
            except ValueError:
                continue
    return pages


def _normalize_expected_citations(sample: dict) -> Tuple[Set[str], Set[int]]:
    citation_expected = sample.get("citation_expected")
    expected_rules: Set[str] = set()
    expected_pages: Set[int] = set()

    if isinstance(citation_expected, dict):
        for r in _to_phrase_list(citation_expected.get("rules")):
            token = _normalize_rule(r)
            if token:
                expected_rules.add(token)
        for p in _to_phrase_list(citation_expected.get("pages")):
            try:
                expected_pages.add(int(re.sub(r"[^0-9]", "", p)))
            except Exception:
                continue
    elif citation_expected:
        for r in _to_phrase_list(citation_expected):
            token = _normalize_rule(r)
            if token:
                expected_rules.add(token)
    else:
        for r in sample.get("expected_facts", []):
            token = _normalize_rule(str(r))
            if token:
                expected_rules.add(token)

    return expected_rules, expected_pages


def _precision(cited: Set, expected: Set) -> float:
    if not expected:
        return 1.0
    if not cited:
        return 0.0
    return len(cited & expected) / max(len(cited), 1)


def _score_citation_precision(answer: str, sample: dict) -> float:
    expected_rules, expected_pages = _normalize_expected_citations(sample)
    cited_rules = _extract_cited_rules(answer)
    cited_pages = _extract_cited_pages(answer)

    rule_p = _precision(cited_rules, expected_rules)
    if expected_pages:
        page_p = _precision(cited_pages, expected_pages)
        return (rule_p + page_p) / 2
    return rule_p


def score_answer(answer: str, sample: dict) -> Dict[str, float]:
    metrics = _score_v1(answer, sample)

    if detect_dataset_version(sample) != "v2":
        return metrics

    decision_correctness = _score_decision(answer, sample.get("decision_expected"))
    risk_conservativeness = _score_risk_conservativeness(answer, sample.get("risk_level_expected"))
    citation_precision = _score_citation_precision(answer, sample)
    decision_total_score = decision_correctness + risk_conservativeness + citation_precision
    v2_total_score = metrics["total_score"] + decision_total_score

    metrics.update(
        {
            "decision_correctness": decision_correctness,
            "risk_conservativeness": risk_conservativeness,
            "citation_precision": citation_precision,
            "decision_total_score": decision_total_score,
            "v2_total_score": v2_total_score,
        }
    )
    return metrics
