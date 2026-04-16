import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import config
from rag_service import NavRAGService
from evaluation.ragas_eval import build_reference, run_ragas


def load_dataset(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_question_by_id(dataset_path: Path, sample_id: str) -> str:
    rows = load_dataset(dataset_path)
    for r in rows:
        if r.get("id") == sample_id:
            return str(r.get("question", "")).strip()
    raise ValueError(f"sample_id not found in dataset: {sample_id}")


def _sample_map(rows: List[dict]) -> dict:
    m = {}
    for r in rows:
        sid = str(r.get("id", "")).strip()
        if sid:
            m[sid] = r
    return m


def _resolve_cases(
    question: str,
    sample_id: str,
    sample_ids: str,
    random_n: int,
    seed: int,
    dataset_path: Path,
) -> List[dict]:
    q = str(question or "").strip()
    sid = str(sample_id or "").strip()
    sids_csv = str(sample_ids or "").strip()

    rows = load_dataset(dataset_path)
    smap = _sample_map(rows)

    cases: List[dict] = []
    if q:
        cases.append({"sample_id": "", "question": q})

    if sid:
        if sid not in smap:
            raise ValueError(f"sample_id not found in dataset: {sid}")
        sample = smap[sid]
        cases.append(
            {
                "sample_id": sid,
                "question": str(sample.get("question", "")).strip(),
                "sample": sample,
            }
        )

    if sids_csv:
        for x in [p.strip() for p in sids_csv.split(",") if p.strip()]:
            if x not in smap:
                raise ValueError(f"sample_id not found in dataset: {x}")
            sample = smap[x]
            cases.append(
                {
                    "sample_id": x,
                    "question": str(sample.get("question", "")).strip(),
                    "sample": sample,
                }
            )

    if random_n > 0:
        ids = list(smap.keys())
        if not ids:
            raise ValueError("dataset is empty, cannot sample random questions.")
        rnd = random.Random(seed)
        k = min(random_n, len(ids))
        picked = rnd.sample(ids, k)
        for x in picked:
            sample = smap[x]
            cases.append(
                {
                    "sample_id": x,
                    "question": str(sample.get("question", "")).strip(),
                    "sample": sample,
                }
            )

    # 去重：按 (sample_id, question) 去重，保留顺序
    seen = set()
    dedup: List[dict] = []
    for c in cases:
        key = (c.get("sample_id", ""), c.get("question", ""))
        if key in seen:
            continue
        seen.add(key)
        dedup.append(c)
    return dedup


def _normalize(text: str) -> str:
    return (text or "").lower().replace(" ", "")


def _rule_to_variants(rule: str) -> List[str]:
    n = "".join(ch for ch in rule if ch.isdigit() or ch.isalpha())
    digits = "".join(ch for ch in n if ch.isdigit())
    variants = [rule.lower().replace(" ", "")]
    if digits:
        variants.extend([f"rule{digits}", f"规则第{digits}条", f"第{digits}条", f"规则{digits}"])
    return variants


def score_answer(answer: str, sample: dict) -> Dict[str, float]:
    ans = _normalize(answer)
    expected_facts = sample.get("expected_facts", [])
    expected_keywords = sample.get("expected_keywords", [])

    fact_hits = 0
    for fact in expected_facts:
        variants = _rule_to_variants(fact)
        if any(v in ans for v in variants):
            fact_hits += 1

    keyword_hits = 0
    for kw in expected_keywords:
        if _normalize(kw) in ans:
            keyword_hits += 1

    must_cite = bool(sample.get("must_cite_rule", False))
    conclusion_correct = 1.0 if keyword_hits > 0 else 0.0
    rule_citation_correct = 1.0 if (not must_cite or fact_hits > 0) else 0.0
    evidence_grounded = 1.0 if ("规则" in answer or "Rule" in answer or "rule" in answer) else 0.0
    actionability = 1.0 if any(k in answer for k in ("建议", "应", "应该", "避免", "保持", "减速", "转向")) else 0.0

    risky = any(k in sample.get("question", "") for k in ("碰撞", "雾", "风险", "会遇", "避让"))
    safety = 1.0 if (not risky or any(k in answer for k in ("谨慎", "保持", "减速", "避让", "安全", "瞭望"))) else 0.0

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


def _format_metrics(metrics: dict | None) -> List[str]:
    if not metrics:
        return ["- N/A (no dataset annotation for this question)"]
    keys = [
        "conclusion_correct",
        "rule_citation_correct",
        "evidence_grounded",
        "actionability",
        "safety",
        "fact_hit_ratio",
        "total_score",
    ]
    lines = []
    for k in keys:
        v = metrics.get(k)
        lines.append(f"- {k}: {float(v):.4f}")
    return lines


def _format_ragas_metrics(metrics: dict | None, err: str = "") -> List[str]:
    if err:
        return [f"- N/A ({err})"]
    if not metrics:
        return ["- N/A"]
    lines = []
    for k, v in metrics.items():
        try:
            lines.append(f"- {k}: {float(v):.4f}")
        except Exception:
            lines.append(f"- {k}: {v}")
    return lines


def _run_ragas_one(
    question: str,
    answer: str,
    contexts: List[str],
    sample: dict | None,
    metric_names: List[str],
    answer_rel_strictness: int,
    max_workers: int,
    timeout_s: int,
    max_retries: int,
) -> tuple[dict | None, str]:
    reference = build_reference(sample or {})
    records = [
        {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "reference": reference,
        }
    ]
    try:
        metrics = run_ragas(
            records,
            metric_names=metric_names,
            answer_rel_strictness=answer_rel_strictness,
            max_workers=max_workers,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
        return metrics, ""
    except Exception as e:
        return None, str(e)


def write_markdown(path: Path, payload: dict) -> None:
    lines = [
        "# QA Compare",
        "",
        f"- Time: `{payload['time']}`",
        f"- Rerank mode: `{payload['rerank_mode']}`",
        f"- Chat model: `{payload['chat_model']}`",
        f"- Cases: `{len(payload['items'])}`",
        "",
    ]
    for i, item in enumerate(payload["items"], start=1):
        sid = item.get("sample_id", "")
        header = f"## Case {i}"
        if sid:
            header += f" (`{sid}`)"
        lines.extend(
            [
                header,
                "",
                "### Question",
                "",
                item["question"],
                "",
                "### Base Answer",
                "",
                item["base_answer"],
                "",
                "### Base Metrics",
                "",
                *_format_metrics(item.get("base_metrics")),
                "",
                "### Base Ragas Metrics",
                "",
                *_format_ragas_metrics(item.get("base_ragas_metrics"), item.get("base_ragas_error", "")),
                "",
                "### RAG Answer",
                "",
                item["rag_answer"],
                "",
                "### RAG Metrics",
                "",
                *_format_metrics(item.get("rag_metrics")),
                "",
                "### RAG Ragas Metrics",
                "",
                *_format_ragas_metrics(item.get("rag_ragas_metrics"), item.get("rag_ragas_error", "")),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default="", help="single question to compare")
    parser.add_argument("--sample-id", default="", help="sample id from dataset, e.g. nav_eval_001")
    parser.add_argument(
        "--sample-ids",
        default="",
        help="comma-separated sample ids, e.g. nav_eval_001,nav_eval_023",
    )
    parser.add_argument("--random-n", type=int, default=0, help="randomly sample N questions from dataset")
    parser.add_argument("--seed", type=int, default=42, help="random seed for --random-n")
    parser.add_argument("--dataset", default=str(CODE_ROOT / "evaluation" / "dataset" / "nav_eval_v1.jsonl"))
    parser.add_argument("--outdir", default=str(CODE_ROOT / "evaluation" / "results"))
    parser.add_argument("--with-ragas", action="store_true", help="also compute ragas metrics per answer")
    parser.add_argument("--ragas-metrics", default="faithfulness,context_recall", help="comma separated ragas metrics")
    parser.add_argument("--answer-rel-strictness", type=int, default=1)
    parser.add_argument("--ragas-max-workers", type=int, default=1)
    parser.add_argument("--ragas-timeout", type=int, default=180)
    parser.add_argument("--ragas-max-retries", type=int, default=3)
    parser.add_argument(
        "--rerank-mode",
        default=config.RERANK_MODE,
        choices=["keyword", "cross_encoder", "hybrid"],
        help="override rerank mode for this run only",
    )
    args = parser.parse_args()

    cases = _resolve_cases(
        question=args.question,
        sample_id=args.sample_id,
        sample_ids=args.sample_ids,
        random_n=args.random_n,
        seed=args.seed,
        dataset_path=Path(args.dataset),
    )
    if not cases:
        raise ValueError("Please provide at least one input via --question / --sample-id / --sample-ids / --random-n.")
    ragas_metric_names = [m.strip() for m in args.ragas_metrics.split(",") if m.strip()]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    old_rerank_mode = config.RERANK_MODE
    config.RERANK_MODE = args.rerank_mode
    try:
        service = NavRAGService()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_key = f"compare_batch_{ts}_{int(time.time())}"
        items = []
        for idx, c in enumerate(cases, start=1):
            q = str(c.get("question", "")).strip()
            sid = str(c.get("sample_id", "")).strip()
            sample = c.get("sample")
            base_cfg = {"configurable": {"session_id": f"{run_key}_{idx}_base"}}
            rag_cfg = {"configurable": {"session_id": f"{run_key}_{idx}_rag"}}
            result = service.compare_answers(q, base_cfg=base_cfg, rag_cfg=rag_cfg)
            base_answer = str(result.get("base_answer", ""))
            rag_answer = str(result.get("rag_answer", ""))
            base_metrics = score_answer(base_answer, sample) if isinstance(sample, dict) else None
            rag_metrics = score_answer(rag_answer, sample) if isinstance(sample, dict) else None

            base_ragas_metrics = rag_ragas_metrics = None
            base_ragas_error = rag_ragas_error = ""
            if args.with_ragas:
                docs = service.retrieve_context_docs(q)
                contexts = [str(d.page_content or "") for d in docs]
                base_ragas_metrics, base_ragas_error = _run_ragas_one(
                    question=q,
                    answer=base_answer,
                    contexts=contexts,
                    sample=sample if isinstance(sample, dict) else None,
                    metric_names=ragas_metric_names,
                    answer_rel_strictness=args.answer_rel_strictness,
                    max_workers=args.ragas_max_workers,
                    timeout_s=args.ragas_timeout,
                    max_retries=args.ragas_max_retries,
                )
                rag_ragas_metrics, rag_ragas_error = _run_ragas_one(
                    question=q,
                    answer=rag_answer,
                    contexts=contexts,
                    sample=sample if isinstance(sample, dict) else None,
                    metric_names=ragas_metric_names,
                    answer_rel_strictness=args.answer_rel_strictness,
                    max_workers=args.ragas_max_workers,
                    timeout_s=args.ragas_timeout,
                    max_retries=args.ragas_max_retries,
                )
            items.append(
                {
                    "sample_id": sid,
                    "question": q,
                    "base_answer": base_answer,
                    "rag_answer": rag_answer,
                    "base_metrics": base_metrics,
                    "rag_metrics": rag_metrics,
                    "base_ragas_metrics": base_ragas_metrics,
                    "rag_ragas_metrics": rag_ragas_metrics,
                    "base_ragas_error": base_ragas_error,
                    "rag_ragas_error": rag_ragas_error,
                }
            )

        payload: dict = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "rerank_mode": args.rerank_mode,
            "chat_model": config.CHAT_MODEL_NAME,
            "items": items,
        }

        json_path = outdir / f"qa_compare_bundle_{ts}.json"
        md_path = outdir / f"qa_compare_bundle_{ts}.md"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        write_markdown(md_path, payload)

        print(f"[ok] cases={len(items)}")
        print(f"[ok] json={json_path}")
        print(f"[ok] md={md_path}")
    finally:
        config.RERANK_MODE = old_rerank_mode


if __name__ == "__main__":
    main()
