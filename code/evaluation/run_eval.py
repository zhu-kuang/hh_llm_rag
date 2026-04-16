import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import config
from rag_service import NavRAGService


def load_dataset(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _normalize(text: str) -> str:
    return (text or "").lower().replace(" ", "")


def _rule_to_variants(rule: str) -> List[str]:
    # e.g. Rule 14 -> ["rule14", "规则第14条", "14条"]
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


def summarize(rows: List[dict]) -> Dict[str, dict]:
    agg: Dict[str, dict] = {}
    for model_name in ("base", "rag"):
        subset = [r for r in rows if r["model"] == model_name]
        if not subset:
            continue

        sums = defaultdict(float)
        for r in subset:
            for k in (
                "conclusion_correct",
                "rule_citation_correct",
                "evidence_grounded",
                "actionability",
                "safety",
                "fact_hit_ratio",
                "total_score",
            ):
                sums[k] += r[k]

        agg[model_name] = {
            "count": len(subset),
            **{f"avg_{k}": round(v / len(subset), 4) for k, v in sums.items()},
        }
    return agg


def write_csv(path: Path, rows: List[dict]) -> None:
    fields = [
        "id",
        "category",
        "difficulty",
        "model",
        "question",
        "answer",
        "conclusion_correct",
        "rule_citation_correct",
        "evidence_grounded",
        "actionability",
        "safety",
        "fact_hit_ratio",
        "total_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_markdown(
    path: Path,
    summary: Dict[str, dict],
    rows: List[dict],
    dataset_path: Path,
    rerank_mode: str,
) -> None:
    lines = []
    lines.append("# Eval Report (nav_eval_v1)")
    lines.append("")
    lines.append(f"- Dataset: `{dataset_path}`")
    lines.append(f"- Time: `{datetime.now().isoformat(timespec='seconds')}`")
    lines.append(f"- Rerank mode: `{rerank_mode}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| model | count | avg_total | avg_fact_hit | avg_citation | avg_actionability |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for model in ("base", "rag"):
        if model not in summary:
            continue
        s = summary[model]
        lines.append(
            "| {model} | {count} | {avg_total:.3f} | {avg_fact_hit:.3f} | {avg_citation:.3f} | {avg_actionability:.3f} |".format(
                model=model,
                count=s["count"],
                avg_total=s["avg_total_score"],
                avg_fact_hit=s["avg_fact_hit_ratio"],
                avg_citation=s["avg_rule_citation_correct"],
                avg_actionability=s["avg_actionability"],
            )
        )

    lines.append("")
    lines.append("## Sample Low-Score Cases (RAG)")
    lines.append("")

    rag_rows = sorted([r for r in rows if r["model"] == "rag"], key=lambda x: x["total_score"])[:8]
    for r in rag_rows:
        lines.append(f"- `{r['id']}` score={r['total_score']:.2f} q={r['question']}")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(CODE_ROOT / "evaluation" / "dataset" / "nav_eval_v1.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--outdir", default=str(CODE_ROOT / "evaluation" / "results"))
    parser.add_argument("--progress-every", type=int, default=1, help="print progress every N samples")
    parser.add_argument(
        "--rerank-mode",
        default=config.RERANK_MODE,
        choices=["keyword", "cross_encoder", "hybrid"],
        help="override rerank mode for this eval run only",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    samples = load_dataset(dataset_path)
    if args.limit > 0:
        samples = samples[: args.limit]

    total_samples = len(samples)
    total_calls = total_samples * 2  # base + rag
    print(
        f"[info] samples={total_samples}, expected_model_calls={total_calls}, "
        f"rerank_mode={args.rerank_mode}"
    )

    old_rerank_mode = config.RERANK_MODE
    config.RERANK_MODE = args.rerank_mode
    try:
        service = NavRAGService()

        rows: List[dict] = []
        start_ts = time.time()
        for idx, s in enumerate(samples, start=1):
            sid = s["id"]
            q = s["question"]

            # 使用独立 session，避免样本之间历史串扰
            base_cfg = {"configurable": {"session_id": f"eval_{sid}_base"}}
            rag_cfg = {"configurable": {"session_id": f"eval_{sid}_rag"}}

            sample_start = time.time()
            result = service.compare_answers(q, base_cfg=base_cfg, rag_cfg=rag_cfg)
            sample_cost = time.time() - sample_start

            for model_name, answer in (("base", result["base_answer"]), ("rag", result["rag_answer"])):
                metrics = score_answer(answer, s)
                rows.append(
                    {
                        "id": sid,
                        "category": s.get("category", ""),
                        "difficulty": s.get("difficulty", ""),
                        "model": model_name,
                        "question": q,
                        "answer": answer,
                        **metrics,
                    }
                )

            if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total_samples):
                elapsed = time.time() - start_ts
                avg = elapsed / idx
                eta = avg * (total_samples - idx)
                print(
                    f"[progress] {idx}/{total_samples} "
                    f"sample_cost={sample_cost:.2f}s elapsed={elapsed:.1f}s eta={eta:.1f}s"
                )

        summary = summarize(rows)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = outdir / f"eval_answers_{ts}.csv"
        md_path = outdir / f"eval_report_{ts}.md"

        write_csv(csv_path, rows)
        write_markdown(md_path, summary, rows, dataset_path, args.rerank_mode)

        elapsed_total = time.time() - start_ts
        print(f"[ok] rows={len(rows)}")
        print(f"[ok] elapsed={elapsed_total:.1f}s")
        print(f"[ok] csv={csv_path}")
        print(f"[ok] md={md_path}")
    finally:
        config.RERANK_MODE = old_rerank_mode


if __name__ == "__main__":
    main()
