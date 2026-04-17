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
from evaluation.scoring import ALL_METRICS, detect_dataset_version, score_answer
from rag_service import NavRAGService


def load_dataset(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize(rows: List[dict], metric_keys: List[str]) -> Dict[str, dict]:
    agg: Dict[str, dict] = {}
    for model_name in ("base", "rag"):
        subset = [r for r in rows if r["model"] == model_name]
        if not subset:
            continue

        sums = defaultdict(float)
        counts = defaultdict(int)
        for r in subset:
            for k in metric_keys:
                if k in r:
                    sums[k] += float(r[k])
                    counts[k] += 1

        avg = {}
        for k in metric_keys:
            if counts[k] > 0:
                avg[f"avg_{k}"] = round(sums[k] / counts[k], 4)

        agg[model_name] = {"count": len(subset), **avg}
    return agg


def write_csv(path: Path, rows: List[dict], dataset_version: str) -> None:
    fields = [
        "id",
        "category",
        "scenario_type",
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
    if dataset_version == "v2":
        fields.extend(
            [
                "decision_correctness",
                "risk_conservativeness",
                "citation_precision",
                "decision_total_score",
                "v2_total_score",
            ]
        )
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
    dataset_version: str,
) -> None:
    lines = []
    lines.append(f"# Eval Report ({dataset_path.stem})")
    lines.append("")
    lines.append(f"- Dataset: `{dataset_path}`")
    lines.append(f"- Dataset version: `{dataset_version}`")
    lines.append(f"- Time: `{datetime.now().isoformat(timespec='seconds')}`")
    lines.append(f"- Rerank mode: `{rerank_mode}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    if dataset_version == "v2":
        lines.append(
            "| model | count | avg_total(v1) | avg_v2_total | avg_decision | avg_risk_cons | avg_citation_precision | avg_fact_hit |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append("| model | count | avg_total | avg_fact_hit | avg_citation | avg_actionability |")
        lines.append("|---|---:|---:|---:|---:|---:|")

    for model in ("base", "rag"):
        if model not in summary:
            continue
        s = summary[model]
        if dataset_version == "v2":
            lines.append(
                "| {model} | {count} | {avg_total:.3f} | {avg_v2_total:.3f} | {avg_decision:.3f} | {avg_risk:.3f} | {avg_cit_p:.3f} | {avg_fact_hit:.3f} |".format(
                    model=model,
                    count=s["count"],
                    avg_total=s.get("avg_total_score", 0.0),
                    avg_v2_total=s.get("avg_v2_total_score", 0.0),
                    avg_decision=s.get("avg_decision_correctness", 0.0),
                    avg_risk=s.get("avg_risk_conservativeness", 0.0),
                    avg_cit_p=s.get("avg_citation_precision", 0.0),
                    avg_fact_hit=s.get("avg_fact_hit_ratio", 0.0),
                )
            )
        else:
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

    low_key = "v2_total_score" if dataset_version == "v2" else "total_score"
    rag_rows = sorted([r for r in rows if r["model"] == "rag"], key=lambda x: x.get(low_key, x["total_score"]))[:8]
    for r in rag_rows:
        lines.append(f"- `{r['id']}` score={r.get(low_key, 0.0):.2f} q={r['question']}")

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
    dataset_version = detect_dataset_version(samples[0]) if samples else "v1"
    metric_keys = list(ALL_METRICS if dataset_version == "v2" else ALL_METRICS[:7])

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
                        "scenario_type": s.get("scenario_type", ""),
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

        summary = summarize(rows, metric_keys=metric_keys)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = outdir / f"eval_answers_{ts}.csv"
        md_path = outdir / f"eval_report_{ts}.md"

        write_csv(csv_path, rows, dataset_version=dataset_version)
        write_markdown(md_path, summary, rows, dataset_path, args.rerank_mode, dataset_version=dataset_version)

        elapsed_total = time.time() - start_ts
        print(f"[ok] rows={len(rows)}")
        print(f"[ok] elapsed={elapsed_total:.1f}s")
        print(f"[ok] csv={csv_path}")
        print(f"[ok] md={md_path}")
    finally:
        config.RERANK_MODE = old_rerank_mode


if __name__ == "__main__":
    main()
