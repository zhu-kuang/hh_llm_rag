import argparse
import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import List

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import config
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.rerank import rerank_docs
from retrieval.vector_store import VectorStoreService


RULE_DIGIT = re.compile(r"(\d+)")


def load_dataset(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _rule_digits(s: str) -> str:
    m = RULE_DIGIT.search(s)
    return m.group(1) if m else ""


def is_relevant(doc_text: str, rule_ids: str, expected_facts: List[str]) -> bool:
    text = (doc_text or "").lower()
    ids = (rule_ids or "").lower()
    for f in expected_facts:
        d = _rule_digits(f)
        if not d:
            continue
        if f"rule {d}" in text or f"rule{d}" in text:
            return True
        if d in ids:
            return True
    return False


def dcg(rels: List[int]) -> float:
    total = 0.0
    for i, r in enumerate(rels, start=1):
        total += r / math.log2(i + 1)
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(CODE_ROOT / "evaluation" / "dataset" / "nav_eval_v1.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--outdir", default=str(CODE_ROOT / "evaluation" / "results"))
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument(
        "--rerank-mode",
        default=config.RERANK_MODE,
        choices=["keyword", "cross_encoder", "hybrid"],
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(dataset_path)
    if args.limit > 0:
        data = data[: args.limit]

    vs = VectorStoreService()
    retriever = HybridRetriever(vs)

    rows = []
    recall3 = recall5 = mrr = ndcg5 = 0.0

    for item in data:
        q = item["question"]
        expected = item.get("expected_facts", [])

        recalled = retriever.recall(
            q,
            vector_k=config.RECALL_TOP_K,
            bm25_k=config.BM25_TOP_K,
            fusion_k=config.FUSION_TOP_K,
            use_vector=not args.bm25_only,
            use_bm25=True,
        )
        ranked = rerank_docs(
            q,
            recalled,
            top_k=max(5, config.RERANK_TOP_K),
            mode=args.rerank_mode,
        )

        rels = []
        first_rel_rank = None
        for idx, d in enumerate(ranked[:5], start=1):
            rel = int(is_relevant(d.page_content, str(d.metadata.get("rule_ids", "")), expected))
            rels.append(rel)
            if rel and first_rel_rank is None:
                first_rel_rank = idx

        r3 = 1.0 if any(rels[:3]) else 0.0
        r5 = 1.0 if any(rels[:5]) else 0.0
        rr = 1.0 / first_rel_rank if first_rel_rank else 0.0

        ideal = sorted(rels, reverse=True)
        d_val = dcg(rels)
        i_val = dcg(ideal)
        n5 = (d_val / i_val) if i_val > 0 else 0.0

        recall3 += r3
        recall5 += r5
        mrr += rr
        ndcg5 += n5

        rows.append(
            {
                "id": item["id"],
                "category": item.get("category", ""),
                "question": q,
                "recall_at_3": r3,
                "recall_at_5": r5,
                "mrr": rr,
                "ndcg_at_5": n5,
            }
        )

    n = max(len(rows), 1)
    metrics = {
        "recall_at_3": round(recall3 / n, 4),
        "recall_at_5": round(recall5 / n, 4),
        "mrr": round(mrr / n, 4),
        "ndcg_at_5": round(ndcg5 / n, 4),
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = f"{args.rerank_mode}_{'bm25only' if args.bm25_only else 'hybrid'}"
    csv_path = outdir / f"retrieval_eval_{mode_tag}_{ts}.csv"
    md_path = outdir / f"retrieval_eval_{mode_tag}_{ts}.md"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "category", "question", "recall_at_3", "recall_at_5", "mrr", "ndcg_at_5"],
        )
        w.writeheader()
        for r in rows:
            w.writerow(r)

    md_lines = [
        "# Retrieval Eval Report (nav_eval_v1)",
        "",
        f"- Dataset: `{dataset_path}`",
        f"- Time: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Rerank mode: `{args.rerank_mode}`",
        f"- Recall mode: `{'bm25-only' if args.bm25_only else 'hybrid(vector+bm25)'}`",
        "",
        "## Metrics",
        "",
        f"- Recall@3: **{metrics['recall_at_3']:.4f}**",
        f"- Recall@5: **{metrics['recall_at_5']:.4f}**",
        f"- MRR: **{metrics['mrr']:.4f}**",
        f"- nDCG@5: **{metrics['ndcg_at_5']:.4f}**",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[ok] samples={len(rows)}")
    print(f"[ok] metrics={metrics}")
    print(f"[ok] csv={csv_path}")
    print(f"[ok] md={md_path}")


if __name__ == "__main__":
    main()
