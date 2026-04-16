import argparse
import csv
import json
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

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


def build_reference(sample: dict) -> str:
    facts = sample.get("expected_facts", [])
    keywords = sample.get("expected_keywords", [])
    chunks: List[str] = []
    if facts:
        chunks.append("Expected rules: " + ", ".join(facts))
    if keywords:
        chunks.append("Expected keywords: " + ", ".join(keywords))
    return " | ".join(chunks)


def _safe_float(v):
    # 有些 ragas 版本会返回逐样本列表，这里聚合成均值（忽略 NaN）
    if isinstance(v, list):
        vals = []
        for x in v:
            try:
                fx = float(x)
            except Exception:
                continue
            if not math.isnan(fx):
                vals.append(fx)
        if not vals:
            return float("nan")
        return sum(vals) / len(vals)

    try:
        return float(v)
    except Exception:
        return v


def _is_nan(v: object) -> bool:
    try:
        return math.isnan(float(v))
    except Exception:
        return False


def _nanmean(vals: List[float]) -> float:
    clean = [float(x) for x in vals if not _is_nan(x)]
    if not clean:
        return float("nan")
    return sum(clean) / len(clean)


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return float("nan")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0 or nb <= 0:
        return float("nan")
    return dot / ((na ** 0.5) * (nb ** 0.5))


def _fallback_answer_relevancy(records: List[dict], embeddings) -> float:
    # 兜底策略：直接计算 question-answer 语义相似度均值，避免结构化输出失败导致全 NaN。
    sims: List[float] = []
    for r in records:
        q = _norm_text(r.get("question"))
        a = _norm_text(r.get("answer"))
        if not q or not a:
            continue
        try:
            q_vec = embeddings.embed_query(q)  # type: ignore[attr-defined]
            a_vec = embeddings.embed_query(a)  # type: ignore[attr-defined]
        except Exception:
            continue
        s = _cosine(q_vec, a_vec)
        if not _is_nan(s):
            # 归一化到 [0,1]
            sims.append(max(0.0, min(1.0, (s + 1.0) / 2.0)))
    if not sims:
        return float("nan")
    return sum(sims) / len(sims)


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_PATTERN.findall(text or "")}


def _fallback_answer_relevancy_lexical(records: List[dict]) -> float:
    # 纯本地兜底：question-answer 词面 Jaccard，相当于“最低可用”相关性指标。
    vals: List[float] = []
    for r in records:
        q = _norm_text(r.get("question"))
        a = _norm_text(r.get("answer"))
        q_set = _tokenize(q)
        a_set = _tokenize(a)
        if not q_set or not a_set:
            continue
        inter = len(q_set & a_set)
        union = len(q_set | a_set)
        if union > 0:
            vals.append(inter / union)
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def _metric_aliases(name: str) -> List[str]:
    alias_map = {
        "faithfulness": ["faithfulness"],
        "answer_relevancy": ["answer_relevancy", "answer_relevance"],
        "context_recall": ["context_recall"],
    }
    return alias_map.get(name, [name])


def _extract_metric_value(result: object, metric_name: str):
    keys = _metric_aliases(metric_name)

    # 1) ragas Result internals
    score_dict = getattr(result, "_scores_dict", None)
    if isinstance(score_dict, dict):
        for k in keys:
            if k in score_dict:
                return score_dict.get(k)

    # 2) to_dict()
    if hasattr(result, "to_dict"):
        try:
            data = result.to_dict()
            if isinstance(data, dict):
                for k in keys:
                    if k in data:
                        return data.get(k)
        except Exception:
            pass

    # 3) dict-like indexing
    for k in keys:
        try:
            return result[k]  # type: ignore[index]
        except Exception:
            continue

    return float("nan")


def _extract_metric_samples(result: object, metric_name: str) -> List[float]:
    keys = _metric_aliases(metric_name)
    values: List[float] = []

    if hasattr(result, "to_pandas"):
        try:
            df = result.to_pandas()
            for k in keys:
                if hasattr(df, "columns") and k in df.columns:
                    values = [float(v) for v in df[k].tolist() if not _is_nan(v)]
                    if values:
                        return values
        except Exception:
            pass

    val = _extract_metric_value(result, metric_name)
    if isinstance(val, list):
        for x in val:
            try:
                fx = float(x)
            except Exception:
                continue
            if not _is_nan(fx):
                values.append(fx)
    return values


def _norm_text(text: object, fallback: str = "") -> str:
    s = str(text or "").strip()
    if not s:
        return fallback
    return s


def _norm_contexts(ctxs: object) -> List[str]:
    if not isinstance(ctxs, list):
        return []
    cleaned: List[str] = []
    for c in ctxs:
        s = _norm_text(c)
        if s:
            cleaned.append(s)
    return cleaned


def _build_metric_objects(metric_names: List[str], answer_rel_strictness: int):
    # 使用 legacy 指标实现，兼容 DashScope + langchain-openai 路径
    from ragas.metrics._answer_relevance import AnswerRelevancy  # type: ignore
    from ragas.metrics._context_recall import ContextRecall  # type: ignore
    from ragas.metrics._faithfulness import Faithfulness  # type: ignore

    metric_pool = {
        "faithfulness": Faithfulness(),
        "answer_relevancy": AnswerRelevancy(strictness=max(1, answer_rel_strictness)),
        "context_recall": ContextRecall(),
    }
    selected: List[Tuple[str, object]] = []
    for name in metric_names:
        if name in metric_pool:
            selected.append((name, metric_pool[name]))
    return selected


def run_ragas(
    records: List[dict],
    metric_names: List[str],
    answer_rel_strictness: int = 1,
    max_workers: int = 2,
    timeout_s: int = 180,
    max_retries: int = 3,
) -> Dict[str, float]:
    # 默认沿用本项目的 DashScope 兼容模式，避免 ragas 误走 api.openai.com
    if os.getenv("DASHSCOPE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["DASHSCOPE_API_KEY"]
    if not os.getenv("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = config.OPENAI_BASE_URL

    try:
        from datasets import Dataset  # type: ignore
        from ragas import evaluate  # type: ignore
        from ragas.run_config import RunConfig  # type: ignore
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except Exception as e:
        raise RuntimeError(
            "Ragas dependencies missing/incompatible. Install with: "
            "pip install ragas datasets langchain-openai"
        ) from e

    ds = Dataset.from_dict(
        {
            "question": [_norm_text(r.get("question"), fallback="N/A") for r in records],
            "answer": [_norm_text(r.get("answer"), fallback="N/A") for r in records],
            "contexts": [_norm_contexts(r.get("contexts")) for r in records],
            "ground_truth": [_norm_text(r.get("reference"), fallback="N/A") for r in records],
        }
    )

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY / DASHSCOPE_API_KEY for ragas evaluation.")

    eval_llm = ChatOpenAI(
        model=config.RAGAS_EVAL_MODEL_NAME,
        base_url=config.OPENAI_BASE_URL,
        api_key=api_key,
        temperature=config.RAGAS_EVAL_TEMPERATURE,
    )
    eval_emb = OpenAIEmbeddings(
        model=config.RAGAS_EVAL_EMBED_MODEL_NAME,
        base_url=config.OPENAI_BASE_URL,
        api_key=api_key,
    )

    selected = _build_metric_objects(
        metric_names,
        answer_rel_strictness,
    )
    if not selected:
        raise ValueError("No valid metrics selected for ragas evaluation.")

    # 改成逐指标 evaluate：兼容性更好，且某个指标失败不影响其它指标。
    out: Dict[str, float] = {}
    run_cfg = RunConfig(
        timeout=max(30, int(timeout_s)),
        max_retries=max(0, int(max_retries)),
        max_workers=max(1, int(max_workers)),
    )
    for metric_name, metric_obj in selected:
        try:
            single_result = evaluate(
                dataset=ds,
                metrics=[metric_obj],
                llm=eval_llm,
                embeddings=eval_emb,
                run_config=run_cfg,
                raise_exceptions=False,
            )
            score = _safe_float(_extract_metric_value(single_result, metric_name))
            samples = _extract_metric_samples(single_result, metric_name)
            if _is_nan(score) and samples:
                score = _nanmean(samples)

            # 某些 provider 在并发下会导致 answer_relevancy 大量 NaN，自动降级重试一次
            if metric_name == "answer_relevancy" and _is_nan(score):
                retry_cfg = RunConfig(
                    timeout=max(60, int(timeout_s) * 2),
                    max_retries=max(0, int(max_retries)),
                    max_workers=1,
                )
                retry_result = evaluate(
                    dataset=ds,
                    metrics=[metric_obj],
                    llm=eval_llm,
                    embeddings=eval_emb,
                    run_config=retry_cfg,
                    raise_exceptions=False,
                )
                retry_score = _safe_float(_extract_metric_value(retry_result, metric_name))
                retry_samples = _extract_metric_samples(retry_result, metric_name)
                if _is_nan(retry_score) and retry_samples:
                    retry_score = _nanmean(retry_samples)
                score = retry_score
                samples = retry_samples or samples

            # 最终兜底：answer_relevancy 在部分 openai-compatible 端点上会出现结构化输出全失败
            if metric_name == "answer_relevancy" and _is_nan(score):
                fb = _fallback_answer_relevancy(records, eval_emb)
                if not _is_nan(fb):
                    print("[ragas] metric=answer_relevancy fallback=embedding_cosine")
                    score = fb
                else:
                    fb2 = _fallback_answer_relevancy_lexical(records)
                    if not _is_nan(fb2):
                        print("[ragas] metric=answer_relevancy fallback=lexical_jaccard")
                        score = fb2

            out[metric_name] = score if isinstance(score, float) else _safe_float(score)
            valid_n = len(samples)
            print(f"[ragas] metric={metric_name} score={out[metric_name]} valid_samples={valid_n}/{len(records)}")
        except Exception as metric_err:
            print(f"[ragas] metric={metric_name} failed: {metric_err}")
            out[metric_name] = float("nan")

    return out


def write_inputs_csv(path: Path, rows: List[dict]) -> None:
    fields = [
        "id",
        "channel",
        "category",
        "question",
        "answer",
        "reference",
        "contexts_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row = {k: r.get(k, "") for k in fields}
            row["contexts_count"] = len(r.get("contexts", []))
            w.writerow(row)


def write_report_md(
    path: Path,
    dataset_path: Path,
    channel: str,
    rerank_mode: str,
    metrics: Dict[str, float],
    rows: List[dict],
) -> None:
    lines = [
        "# Ragas Eval Report",
        "",
        f"- Dataset: `{dataset_path}`",
        f"- Time: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Channel: `{channel}`",
        f"- Rerank mode: `{rerank_mode}`",
        f"- Ragas eval llm: `{config.RAGAS_EVAL_MODEL_NAME}`",
        f"- Ragas eval embedding: `{config.RAGAS_EVAL_EMBED_MODEL_NAME}`",
        f"- Samples: `{len(rows)}`",
        "",
        "## Metrics",
        "",
    ]

    if not metrics:
        lines.append("No metrics returned from ragas evaluate().")
    else:
        for k, v in metrics.items():
            lines.append(f"- {k}: **{v:.4f}**" if isinstance(v, float) else f"- {k}: **{v}**")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(CODE_ROOT / "evaluation" / "dataset" / "nav_eval_v1.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--outdir", default=str(CODE_ROOT / "evaluation" / "results"))
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--channel", choices=["rag", "base"], default="rag")
    parser.add_argument(
        "--rerank-mode",
        default=config.RERANK_MODE,
        choices=["keyword", "cross_encoder", "hybrid"],
        help="override rerank mode for this eval run only",
    )
    parser.add_argument(
        "--metrics",
        default="faithfulness,answer_relevancy,context_recall",
        help="comma separated ragas metrics",
    )
    parser.add_argument("--answer-rel-strictness", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180, help="ragas request timeout (seconds)")
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    samples = load_dataset(dataset_path)
    if args.limit > 0:
        samples = samples[: args.limit]

    metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]

    old_rerank_mode = config.RERANK_MODE
    config.RERANK_MODE = args.rerank_mode

    try:
        service = NavRAGService()

        rows: List[dict] = []
        total = len(samples)
        start = time.time()

        for i, s in enumerate(samples, start=1):
            qid = s["id"]
            q = s["question"]
            cfg = {"configurable": {"session_id": f"ragas_{qid}_{args.channel}"}}

            docs = service.retrieve_context_docs(q)
            # 规范化类型，避免 ragas / provider 对非字符串输入报错
            contexts = [str(d.page_content or "") for d in docs]
            answer = str(service.answer_question(q, cfg=cfg, channel=args.channel) or "")
            reference = build_reference(s)

            rows.append(
                {
                    "id": qid,
                    "channel": args.channel,
                    "category": s.get("category", ""),
                    "question": q,
                    "answer": answer,
                    "contexts": contexts,
                    "reference": reference,
                }
            )

            if args.progress_every > 0 and (i % args.progress_every == 0 or i == total):
                elapsed = time.time() - start
                avg = elapsed / i
                eta = avg * (total - i)
                print(f"[progress] {i}/{total} elapsed={elapsed:.1f}s eta={eta:.1f}s")

        try:
            metrics = run_ragas(
                rows,
                metric_names,
                answer_rel_strictness=args.answer_rel_strictness,
                max_workers=args.max_workers,
                timeout_s=args.timeout,
                max_retries=args.max_retries,
            )
        except Exception as e:
            msg = str(e)
            if "401" in msg or "invalid_api_key" in msg.lower():
                raise RuntimeError(
                    "Ragas 评估鉴权失败。请检查环境变量："
                    "`DASHSCOPE_API_KEY`，并确认 `OPENAI_BASE_URL` 指向 DashScope 兼容端点。"
                ) from e
            raise

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"ragas_{args.channel}_{args.rerank_mode}"
        csv_path = outdir / f"{tag}_{ts}.csv"
        json_path = outdir / f"{tag}_{ts}.json"
        md_path = outdir / f"{tag}_{ts}.md"

        write_inputs_csv(csv_path, rows)
        json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report_md(md_path, dataset_path, args.channel, args.rerank_mode, metrics, rows)

        print(f"[ok] samples={len(rows)}")
        print(f"[ok] metrics={metrics}")
        print(f"[ok] csv={csv_path}")
        print(f"[ok] json={json_path}")
        print(f"[ok] md={md_path}")
    finally:
        config.RERANK_MODE = old_rerank_mode


if __name__ == "__main__":
    main()
