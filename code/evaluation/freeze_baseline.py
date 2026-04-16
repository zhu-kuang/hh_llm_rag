import argparse
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import config


def _mask_secret(secret: Optional[str]) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def _safe_run(cmd: List[str], cwd: Path) -> str:
    try:
        out = subprocess.check_output(cmd, cwd=str(cwd), stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def _git_info(project_root: Path) -> Dict[str, str]:
    return {
        "head": _safe_run(["git", "rev-parse", "HEAD"], project_root),
        "branch": _safe_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], project_root),
        "dirty": "true" if _safe_run(["git", "status", "--porcelain"], project_root) else "false",
    }


def _latest_report(results_dir: Path, prefix: str) -> Optional[Path]:
    files = sorted(
        results_dir.glob(f"{prefix}_*.md"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def _parse_eval_report(path: Path) -> Dict[str, Dict[str, float]]:
    """
    Parse rows like:
    | rag | 20 | 4.120 | 0.830 | 0.700 | 0.950 |
    """
    table_row = re.compile(
        r"^\|\s*(base|rag)\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|$",
        re.IGNORECASE,
    )
    out: Dict[str, Dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = table_row.match(line.strip())
        if not m:
            continue
        channel = m.group(1).lower()
        out[channel] = {
            "count": float(m.group(2)),
            "avg_total": float(m.group(3)),
            "avg_fact_hit": float(m.group(4)),
            "avg_citation": float(m.group(5)),
            "avg_actionability": float(m.group(6)),
        }
    return out


def _parse_retrieval_report(path: Path) -> Dict[str, float]:
    patterns = {
        "recall_at_3": re.compile(r"Recall@3:\s*\*\*([0-9.]+)\*\*", re.IGNORECASE),
        "recall_at_5": re.compile(r"Recall@5:\s*\*\*([0-9.]+)\*\*", re.IGNORECASE),
        "mrr": re.compile(r"MRR:\s*\*\*([0-9.]+)\*\*", re.IGNORECASE),
        "ndcg_at_5": re.compile(r"nDCG@5:\s*\*\*([0-9.]+)\*\*", re.IGNORECASE),
    }
    text = path.read_text(encoding="utf-8", errors="ignore")
    out: Dict[str, float] = {}
    for k, p in patterns.items():
        m = p.search(text)
        if m:
            out[k] = float(m.group(1))
    return out


def _parse_ragas_report(path: Path) -> Dict[str, float]:
    # Parse lines like: - faithfulness: **0.6549**
    metric_line = re.compile(r"^\-\s*([A-Za-z0-9_]+):\s*\*\*([0-9.]+)\*\*\s*$")
    out: Dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = metric_line.match(line.strip())
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def _write_markdown(path: Path, snapshot: dict) -> None:
    lines = [
        "# Baseline Snapshot",
        "",
        f"- Time: `{snapshot['timestamp']}`",
        f"- Project root: `{snapshot['project_root']}`",
        f"- Git head: `{snapshot['git'].get('head', '')}`",
        f"- Git branch: `{snapshot['git'].get('branch', '')}`",
        f"- Git dirty: `{snapshot['git'].get('dirty', '')}`",
        "",
        "## Runtime",
        "",
        f"- Python: `{snapshot['runtime']['python']}`",
        f"- Platform: `{snapshot['runtime']['platform']}`",
        "",
        "## Config",
        "",
        f"- CHAT_MODEL_NAME: `{snapshot['config']['CHAT_MODEL_NAME']}`",
        f"- EMBEDDING_MODEL_NAME: `{snapshot['config']['EMBEDDING_MODEL_NAME']}`",
        f"- OPENAI_BASE_URL: `{snapshot['config']['OPENAI_BASE_URL']}`",
        f"- RERANK_MODE: `{snapshot['config']['RERANK_MODE']}`",
        f"- RECALL_TOP_K: `{snapshot['config']['RECALL_TOP_K']}`",
        f"- BM25_TOP_K: `{snapshot['config']['BM25_TOP_K']}`",
        f"- FUSION_TOP_K: `{snapshot['config']['FUSION_TOP_K']}`",
        f"- RERANK_TOP_K: `{snapshot['config']['RERANK_TOP_K']}`",
        "",
        "## Environment",
        "",
        f"- NAV_CHAT_MODEL: `{snapshot['env'].get('NAV_CHAT_MODEL', '')}`",
        f"- NAV_OPENAI_BASE_URL: `{snapshot['env'].get('NAV_OPENAI_BASE_URL', '')}`",
        f"- NAV_RERANK_MODE: `{snapshot['env'].get('NAV_RERANK_MODE', '')}`",
        f"- DASHSCOPE_API_KEY(masked): `{snapshot['env'].get('DASHSCOPE_API_KEY_MASKED', '')}`",
        "",
        "## Latest Reports",
        "",
        f"- eval_report: `{snapshot['latest_reports'].get('eval_report', '')}`",
        f"- retrieval_report: `{snapshot['latest_reports'].get('retrieval_report', '')}`",
        f"- ragas_report: `{snapshot['latest_reports'].get('ragas_report', '')}`",
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps(snapshot["metrics"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Recommended Commands (same baseline)",
        "",
        "```bash",
        "python evaluation/run_eval.py --limit 20 --rerank-mode cross_encoder",
        "python evaluation/retrieval_eval.py --limit 60 --rerank-mode cross_encoder",
        "python evaluation/ragas_eval.py --limit 20 --channel rag --rerank-mode cross_encoder --answer-rel-strictness 1 --max-workers 2 --timeout 180 --max-retries 3",
        "```",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=str(CODE_ROOT / "evaluation" / "results"))
    args = parser.parse_args()

    project_root = CODE_ROOT.parent
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = outdir / f"baseline_config_{ts}.json"
    md_path = outdir / f"baseline_snapshot_{ts}.md"

    eval_report = _latest_report(outdir, "eval_report")
    retrieval_report = _latest_report(outdir, "retrieval_eval")
    ragas_report = _latest_report(outdir, "ragas")

    metrics: Dict[str, dict] = {}
    if eval_report:
        metrics["answer_eval"] = _parse_eval_report(eval_report)
    if retrieval_report:
        metrics["retrieval_eval"] = _parse_retrieval_report(retrieval_report)
    if ragas_report:
        metrics["ragas_eval"] = _parse_ragas_report(ragas_report)

    snapshot = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(project_root),
        "git": _git_info(project_root),
        "runtime": {
            "python": sys.version.replace("\n", " "),
            "platform": platform.platform(),
        },
        "config": {
            "CHAT_MODEL_NAME": config.CHAT_MODEL_NAME,
            "EMBEDDING_MODEL_NAME": config.EMBEDDING_MODEL_NAME,
            "OPENAI_BASE_URL": config.OPENAI_BASE_URL,
            "RERANK_MODE": config.RERANK_MODE,
            "RECALL_TOP_K": config.RECALL_TOP_K,
            "BM25_TOP_K": config.BM25_TOP_K,
            "FUSION_TOP_K": config.FUSION_TOP_K,
            "RERANK_TOP_K": config.RERANK_TOP_K,
            "RERANK_CE_MODEL_NAME": config.RERANK_CE_MODEL_NAME,
            "RERANK_CE_DEVICE": config.RERANK_CE_DEVICE,
            "RERANK_CE_BATCH_SIZE": config.RERANK_CE_BATCH_SIZE,
        },
        "env": {
            "NAV_CHAT_MODEL": os.getenv("NAV_CHAT_MODEL", ""),
            "NAV_OPENAI_BASE_URL": os.getenv("NAV_OPENAI_BASE_URL", ""),
            "NAV_RERANK_MODE": os.getenv("NAV_RERANK_MODE", ""),
            "NAV_RAGAS_EVAL_MODEL": os.getenv("NAV_RAGAS_EVAL_MODEL", ""),
            "NAV_RAGAS_EVAL_EMBED_MODEL": os.getenv("NAV_RAGAS_EVAL_EMBED_MODEL", ""),
            "DASHSCOPE_API_KEY_MASKED": _mask_secret(os.getenv("DASHSCOPE_API_KEY", "")),
        },
        "latest_reports": {
            "eval_report": str(eval_report) if eval_report else "",
            "retrieval_report": str(retrieval_report) if retrieval_report else "",
            "ragas_report": str(ragas_report) if ragas_report else "",
        },
        "metrics": metrics,
    }

    json_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(md_path, snapshot)

    print(f"[ok] baseline config -> {json_path}")
    print(f"[ok] baseline snapshot -> {md_path}")


if __name__ == "__main__":
    main()
