# Baseline Snapshot

- Time: `2026-04-16T14:30:58`
- Project root: `D:\cx_proj\HH_llm`
- Git head: ``
- Git branch: ``
- Git dirty: `false`

## Runtime

- Python: `3.8.8 (default, Apr 13 2021, 15:08:03) [MSC v.1916 64 bit (AMD64)]`
- Platform: `Windows-10-10.0.26100-SP0`

## Config

- CHAT_MODEL_NAME: `qwen-flash`
- EMBEDDING_MODEL_NAME: `text-embedding-v4`
- OPENAI_BASE_URL: `https://dashscope.aliyuncs.com/compatible-mode/v1`
- RERANK_MODE: `keyword`
- RECALL_TOP_K: `12`
- BM25_TOP_K: `12`
- FUSION_TOP_K: `16`
- RERANK_TOP_K: `6`

## Environment

- NAV_CHAT_MODEL: ``
- NAV_OPENAI_BASE_URL: ``
- NAV_RERANK_MODE: ``
- DASHSCOPE_API_KEY(masked): `sk-c...cfb9`

## Latest Reports

- eval_report: `D:\cx_proj\HH_llm\code\evaluation\results\eval_report_20260406_150720.md`
- retrieval_report: `D:\cx_proj\HH_llm\code\evaluation\results\retrieval_eval_cross_encoder_bm25only_20260406_145651.md`
- ragas_report: `D:\cx_proj\HH_llm\code\evaluation\results\ragas_rag_cross_encoder_20260408_120418.md`

## Metrics

```json
{
  "answer_eval": {
    "base": {
      "count": 20.0,
      "avg_total": 4.7,
      "avg_fact_hit": 0.75,
      "avg_citation": 0.75,
      "avg_actionability": 1.0
    },
    "rag": {
      "count": 20.0,
      "avg_total": 4.8,
      "avg_fact_hit": 0.9,
      "avg_citation": 0.9,
      "avg_actionability": 1.0
    }
  },
  "retrieval_eval": {
    "recall_at_3": 0.95,
    "recall_at_5": 1.0,
    "mrr": 0.7894,
    "ndcg_at_5": 0.8272
  },
  "ragas_eval": {
    "faithfulness": 0.6549,
    "context_recall": 1.0
  }
}
```

## Recommended Commands (same baseline)

```bash
python evaluation/run_eval.py --limit 20 --rerank-mode cross_encoder
python evaluation/retrieval_eval.py --limit 60 --rerank-mode cross_encoder
python evaluation/ragas_eval.py --limit 20 --channel rag --rerank-mode cross_encoder --answer-rel-strictness 1 --max-workers 2 --timeout 180 --max-retries 3
```