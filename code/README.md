# HH_llm: Navigation RAG MVP

## 1. Goal
Build a navigation-domain RAG assistant using `data/navrules.pdf` as first-party evidence.

## 2. Current Scope
- Parse PDF by page
- Clean + chunk with metadata (`page`, `rule_ids`, `source`)
- Build local Chroma vector index
- Query with hybrid retrieval (vector + BM25) + rerank
- Compare two answers for the same question:
  - Base model direct answer (no retrieval)
  - RAG-enhanced answer (with retrieval + rerank)
- Persist chat history locally
- Evaluate answer quality and retrieval quality with offline scripts

## 3. Structure
- `config.py`: project configuration
- `ingest/pdf_ingest.py`: PDF load/clean/chunk/ingest record
- `retrieval/vector_store.py`: vector index wrapper
- `retrieval/hybrid_retriever.py`: hybrid retriever (vector + BM25 + RRF fusion)
- `retrieval/rerank.py`: rerank
- `build_index.py`: index build entry
- `rag_service.py`: end-to-end RAG chain
- `chat_history_store.py`: local JSON chat history
- `app/chat_app.py`: Streamlit chat UI
- `evaluation/run_eval.py`: end-to-end answer eval (`base` vs `rag`)
- `evaluation/build_nav_eval_v2.py`: build decision-oriented eval set (`nav_eval_v2`)
- `evaluation/retrieval_eval.py`: retrieval metrics eval (Recall/MRR/nDCG)
- `evaluation/ragas_eval.py`: Ragas eval (faithfulness/relevancy/context recall)
- `evaluation/dataset/nav_eval_v1.jsonl`: v1 benchmark set (60 samples)
- `evaluation/dataset/nav_eval_v2.jsonl`: v2 decision benchmark set (20 samples)

## 4. Run
```bash
cd /home/zhukuang/projects/HH_llm/code
python build_index.py
streamlit run app/chat_app.py
```

### Model switch
Set DashScope compatible-mode envs before running:
```bash
export DASHSCOPE_API_KEY=sk-xxx
export NAV_CHAT_MODEL=qwen-flash
# optional:
# export NAV_CHAT_MODEL=qwen-plus
# export NAV_OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# export NAV_ENABLE_THINKING=true
# export NAV_RERANK_MODE=keyword          # keyword | cross_encoder | hybrid
# export NAV_RERANK_CE_MODEL=BAAI/bge-reranker-base
# export NAV_RERANK_CE_DEVICE=cpu
# export NAV_RAGAS_EVAL_MODEL=qwen-flash
# export NAV_RAGAS_EVAL_EMBED_MODEL=text-embedding-v4
```

## 5. Next Iterations
- Replace lightweight rerank with cross-encoder/LLM rerank
- Add citation constraints (must output rule + page)
- Expand eval set for collision-avoidance scenarios

## 6. Compare Mode Notes
- The app shows two answers in vertical order for each query.
- Two independent history sessions are used:
  - `captain_demo_base` for base model direct answers
  - `captain_demo_rag` for RAG answers

## 7. Evaluation
```bash
cd /home/zhukuang/projects/HH_llm/code

# Answer quality (needs model API key)
python evaluation/run_eval.py --limit 20
python evaluation/run_eval.py --dataset evaluation/dataset/nav_eval_v2.jsonl --limit 20
python evaluation/run_eval.py --limit 20 --rerank-mode keyword
python evaluation/run_eval.py --limit 20 --rerank-mode cross_encoder

# Retrieval quality (no generation call)
python evaluation/retrieval_eval.py --limit 60

# If embedding API is unavailable in current environment, use BM25-only fallback
python evaluation/retrieval_eval.py --limit 60 --bm25-only

# A/B rerank mode
python evaluation/retrieval_eval.py --limit 60 --rerank-mode keyword
python evaluation/retrieval_eval.py --limit 60 --rerank-mode cross_encoder

# Ragas quality (needs ragas + datasets)
python evaluation/ragas_eval.py --limit 20 --channel rag --rerank-mode cross_encoder
# Stable mode (recommended for DashScope-compatible endpoints)
python evaluation/ragas_eval.py --limit 20 --channel rag --rerank-mode cross_encoder --answer-rel-strictness 1 --max-workers 2 --timeout 180 --max-retries 3
```
