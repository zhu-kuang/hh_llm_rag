# Cross-Encoder 重排接入方案（HH_llm）

## 1. 目标
- 在现有 `hybrid retrieval (vector + BM25 + RRF)` 之后，引入 cross-encoder 对候选文档进行语义精排。
- 目标提升指标：`MRR`、`nDCG@5`，并间接提升端到端 `avg_total`。

## 2. 现状与改造位置
现状链路：
1. `HybridRetriever.recall()` 产出候选文档
2. `retrieval/rerank.py` 做轻量关键词打分
3. 进入 `rag_service` 上下文拼装

改造点：
1. 在 `retrieval/` 新增 cross-encoder reranker 模块
2. `rerank.py` 改为“多模式路由”（keyword / cross-encoder / hybrid）
3. `config.py` 增加 rerank 模式与模型配置
4. 评测脚本增加模式切换参数，支持 A/B 对比

## 3. 推荐实现（第一版）
## 3.1 模型建议
- 首选：支持中英混合语义匹配的 cross-encoder（可先选体量中等模型）
- 原则：
  - 先保证推理可用，再追求极致精度
  - 模型需支持本地推理或稳定 API 调用

## 3.2 依赖建议
- `sentence-transformers`
- `torch`

说明：
- 依赖较重，建议按需安装。
- 若未安装或加载失败，自动回退到 keyword rerank。

## 3.3 配置项（建议新增）
在 `config.py` 新增：
- `RERANK_MODE`：`keyword` / `cross_encoder` / `hybrid`
- `RERANK_CE_MODEL_NAME`
- `RERANK_CE_DEVICE`：`cpu` / `cuda`
- `RERANK_CE_BATCH_SIZE`
- `RERANK_CANDIDATE_K`：进入重排的候选上限

## 4. 代码改造步骤
1. 新增文件 `retrieval/cross_encoder_reranker.py`
- 输入：`query`, `docs`
- 输出：按相关性排序后的 docs
- 支持批处理推理

2. 修改 `retrieval/rerank.py`
- 保留现有 `score_doc` 关键词逻辑（作为 fallback）
- 新增路由函数：
  - `if RERANK_MODE == 'cross_encoder'` -> CE rerank
  - `elif RERANK_MODE == 'hybrid'` -> 先 CE，失败后 keyword
  - `else` -> keyword

3. 修改 `rag_service.py`
- 保持调用入口不变，仅替换 `rerank_docs(...)` 内部策略
- 保障与旧版本兼容

4. 修改评测脚本
- `evaluation/retrieval_eval.py` 增加 `--rerank-mode`
- 输出报告里标记本次 rerank 模式，便于对比追踪

## 5. 验收标准
1. 检索评测：
- `MRR` 相比当前版本提升
- `nDCG@5` 相比当前版本提升

2. 端到端评测：
- `rag avg_total` 提升
- 低分类别（当前 `action_avoidance`）分数改善

3. 工程稳定性：
- 无 CE 依赖时仍可运行（自动回退）
- 推理耗时可接受（每题增加时延在可控范围）

## 6. 风险与应对
1. 时延上升
- 应对：限制 `RERANK_CANDIDATE_K`，启用 batch

2. 资源占用高
- 应对：先 CPU 小模型验证，再迁移 GPU

3. 依赖安装复杂
- 应对：默认保持 keyword 模式，CE 作为可选功能开关

## 7. 回滚策略
- 不删除旧逻辑，保留 keyword rerank。
- 任何异常可通过 `RERANK_MODE=keyword` 即时回退。

## 8. 建议实施顺序
1. 第一步：接入 CE 模块但默认关闭（不影响现网）
2. 第二步：本地跑 `retrieval_eval` 做 A/B
3. 第三步：小流量切换到 `cross_encoder`
4. 第四步：根据报告决定是否设为默认模式
