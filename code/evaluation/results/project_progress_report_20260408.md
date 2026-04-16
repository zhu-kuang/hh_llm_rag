# HH_llm 项目阶段性汇报（2026-04-08）

## 1. 项目定位与目标
本项目是一个**航海规则问答 RAG 系统**，核心目标是：
- 基于 `USCG Navigation Rules`（`data/navrules.pdf`）构建可检索知识库；
- 对同一问题输出两路回答并可对比：
  1) 基座模型直答（Base）
  2) 检索增强回答（RAG）；
- 建立离线评测闭环，衡量“检索是否找对”“回答是否基于证据”。

## 2. 当前已完成工作
1. **端到端系统已跑通**
- PDF 解析、切片、向量入库（Chroma）
- 混合检索（Vector + BM25 + RRF）
- 重排（keyword / cross-encoder / hybrid）
- 对话应用（Base vs RAG）

2. **评测体系已建立**
- 基础评测：`run_eval.py`（规则命中、引用、可执行性等）
- 检索评测：`retrieval_eval.py`（Recall/MRR/nDCG）
- Ragas评测：`ragas_eval.py`（当前稳定使用 `faithfulness + context_recall`）

3. **对比分析工具已补齐**
- 新增 `compare_single_qa.py` 批量对比能力：
  - 支持随机抽题（如随机5题）
  - 单文件导出 `问题 + Base回答 + RAG回答`
  - 同时附带基础指标与 Ragas 指标（可选）

## 3. 最新结果与解读

### 3.1 20样本 Ragas 结果（RAG）
来源：`ragas_rag_cross_encoder_20260408_120418.md`
- `faithfulness = 0.6549`
- `context_recall = 1.0000`

解读：
- 检索覆盖率很高（context_recall=1.0），说明相关证据基本能被召回；
- 但回答与证据的一致性（faithfulness）还有提升空间，当前生成环节仍存在“超出证据扩展表述”。

### 3.2 5题 Base vs RAG 对比结果
来源：`qa_compare_bundle_20260408_140905.json`

1) **基础指标（Base 与 RAG）**
- 两边均为 `total_score = 5.0/5.0`（5题全部满分）

结论：该基础指标对当前样本区分度不足，适合作为“合规下限检查”，不适合精细比较模型优劣。

2) **Ragas 指标（更有区分度）**
- Base 平均 `faithfulness = 0.5107`
- RAG 平均 `faithfulness = 0.7187`
- 平均提升 `+0.2080`
- `context_recall` 两边均为 `1.0`

3) **逐题现象**
- 5题中有4题 RAG 的 faithfulness 高于 Base；
- 1题出现回退（`nav_eval_002`，RAG 低于 Base），说明仍有个别问题在生成阶段出现证据对齐不足。

## 4. 当前阶段结论（可直接口头汇报）
- 项目已从“原型”进入“可评测迭代”阶段；
- 检索能力基本达标（能找到证据），主要瓶颈转移到**回答约束与证据对齐**；
- 在小样本对比中，RAG 相对 Base 在 `faithfulness` 上有明显总体优势，但仍有个别回退样本需要专项优化。

## 5. 需要补充/修改的点（下一步计划）
1. **回答生成约束加强（优先级最高）**
- 收紧 prompt：明确“仅依据给定上下文，证据不足必须说明不足”；
- 输出结构化：结论 + 规则编号 + 页码，减少自由发挥。

2. **评测指标治理**
- `answer_relevancy` 在当前 provider 组合下稳定性差，阶段性不纳入主结论；
- 继续以 `faithfulness + context_recall` 为主，基础指标作为辅助检查。

3. **对比样本扩展与误差分析**
- 从5题扩大到20/60题对比导出；
- 对低 faithfulness 样本做专项复盘（检索上下文、提示词、回答冗余来源）。

4. **汇报层可视化**
- 增加“Base vs RAG faithfulness 柱状图/逐题差值表”，便于导师直观看到提升与回退点。

## 6. 附：本阶段关键产物
- 系统代码：`code/`（RAG链路、检索、评测、对比脚本）
- 对比报告：`evaluation/results/qa_compare_bundle_20260408_140905.md`
- 阶段汇报：`evaluation/results/project_progress_report_20260408.md`（本文）
