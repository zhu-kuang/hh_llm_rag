# 评测数据集说明

当前目录包含两套数据集：

1. `nav_eval_v1.jsonl`：问答基础评测（阶段1口径）
2. `nav_eval_v2.jsonl`：决策评测升级版（阶段2口径）

## 1. nav_eval_v1 字段

- `id`: 样本唯一编号
- `question`: 用户问题
- `category`: 场景类别
- `difficulty`: 难度（easy/medium/hard）
- `must_cite_rule`: 是否要求引用规则
- `expected_facts`: 期望规则（如 `Rule 14`）
- `expected_keywords`: 期望结论/动作关键词
- `notes`: 标注说明

## 2. nav_eval_v2 新增字段

在保留 v1 字段基础上，新增决策维度字段：

- `scenario_type`: 场景类型（crossing/head_on/overtaking/...）
- `ownship_state`: 本船态势描述
- `target_state`: 目标船态势描述
- `risk_level_expected`: 期望风险等级（低/中/高）
- `decision_expected`: 期望决策要点
  - 推荐格式：
    - `must_include`: 必须出现的关键动作/判断
    - `any_of`: 至少出现一个
    - `must_not_include`: 不应出现（明显违背规则）
- `citation_expected`: 期望引用
  - 示例：`{"rules": ["Rule 15", "Rule 16"]}`

## 3. 评测脚本兼容性

- `evaluation/run_eval.py` 会自动识别数据集版本：
  - v1：输出原有指标
  - v2：在原有指标上新增
    - `decision_correctness`
    - `risk_conservativeness`
    - `citation_precision`
    - `decision_total_score`
    - `v2_total_score`

## 4. 常用命令

```powershell
# v1（保留历史口径）
python evaluation/run_eval.py --dataset evaluation/dataset/nav_eval_v1.jsonl

# v2（阶段2决策评测）
python evaluation/run_eval.py --dataset evaluation/dataset/nav_eval_v2.jsonl
```
