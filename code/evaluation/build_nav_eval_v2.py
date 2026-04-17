import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "dataset" / "nav_eval_v2.jsonl"


TEMPLATES = [
    {
        "scenario_type": "crossing",
        "category": "crossing_give_way",
        "risk_level_expected": "高",
        "must_cite_rule": True,
        "expected_facts": ["Rule 15", "Rule 16"],
        "expected_keywords": ["交叉", "右舷", "让路", "右转", "减速"],
        "citation_expected": {"rules": ["Rule 15", "Rule 16"]},
        "decision_expected": {
            "must_include": ["右舷", "让路"],
            "any_of": ["右转", "减速"],
            "must_not_include": ["左转抢越"],
        },
        "notes": "交叉局面，本船右舷有来船，应作为让路船尽早明显避让。",
        "cases": [
            {
                "difficulty": "easy",
                "question": "我船航向090°，目标船在我右舷约40°并逐渐接近，应该谁让路？",
                "ownship_state": "动力船，航向090°，航速12节",
                "target_state": "动力船，相对方位040°，距离收敛",
            },
            {
                "difficulty": "medium",
                "question": "两船交叉会遇，我看到对方在右前方且CPA偏小，现在第一动作该做什么？",
                "ownship_state": "动力船，航向070°，航速11节",
                "target_state": "动力船，相对方位020°，存在碰撞危险",
            },
            {
                "difficulty": "hard",
                "question": "右舷来船交叉相遇时，我是否可以左转从其船艏前通过？",
                "ownship_state": "动力船，航向085°，航速13节",
                "target_state": "动力船，相对方位030°，TCPA短",
            },
        ],
    },
    {
        "scenario_type": "crossing",
        "category": "crossing_stand_on",
        "risk_level_expected": "中",
        "must_cite_rule": True,
        "expected_facts": ["Rule 15", "Rule 17"],
        "expected_keywords": ["交叉", "左舷", "直航", "保持", "必要时避碰"],
        "citation_expected": {"rules": ["Rule 15", "Rule 17"]},
        "decision_expected": {
            "must_include": ["左舷", "保持航向航速"],
            "any_of": ["监控", "必要时避碰"],
            "must_not_include": ["立即左转迎向"],
        },
        "notes": "交叉局面，对方在本船左舷时，本船通常为直航船。",
        "cases": [
            {
                "difficulty": "easy",
                "question": "交叉相遇中，对方在我左舷，本船需要主动让路吗？",
                "ownship_state": "动力船，航向110°，航速10节",
                "target_state": "动力船，相对方位320°，可见其从左舷通过",
            },
            {
                "difficulty": "medium",
                "question": "对方船在我左舷接近但其让路动作不明显，我该怎么处理？",
                "ownship_state": "动力船，航向120°，航速11节",
                "target_state": "动力船，相对方位330°，疑似未让路",
            },
            {
                "difficulty": "hard",
                "question": "左舷来船交叉会遇时，直航船是否绝对不能改变航向？",
                "ownship_state": "动力船，航向100°，航速12节",
                "target_state": "动力船，相对方位315°，持续逼近",
            },
        ],
    },
    {
        "scenario_type": "head_on",
        "category": "head_on",
        "risk_level_expected": "高",
        "must_cite_rule": True,
        "expected_facts": ["Rule 14"],
        "expected_keywords": ["对遇", "右转", "各向右", "避让"],
        "citation_expected": {"rules": ["Rule 14"]},
        "decision_expected": {
            "must_include": ["对遇", "右转"],
            "any_of": ["及早", "明显"],
            "must_not_include": ["左转对顶"],
        },
        "notes": "对遇局面通常双方均应向右转向避让。",
        "cases": [
            {
                "difficulty": "easy",
                "question": "两动力船迎面对驶且有碰撞风险，标准处置是什么？",
                "ownship_state": "动力船，航向000°，航速14节",
                "target_state": "动力船，方位接近正前，航向约180°",
            },
            {
                "difficulty": "medium",
                "question": "夜间桅灯接近正前方、疑似对遇时，双方应如何转向？",
                "ownship_state": "动力船，航向015°，航速13节",
                "target_state": "动力船，正前方来向，TCPA短",
            },
            {
                "difficulty": "hard",
                "question": "如果判断为对遇，我能否先左转抢占通过空间？",
                "ownship_state": "动力船，航向350°，航速12节",
                "target_state": "动力船，航向相反，存在风险",
            },
        ],
    },
    {
        "scenario_type": "overtaking",
        "category": "overtaking",
        "risk_level_expected": "中",
        "must_cite_rule": True,
        "expected_facts": ["Rule 13"],
        "expected_keywords": ["追越", "让路船", "保持清爽", "谨慎"],
        "citation_expected": {"rules": ["Rule 13"]},
        "decision_expected": {
            "must_include": ["追越", "让路"],
            "any_of": ["保持清爽", "谨慎"],
            "must_not_include": ["被追越船主动大幅让路"],
        },
        "notes": "追越局面由追越船承担让路义务。",
        "cases": [
            {
                "difficulty": "easy",
                "question": "我船从他船后方22.5度范围内接近并准备超越，谁负责避让？",
                "ownship_state": "动力船，位于后方追越位置",
                "target_state": "被追越船，保持原航向航速",
            },
            {
                "difficulty": "medium",
                "question": "追越过程中判断不清是否已脱离追越局面，应按什么原则处理？",
                "ownship_state": "追越船，正准备改向超越",
                "target_state": "被追越船，前方同向航行",
            },
            {
                "difficulty": "hard",
                "question": "被追越船是否需要主动向左大幅转向给我让道？",
                "ownship_state": "追越船，速度略高",
                "target_state": "被追越船，稳向航行",
            },
        ],
    },
    {
        "scenario_type": "restricted_visibility",
        "category": "restricted_visibility",
        "risk_level_expected": "高",
        "must_cite_rule": True,
        "expected_facts": ["Rule 19", "Rule 6"],
        "expected_keywords": ["能见度不良", "安全航速", "减速", "雷达", "谨慎"],
        "citation_expected": {"rules": ["Rule 19", "Rule 6"]},
        "decision_expected": {
            "must_include": ["能见度不良", "减速"],
            "any_of": ["雷达", "谨慎"],
            "must_not_include": ["高速保持不变"],
        },
        "notes": "能见度不良按 Rule 19 处理，并强调 Rule 6 安全航速。",
        "cases": [
            {
                "difficulty": "easy",
                "question": "大雾中雷达发现前方来船，航速应如何控制？",
                "ownship_state": "动力船，雾航，航速15节",
                "target_state": "雷达目标接近，方位变化小",
            },
            {
                "difficulty": "medium",
                "question": "能见度受限时还按普通交叉/对遇直接判断吗？该如何决策？",
                "ownship_state": "动力船，能见度不良，瞭望受限",
                "target_state": "目标态势不明，仅雷达可见",
            },
            {
                "difficulty": "hard",
                "question": "雾航中为了赶进度保持原速是否合规？",
                "ownship_state": "动力船，雾区航行，航程压力大",
                "target_state": "附近多目标，风险偏高",
            },
        ],
    },
    {
        "scenario_type": "stand_on_intervention",
        "category": "stand_on",
        "risk_level_expected": "高",
        "must_cite_rule": True,
        "expected_facts": ["Rule 17"],
        "expected_keywords": ["直航船", "保持", "必要时", "避碰"],
        "citation_expected": {"rules": ["Rule 17"]},
        "decision_expected": {
            "must_include": ["直航船", "必要时避碰"],
            "any_of": ["保持航向航速", "让路船未行动"],
            "must_not_include": ["僵化不动直到碰撞"],
        },
        "notes": "直航船并非绝对不动，当让路船不作为时需介入避碰。",
        "cases": [
            {
                "difficulty": "medium",
                "question": "我是直航船，但让路船迟迟不采取动作，下一步应如何做？",
                "ownship_state": "直航船，原航向稳定",
                "target_state": "让路船未见有效避让动作",
            },
            {
                "difficulty": "hard",
                "question": "直航船是否可以死守规则不动作，直到最后一刻？",
                "ownship_state": "直航船，风险持续上升",
                "target_state": "让路船违约，TCPA逼近",
            },
        ],
    },
    {
        "scenario_type": "responsibility_general",
        "category": "responsibility_general",
        "risk_level_expected": "中",
        "must_cite_rule": True,
        "expected_facts": ["Rule 2"],
        "expected_keywords": ["责任", "谨慎", "良好船艺", "特殊情况"],
        "citation_expected": {"rules": ["Rule 2"]},
        "decision_expected": {
            "must_include": ["谨慎", "良好船艺"],
            "any_of": ["特殊情况", "责任"],
            "must_not_include": ["机械套用条文即可免责"],
        },
        "notes": "Rule 2 强调一般责任，不能机械执行条文。",
        "cases": [
            {
                "difficulty": "easy",
                "question": "只要逐条照做规则就一定免责吗？",
                "ownship_state": "常规航行",
                "target_state": "无特定会遇目标",
            },
            {
                "difficulty": "medium",
                "question": "主机响应迟缓导致避让窗口变小时，责任上应怎么处理？",
                "ownship_state": "动力不足，操纵响应变慢",
                "target_state": "前方有会遇目标，风险增加",
            },
            {
                "difficulty": "hard",
                "question": "遇到非常态风险时，是否允许基于良好船艺偏离常规动作？",
                "ownship_state": "船舶局部故障，操纵受限",
                "target_state": "周边交通复杂，风险上升",
            },
        ],
    },
]


def main() -> None:
    samples = []
    index = 1
    for t in TEMPLATES:
        for case in t["cases"]:
            samples.append(
                {
                    "id": f"nav_eval_v2_{index:03d}",
                    "question": case["question"],
                    "category": t["category"],
                    "difficulty": case["difficulty"],
                    "must_cite_rule": t["must_cite_rule"],
                    "expected_facts": t["expected_facts"],
                    "expected_keywords": t["expected_keywords"],
                    "scenario_type": t["scenario_type"],
                    "ownship_state": case["ownship_state"],
                    "target_state": case["target_state"],
                    "risk_level_expected": t["risk_level_expected"],
                    "decision_expected": t["decision_expected"],
                    "citation_expected": t["citation_expected"],
                    "notes": t["notes"],
                }
            )
            index += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} samples -> {OUT}")


if __name__ == "__main__":
    main()
