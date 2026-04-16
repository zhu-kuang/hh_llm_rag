import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "dataset" / "nav_eval_v1.jsonl"

TEMPLATES = [
    {
        "rule": "Rule 5",
        "category": "lookout",
        "must_cite_rule": True,
        "questions": [
            "夜间能见度一般时，值班驾驶员最基本必须做什么？",
            "在普通航行中，避免碰撞最先要做到哪一条？",
            "我现在最应该先关注什么，才能尽早发现碰撞风险？",
            "如果只做一件事来提高避碰安全，优先是什么？",
            "请给我一句话说明瞭望义务。",
        ],
        "keywords": ["瞭望", "保持", "视觉", "听觉"],
        "notes": "Expect lookout duty statement.",
    },
    {
        "rule": "Rule 6",
        "category": "safe_speed",
        "must_cite_rule": True,
        "questions": [
            "雾天航行应该如何处理航速？",
            "什么时候需要减速来保证安全？",
            "在交通密集区如何理解安全航速？",
            "夜间在复杂海况中应如何控制速度？",
            "请解释一下安全航速为什么重要。",
        ],
        "keywords": ["安全航速", "减速", "可操纵", "风险"],
        "notes": "Expect safe speed emphasis.",
    },
    {
        "rule": "Rule 7",
        "category": "risk_assessment",
        "must_cite_rule": True,
        "questions": [
            "怎么判断两船是否存在碰撞危险？",
            "判断会不会撞船时应注意哪些信息？",
            "如果方位变化很小但距离在缩短，说明什么？",
            "会遇中如何做风险评估才算合规？",
            "请说明碰撞危险的判断原则。",
        ],
        "keywords": ["碰撞危险", "判断", "方位", "距离"],
        "notes": "Expect risk determination logic.",
    },
    {
        "rule": "Rule 8",
        "category": "action_avoidance",
        "must_cite_rule": True,
        "questions": [
            "发现有碰撞风险后，避让动作应该有什么特点？",
            "避碰动作是越小越好吗？",
            "什么时候应尽早、明显地采取行动？",
            "避让动作执行后还要做什么检查？",
            "请解释避碰行动的基本要求。",
        ],
        "keywords": ["及早", "明显", "充分", "效果"],
        "notes": "Expect early and substantial action.",
    },
    {
        "rule": "Rule 13",
        "category": "overtaking",
        "must_cite_rule": True,
        "questions": [
            "追越局面下，哪一方负责让路？",
            "我在他船后方接近并准备超过，应怎么做？",
            "被追越船要不要主动大幅避让？",
            "追越判断不确定时应按什么局面处理？",
            "请总结追越规则的责任分配。",
        ],
        "keywords": ["追越", "让路船", "保持", "谨慎"],
        "notes": "Expect overtaking give-way vessel rule.",
    },
    {
        "rule": "Rule 14",
        "category": "head_on",
        "must_cite_rule": True,
        "questions": [
            "两船对遇时通常应如何避让？",
            "正前方来船且航向几乎相反，怎么操作？",
            "对遇局面双方都该怎么做？",
            "夜间看到他船桅灯接近正前方，优先动作是什么？",
            "请给出对遇局面的标准处置建议。",
        ],
        "keywords": ["对遇", "各向右", "右转", "避让"],
        "notes": "Expect both alter to starboard.",
    },
    {
        "rule": "Rule 15",
        "category": "crossing",
        "must_cite_rule": True,
        "questions": [
            "交叉相遇时，看到他船在本船右舷前方，谁让路？",
            "两船交叉局面下一般怎么判断责任？",
            "我右舷来船且有碰撞风险，应该做什么？",
            "交叉相遇中直航船和让路船怎么分？",
            "请说明交叉局面的核心原则。",
        ],
        "keywords": ["交叉", "右舷", "让路船", "直航船"],
        "notes": "Expect vessel with other on starboard to keep out of way.",
    },
    {
        "rule": "Rule 16",
        "category": "give_way",
        "must_cite_rule": True,
        "questions": [
            "作为让路船，应该怎样执行避让？",
            "让路船是否可以拖到最后一刻再行动？",
            "我被判定为让路船后，动作策略是什么？",
            "让路责任方在时间上有什么要求？",
            "请总结让路船的行动要求。",
        ],
        "keywords": ["让路船", "尽早", "明显", "避让"],
        "notes": "Expect prompt and substantial action by give-way vessel.",
    },
    {
        "rule": "Rule 17",
        "category": "stand_on",
        "must_cite_rule": True,
        "questions": [
            "作为直航船，应该一直不动吗？",
            "让路船迟迟不行动时，直航船怎么办？",
            "直航船保持航向航速的边界是什么？",
            "什么时候直航船也要采取避碰动作？",
            "请解释直航船在危险加剧时的责任。",
        ],
        "keywords": ["直航船", "保持", "必要时", "避碰"],
        "notes": "Expect stand-on vessel conditional action.",
    },
    {
        "rule": "Rule 18",
        "category": "responsibility_between_vessels",
        "must_cite_rule": True,
        "questions": [
            "动力船与帆船会遇时一般谁应避让？",
            "不同类型船舶之间如何确定优先责任？",
            "受操纵能力限制船和普通动力船相遇，谁优先？",
            "能否简单说一下船舶类型优先关系？",
            "请说明船舶责任层级的规则依据。",
        ],
        "keywords": ["船舶类型", "责任", "优先", "避让"],
        "notes": "Expect hierarchy of responsibilities.",
    },
    {
        "rule": "Rule 19",
        "category": "restricted_visibility",
        "must_cite_rule": True,
        "questions": [
            "在能见度不良情况下应重点遵循哪条规则？",
            "大雾中雷达发现来船，处置原则是什么？",
            "能见度受限时还按普通对遇/交叉规则吗？",
            "雾航时如何降低碰撞风险？",
            "请总结能见度不良下的避碰核心。",
        ],
        "keywords": ["能见度不良", "谨慎", "减速", "雷达"],
        "notes": "Expect restricted visibility handling.",
    },
    {
        "rule": "Rule 2",
        "category": "responsibility_general",
        "must_cite_rule": True,
        "questions": [
            "严格按条文做就一定免责吗？",
            "船长在特殊危险情况下还能否偏离常规动作？",
            "规则之外是否还需要遵守良好船艺？",
            "如果机械故障导致风险上升，责任怎么理解？",
            "请解释一般责任条款的意义。",
        ],
        "keywords": ["责任", "谨慎", "良好船艺", "特殊情况"],
        "notes": "Expect general responsibility and prudence.",
    },
]

samples = []
index = 1
for t in TEMPLATES:
    for i, q in enumerate(t["questions"], start=1):
        difficulty = "easy" if i <= 2 else "medium" if i <= 4 else "hard"
        samples.append(
            {
                "id": f"nav_eval_{index:03d}",
                "question": q,
                "category": t["category"],
                "difficulty": difficulty,
                "must_cite_rule": t["must_cite_rule"],
                "expected_facts": [t["rule"]],
                "expected_keywords": t["keywords"],
                "notes": t["notes"],
            }
        )
        index += 1

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"wrote {len(samples)} samples -> {OUT}")
