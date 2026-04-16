import streamlit as st
import sys
from pathlib import Path
from typing import Dict

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import config
from rag_service import NavRAGService


STRUCTURED_TAGS = [
    "【会遇判断】",
    "【风险等级】",
    "【建议动作】",
    "【依据规则】",
    "【依据页码】",
    "【不确定性】",
]


def parse_structured_answer(text: str) -> Dict[str, str]:
    data: Dict[str, str] = {}
    if not text:
        return data

    starts = []
    for tag in STRUCTURED_TAGS:
        idx = text.find(tag)
        if idx >= 0:
            starts.append((idx, tag))
    starts.sort(key=lambda x: x[0])

    if len(starts) < 3:
        return {}

    for i, (start, tag) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        value = text[start + len(tag) : end].strip()
        data[tag] = value
    return data


def render_structured_answer(text: str) -> None:
    parsed = parse_structured_answer(text)
    if not parsed:
        st.write(text)
        return

    st.markdown("##### 决策卡片")
    st.markdown(f"**会遇判断**：{parsed.get('【会遇判断】', '无')}")
    st.markdown(f"**风险等级**：{parsed.get('【风险等级】', '无')}")
    st.markdown(f"**建议动作**：{parsed.get('【建议动作】', '无')}")
    st.markdown(f"**依据规则**：{parsed.get('【依据规则】', '无')}")
    st.markdown(f"**依据页码**：{parsed.get('【依据页码】', '无')}")
    st.markdown(f"**不确定性**：{parsed.get('【不确定性】', '无')}")

st.set_page_config(page_title="Nav RAG Assistant", layout="wide")
st.title("航海规则智能问答")
st.caption("基于 USCG Navigation Rules / COLREGs 的对比问答原型（基座直答 vs RAG）")

with st.sidebar:
    st.markdown("### 显示选项")
    show_evidence_panel = st.checkbox("显示 RAG 检索证据", value=True)

if "rag" not in st.session_state:
    st.session_state["rag"] = NavRAGService()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "你好，我会对同一个问题给出两份答案：基座模型直答 + RAG增强回答。",
        }
    ]

for m in st.session_state["messages"]:
    st.chat_message(m["role"]).write(m["content"])

prompt = st.chat_input("输入你的航海问题，例如：两船交叉相遇，谁让路？")
if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})

    # 原版单通道（仅RAG）逻辑保留，便于快速回退：
    # cfg = {"configurable": {"session_id": config.SESSION_ID}}
    # stream = st.session_state["rag"].chain.stream({"input": prompt}, cfg)
    # chunks = []
    # def capture(gen):
    #     for part in gen:
    #         chunks.append(part)
    #         yield part
    # st.chat_message("assistant").write_stream(capture(stream))
    # st.session_state["messages"].append({"role": "assistant", "content": "".join(chunks)})

    base_cfg = {"configurable": {"session_id": f"{config.SESSION_ID}_base"}}
    rag_cfg = {"configurable": {"session_id": f"{config.SESSION_ID}_rag"}}

    try:
        with st.spinner("正在生成两路答案（基座 + RAG）..."):
            result = st.session_state["rag"].compare_answers(prompt, base_cfg=base_cfg, rag_cfg=rag_cfg)

        compare_text = (
            "【基座模型直答】\n"
            f"{result['base_answer']}\n\n"
            "【RAG增强回答】\n"
            f"{result['rag_answer']}"
        )

        with st.chat_message("assistant"):
            st.markdown("#### 基座模型直答")
            st.write(result["base_answer"])
            st.markdown("---")
            st.markdown("#### RAG增强回答")
            render_structured_answer(result["rag_answer"])
            if show_evidence_panel:
                try:
                    docs = st.session_state["rag"].retrieve_context_docs(prompt)
                    with st.expander("RAG 检索证据（Top）", expanded=False):
                        if not docs:
                            st.write("未检索到可用证据。")
                        for i, d in enumerate(docs, start=1):
                            st.markdown(
                                f"**#{i}** | source={d.metadata.get('source')} | "
                                f"page={d.metadata.get('page')} | "
                                f"rule_ids={d.metadata.get('rule_ids', '')}"
                            )
                            st.write(d.page_content[:260] + ("..." if len(d.page_content) > 260 else ""))
                except Exception as evidence_err:
                    st.caption(f"证据展示失败：{evidence_err}")

        st.session_state["messages"].append({"role": "assistant", "content": compare_text})
    except Exception as e:
        msg = str(e)
        extra_tips = []
        if any(k in msg for k in ("Connection error", "ConnectError", "SSL", "ReadTimeout")):
            extra_tips.append("检测到网络连接异常，请检查 VPN/代理设置后重试。")
            extra_tips.append("可先执行连通性测试命令，确认 DashScope 接口可访问。")
        if "Missing DASHSCOPE_API_KEY" in msg:
            extra_tips.append("当前终端未检测到 `DASHSCOPE_API_KEY`，请先设置后重启应用。")

        err = (
            f"模型调用失败：{e}\n\n"
            f"当前模型：`{config.CHAT_MODEL_NAME}`。\n"
            "请确认已设置 `DASHSCOPE_API_KEY`，并尝试 `NAV_CHAT_MODEL=qwen-flash` 或 `qwen-plus` 后重启应用。"
        )
        if extra_tips:
            err += "\n\n排查建议：\n" + "\n".join([f"- {t}" for t in extra_tips])
        st.chat_message("assistant").error(err)
        st.session_state["messages"].append({"role": "assistant", "content": err})
