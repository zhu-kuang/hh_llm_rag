from typing import List, Set
import os
import re

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

import config
from chat_history_store import get_history
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.rerank import rerank_docs
from retrieval.vector_store import VectorStoreService


class NavRAGService:
    def __init__(self) -> None:
        api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing DASHSCOPE_API_KEY (or OPENAI_API_KEY).")

        self.vs = VectorStoreService()
        self.hybrid_retriever = HybridRetriever(self.vs)
        self.llm = ChatOpenAI(
            model=config.CHAT_MODEL_NAME,
            base_url=config.OPENAI_BASE_URL,
            api_key=api_key,
            extra_body={"enable_thinking": config.ENABLE_THINKING},
            streaming=True,
        )
        self.rag_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是航海避碰与航行规则助手。你必须仅基于已提供参考资料回答，"
                    "禁止扩展参考资料之外的事实。"
                    "请严格按照以下结构输出：\n"
                    "【会遇判断】...\n"
                    "【风险等级】低/中/高\n"
                    "【建议动作】1)... 2)...\n"
                    "【依据规则】Rule X, Rule Y\n"
                    "【依据页码】pX, pY\n"
                    "【不确定性】...\n"
                    "若证据不足，必须输出：\n"
                    "【会遇判断】信息不足\n"
                    "【风险等级】高\n"
                    "【建议动作】请补充关键信息（相对方位、距离、能见度、两船态势）后再决策。\n"
                    "【依据规则】无\n"
                    "【依据页码】无\n"
                    "【不确定性】当前检索证据不足，无法给出可靠操作建议。",
                ),
                ("system", "参考资料:\n{context}"),
                MessagesPlaceholder("history"),
                ("user", "问题: {input}"),
            ]
        )
        self.base_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是航海避碰与航行规则助手。请基于你的通用知识回答，"
                    "并优先给出清晰、可执行建议。若不确定请明确说明。",
                ),
                MessagesPlaceholder("history"),
                ("user", "问题: {input}"),
            ]
        )

        self.rag_chain = self._build_rag_chain()
        self.base_chain = self._build_base_chain()

        # 兼容旧版调用：st.session_state["rag"].chain.stream(...)
        self.chain = self.rag_chain
        self._rule_pattern = re.compile(r"\bRule\s*(\d+[A-Za-z]?)\b", re.IGNORECASE)
        self._page_pattern = re.compile(r"(?:第\s*(\d+)\s*页|[Pp]age\s*(\d+)|\bp\s*(\d+)\b)")

    @staticmethod
    def _format_docs(docs: List[Document]) -> str:
        if not docs:
            return "未检索到有效参考资料。"
        rows = []
        for d in docs:
            rows.append(
                "\n".join(
                    [
                        f"[source] {d.metadata.get('source')}",
                        f"[page] {d.metadata.get('page')}",
                        f"[rule_ids] {d.metadata.get('rule_ids', '')}",
                        f"[content] {d.page_content}",
                    ]
                )
            )
        return "\n\n---\n\n".join(rows)

    @staticmethod
    def _required_sections_present(answer: str) -> bool:
        required = [
            "【会遇判断】",
            "【风险等级】",
            "【建议动作】",
            "【依据规则】",
            "【依据页码】",
            "【不确定性】",
        ]
        return all(tag in answer for tag in required)

    @staticmethod
    def _normalize_rule_id(raw: str) -> str:
        return raw.strip().upper().replace("RULE", "").strip()

    def _extract_cited_rules(self, answer: str) -> Set[str]:
        return {self._normalize_rule_id(m.group(1)) for m in self._rule_pattern.finditer(answer)}

    def _extract_cited_pages(self, answer: str) -> Set[int]:
        pages: Set[int] = set()
        for m in self._page_pattern.finditer(answer):
            for g in m.groups():
                if not g:
                    continue
                try:
                    pages.add(int(g))
                except ValueError:
                    continue
        return pages

    def _collect_doc_rules(self, docs: List[Document]) -> Set[str]:
        rule_ids: Set[str] = set()
        for d in docs:
            raw = str(d.metadata.get("rule_ids", "")).strip()
            if not raw:
                continue
            for item in raw.split(","):
                token = self._normalize_rule_id(item)
                if token:
                    rule_ids.add(token)
        return rule_ids

    @staticmethod
    def _collect_doc_pages(docs: List[Document]) -> Set[int]:
        pages: Set[int] = set()
        for d in docs:
            p = d.metadata.get("page")
            try:
                if p is not None:
                    pages.add(int(p))
            except (TypeError, ValueError):
                continue
        return pages

    def _build_evidence_brief(self, docs: List[Document]) -> str:
        doc_rules = sorted(self._collect_doc_rules(docs))
        doc_pages = sorted(self._collect_doc_pages(docs))
        rules_text = ", ".join([f"Rule {x}" for x in doc_rules[:6]]) if doc_rules else "无"
        pages_text = ", ".join([f"p{x}" for x in doc_pages[:6]]) if doc_pages else "无"
        return f"可用证据规则: {rules_text}; 可用页码: {pages_text}"

    def _insufficient_evidence_response(self, reason: str, docs: List[Document]) -> str:
        evidence = self._build_evidence_brief(docs)
        return (
            "【会遇判断】信息不足\n"
            "【风险等级】高\n"
            "【建议动作】请补充关键信息（相对方位、距离、能见度、两船态势）后再决策。\n"
            "【依据规则】无\n"
            "【依据页码】无\n"
            f"【不确定性】{reason}。{evidence}"
        )

    def _enforce_rag_answer(self, answer: str, docs: List[Document]) -> str:
        if not docs:
            return self._insufficient_evidence_response("未检索到有效参考资料", docs)

        if not self._required_sections_present(answer):
            return self._insufficient_evidence_response("模型输出未满足结构化决策格式", docs)

        cited_rules = self._extract_cited_rules(answer)
        cited_pages = self._extract_cited_pages(answer)
        doc_rules = self._collect_doc_rules(docs)
        doc_pages = self._collect_doc_pages(docs)

        if not cited_rules and not cited_pages:
            return self._insufficient_evidence_response("模型未给出可核验引用", docs)

        if cited_rules and doc_rules and not (cited_rules & doc_rules):
            return self._insufficient_evidence_response("规则引用与检索证据不一致", docs)

        if cited_pages and doc_pages and not (cited_pages & doc_pages):
            return self._insufficient_evidence_response("页码引用与检索证据不一致", docs)

        return answer

    def _retrieve_and_rerank(self, payload: dict) -> List[Document]:
        query = payload["input"]
        # 原版召回逻辑保留，便于回退：
        # recalled = self.vs.recall(query, top_k=config.RECALL_TOP_K)
        recalled = self.hybrid_retriever.recall(
            query,
            vector_k=config.RECALL_TOP_K,
            bm25_k=config.BM25_TOP_K,
            fusion_k=config.FUSION_TOP_K,
        )
        return rerank_docs(query, recalled, top_k=config.RERANK_TOP_K)

    def retrieve_context_docs(self, query: str) -> List[Document]:
        recalled = self.hybrid_retriever.recall(
            query,
            vector_k=config.RECALL_TOP_K,
            bm25_k=config.BM25_TOP_K,
            fusion_k=config.FUSION_TOP_K,
        )
        return rerank_docs(query, recalled, top_k=config.RERANK_TOP_K)

    def _build_rag_chain(self):
        rag_chain = (
            {
                "input": RunnablePassthrough(),
                "context": RunnableLambda(self._retrieve_and_rerank)
                | RunnableLambda(self._format_docs),
            }
            | RunnableLambda(
                lambda x: {
                    "input": x["input"]["input"],
                    "history": x["input"]["history"],
                    "context": x["context"],
                }
            )
            | self.rag_prompt
            | self.llm
            | StrOutputParser()
        )

        return RunnableWithMessageHistory(
            rag_chain,
            get_history,
            input_message_key="input",
            history_messages_key="history",
        )

    def _build_base_chain(self):
        base_chain = (
            {
                "input": RunnablePassthrough(),
            }
            | RunnableLambda(
                lambda x: {
                    "input": x["input"]["input"],
                    "history": x["input"]["history"],
                }
            )
            | self.base_prompt
            | self.llm
            | StrOutputParser()
        )

        return RunnableWithMessageHistory(
            base_chain,
            get_history,
            input_message_key="input",
            history_messages_key="history",
        )

    def compare_answers(self, question: str, base_cfg: dict, rag_cfg: dict) -> dict:
        base_answer = self.base_chain.invoke({"input": question}, base_cfg)
        rag_answer_raw = self.rag_chain.invoke({"input": question}, rag_cfg)
        try:
            rag_docs = self.retrieve_context_docs(question)
            rag_answer = self._enforce_rag_answer(rag_answer_raw, rag_docs)
        except Exception:
            rag_answer = rag_answer_raw
        return {
            "base_answer": base_answer,
            "rag_answer": rag_answer,
        }

    def answer_question(self, question: str, cfg: dict, channel: str = "rag") -> str:
        ch = channel.lower()
        if ch == "base":
            return self.base_chain.invoke({"input": question}, cfg)

        rag_answer_raw = self.rag_chain.invoke({"input": question}, cfg)
        try:
            rag_docs = self.retrieve_context_docs(question)
            return self._enforce_rag_answer(rag_answer_raw, rag_docs)
        except Exception:
            return rag_answer_raw

