from typing import List

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document

import config


class VectorStoreService:
    def __init__(self) -> None:
        self.embedding = DashScopeEmbeddings(model=config.EMBEDDING_MODEL_NAME)
        self.store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self.embedding,
            persist_directory=str(config.INDEX_DIR),
        )

    def reset_and_add(self, docs: List[Document]) -> None:
        # 保守策略：重建索引时按 collection 清空，避免脏数据堆积
        self.store.delete_collection()
        self.store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self.embedding,
            persist_directory=str(config.INDEX_DIR),
        )
        self.store.add_documents(docs)

    def recall(self, query: str, top_k: int | None = None) -> List[Document]:
        k = top_k or config.RECALL_TOP_K
        return self.store.similarity_search(query, k=k)

    def as_retriever(self):
        return self.store.as_retriever(search_kwargs={"k": config.RECALL_TOP_K})
