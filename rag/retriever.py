from __future__ import annotations

from dataclasses import dataclass
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from app.config import get_settings

@dataclass
class RAGRetriever:
    persist_dir: str

    @classmethod
    def from_env(cls) -> "RAGRetriever":
        s = get_settings()
        return cls(persist_dir=s.chroma_dir)

    def _vs(self) -> Chroma:
        s = get_settings()
        emb = OpenAIEmbeddings(api_key=s.openai_api_key)
        return Chroma(persist_directory=self.persist_dir, embedding_function=emb)

    def search(self, query: str, k: int = 6) -> list[dict]:
        vs = self._vs()
        docs = vs.similarity_search(query, k=k)
        out = []
        for d in docs:
            out.append({
                "text": d.page_content,
                "metadata": dict(d.metadata or {}),
            })
        return out
