from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings
from graph.neo4j_client import Neo4jClient

SUPPORTED_EXTS = {".pdf", ".md", ".txt"}

def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def load_documents(paths: Iterable[Path]):
    docs = []
    for p in paths:
        ext = p.suffix.lower()
        if ext not in SUPPORTED_EXTS:
            continue
        if ext == ".pdf":
            loader = PyPDFLoader(str(p))
            docs.extend(loader.load())
        else:
            loader = TextLoader(str(p), encoding="utf-8")
            docs.extend(loader.load())
    return docs

@dataclass
class Ingestor:
    chroma_dir: str

    @classmethod
    def from_env(cls) -> "Ingestor":
        s = get_settings()
        return cls(chroma_dir=s.chroma_dir)

    def ingest(self, input_path: Path, max_chunks: int = 80) -> dict:
        s = get_settings()
        if not s.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required. Set it in .env.")

        input_path = input_path.resolve()
        if input_path.is_dir():
            files = [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
        else:
            files = [input_path]

        raw_docs = load_documents(files)
        splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
        docs = splitter.split_documents(raw_docs)

        # Cap for demo simplicity
        docs = docs[:max_chunks]

        emb = OpenAIEmbeddings(api_key=s.openai_api_key)
        vs = Chroma(persist_directory=self.chroma_dir, embedding_function=emb)

        # Neo4j
        neo = Neo4jClient.from_env()
        neo.ensure_schema()

        ingested = 0
        for d in docs:
            doc_source = (d.metadata or {}).get("source") or "unknown"
            title = Path(str(doc_source)).name
            doc_id = hashlib.sha1(str(doc_source).encode("utf-8")).hexdigest()[:16]

            chunk_id = str(uuid.uuid4())
            chunk_text = d.page_content.strip()
            sha1 = _sha1(chunk_text)

            # Vector store metadata (used later for citations)
            meta = {
                "doc_id": doc_id,
                "title": title,
                "source": str(doc_source),
                "chunk_id": chunk_id,
                "sha1": sha1,
            }
            vs.add_texts([chunk_text], metadatas=[meta])

            # Graph upsert
            neo.run(
                """
                MERGE (doc:Document {id: $doc_id})
                ON CREATE SET doc.title=$title, doc.source=$source, doc.created_at=$created_at
                MERGE (c:Chunk {id: $chunk_id})
                SET c.doc_id=$doc_id, c.text=$text, c.sha1=$sha1
                MERGE (doc)-[:HAS_CHUNK]->(c)
                """,
                {
                    "doc_id": doc_id,
                    "title": title,
                    "source": str(doc_source),
                    "created_at": __import__("datetime").datetime.utcnow().isoformat(),
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "sha1": sha1,
                },
            )

            ingested += 1

        vs.persist()
        neo.close()

        return {"files": [str(f) for f in files], "chunks_indexed": ingested, "chroma_dir": self.chroma_dir}
