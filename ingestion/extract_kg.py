from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.llm import get_chat_llm
from graph.neo4j_client import Neo4jClient

EntityType = Literal["System", "Vendor", "Capability", "Risk", "Decision", "Person", "Other"]

class Relation(BaseModel):
    source: str = Field(..., description="source entity name")
    target: str = Field(..., description="target entity name")
    relation: str = Field(..., description="relationship label, short, e.g., USES, IMPACTS, AFFECTS")

class KGExtraction(BaseModel):
    entities: list[dict] = Field(default_factory=list, description="list of {name, type}")
    relations: list[Relation] = Field(default_factory=list, description="optional relations between entities")

def normalize_rel(rel: str) -> str:
    rel = re.sub(r"[^A-Za-z0-9_]", "_", rel.strip().upper())
    rel = re.sub(r"_+", "_", rel)
    return rel[:32] if rel else "RELATED_TO"

@dataclass
class KGBuilder:
    neo: Neo4jClient

    def extract_and_write_for_chunks(self, chunk_ids: list[str], max_chunks: int = 40) -> dict:
        # Pull chunk texts from Neo4j (already stored at ingest)
        rows = self.neo.run(
            """
            MATCH (c:Chunk) WHERE c.id IN $ids
            RETURN c.id as chunk_id, c.text as text
            """,
            {"ids": chunk_ids[:max_chunks]},
        )
        parser = PydanticOutputParser(pydantic_object=KGExtraction)
        llm = get_chat_llm(temperature=0.1)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You extract a small, useful knowledge graph from text. "
             "Return entities and relations. Be conservative and avoid hallucinations."),
            ("user",
             "Text:\n{chunk_text}\n\n{format_instructions}")
        ]).partial(format_instructions=parser.get_format_instructions())

        written_entities = 0
        written_mentions = 0
        written_relations = 0

        for r in rows:
            chunk_id = r["chunk_id"]
            chunk_text = (r["text"] or "")[:6000]

            try:
                msg = prompt.format_messages(chunk_text=chunk_text)
                out = llm.invoke(msg)
                kg: KGExtraction = parser.parse(out.content)
            except Exception:
                continue

            # Write entities + mention edges + optional relations
            for e in kg.entities[:30]:
                name = (e.get("name") or "").strip()
                etype = (e.get("type") or "Other").strip()
                if not name:
                    continue
                self.neo.run(
                    """
                    MERGE (e:Entity {name: $name, type: $type})
                    RETURN e
                    """,
                    {"name": name, "type": etype},
                )
                written_entities += 1
                self.neo.run(
                    """
                    MATCH (c:Chunk {id: $chunk_id})
                    MATCH (e:Entity {name: $name, type: $type})
                    MERGE (c)-[:MENTIONS]->(e)
                    MERGE (e)-[:EVIDENCED_BY]->(c)
                    """,
                    {"chunk_id": chunk_id, "name": name, "type": etype},
                )
                written_mentions += 1

            for rel in kg.relations[:40]:
                src = rel.source.strip()
                tgt = rel.target.strip()
                lbl = normalize_rel(rel.relation or "RELATED_TO")
                if not src or not tgt:
                    continue
                # Ensure nodes exist (type unknown -> Other)
                self.neo.run("MERGE (a:Entity {name:$n, type:'Other'})", {"n": src})
                self.neo.run("MERGE (b:Entity {name:$n, type:'Other'})", {"n": tgt})
                self.neo.run(
                    f"""
                    MATCH (a:Entity {{name:$src}})
                    MATCH (b:Entity {{name:$tgt}})
                    MERGE (a)-[r:RELATED_TO {{label:$lbl}}]->(b)
                    ON CREATE SET r.created_at=$created_at
                    """,
                    {"src": src, "tgt": tgt, "lbl": lbl, "created_at": __import__("datetime").datetime.utcnow().isoformat()},
                )
                written_relations += 1

        return {
            "chunks_processed": len(rows),
            "entities_written": written_entities,
            "mentions_written": written_mentions,
            "relations_written": written_relations,
        }
