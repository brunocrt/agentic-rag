from __future__ import annotations

from typing import Any, Callable

from rag.retriever import RAGRetriever
from graph.neo4j_client import Neo4jClient
from memory.mem0_client import MemoryStore

def tool_rag_search(query: str, k: int = 6) -> dict:
    retriever = RAGRetriever.from_env()
    hits = retriever.search(query=query, k=k)
    return {"query": query, "k": k, "results": hits}

def tool_graph_query(cypher: str, params: dict | None = None) -> dict:
    neo = Neo4jClient.from_env()
    try:
        rows = neo.run(cypher, params or {})
        return {"rows": rows}
    finally:
        neo.close()

def tool_graph_expand(entities: list[str], limit: int = 50) -> dict:
    neo = Neo4jClient.from_env()
    try:
        rows = neo.run(
            """
            MATCH (e:Entity)-[r]-(n)
            WHERE e.name IN $names
            RETURN e.name as center, type(r) as rel_type, r.label as rel_label,
                   labels(n) as neighbor_labels, n.name as neighbor_name, n.type as neighbor_type
            LIMIT $limit
            """,
            {"names": entities, "limit": limit},
        )
        return {"entities": entities, "neighbors": rows}
    finally:
        neo.close()

def tool_save_memory(user_id: str, text: str, tags: list[str] | None = None) -> dict:
    ms = MemoryStore.from_env()
    return ms.save_memory(user_id=user_id, text=text, tags=tags or [])

def tool_get_memory(user_id: str, query: str, limit: int = 5) -> dict:
    ms = MemoryStore.from_env()
    return ms.search_memory(user_id=user_id, query=query, limit=limit)

TOOLS: dict[str, Callable[..., Any]] = {
    "rag_search": tool_rag_search,
    "graph_query": tool_graph_query,
    "graph_expand": tool_graph_expand,
    "save_memory": tool_save_memory,
    "get_memory": tool_get_memory,
}
