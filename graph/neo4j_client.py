from __future__ import annotations

from dataclasses import dataclass
from neo4j import GraphDatabase
from app.config import get_settings

@dataclass
class Neo4jClient:
    uri: str
    user: str
    password: str

    def __post_init__(self):
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    @classmethod
    def from_env(cls) -> "Neo4jClient":
        s = get_settings()
        return cls(s.neo4j_uri, s.neo4j_user, s.neo4j_password)

    def close(self):
        self._driver.close()

    def run(self, cypher: str, params: dict | None = None) -> list[dict]:
        params = params or {}
        with self._driver.session() as session:
            result = session.run(cypher, params)
            return [r.data() for r in result]

    def ensure_schema(self):
        # Constraints help keep the graph clean.
        stmts = [
            "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT entity_name_type IF NOT EXISTS FOR (e:Entity) REQUIRE (e.name, e.type) IS UNIQUE",
        ]
        for s in stmts:
            self.run(s)
