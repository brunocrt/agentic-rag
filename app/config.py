from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    # OpenAI
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Neo4j
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "neo4j_password")

    # Vector DB
    chroma_dir: str = os.getenv("CHROMA_DIR", "data/processed/chroma")

    # mem0 (optional)
    mem0_api_key: str = os.getenv("MEM0_API_KEY", "")
    mem0_org_id: str = os.getenv("MEM0_ORG_ID", "")
    mem0_project_id: str = os.getenv("MEM0_PROJECT_ID", "")
    mem0_app_id: str = os.getenv("MEM0_APP_ID", "agentic-rag-kg")

    # App
    default_user_id: str = os.getenv("APP_USER_ID", "demo_user")

def get_settings() -> Settings:
    s = Settings()
    if not s.openai_api_key:
        # Do not crash at import time; CLI commands will validate.
        pass
    return s
