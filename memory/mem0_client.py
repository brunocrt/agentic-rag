from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings

@dataclass
class MemoryStore:
    """Agentic memory layer adapter.

    If mem0 is configured, uses mem0 (remote). Otherwise falls back to a local JSONL store.
    """
    mode: str
    local_dir: Path

    def __post_init__(self):
        self.local_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "MemoryStore":
        s = get_settings()
        local_dir = Path("data/processed/local_memory")
        if s.mem0_api_key and s.mem0_org_id and s.mem0_project_id:
            return cls(mode="mem0", local_dir=local_dir)
        return cls(mode="local", local_dir=local_dir)

    def _local_path(self, user_id: str) -> Path:
        return self.local_dir / f"{user_id}.jsonl"

    def save_memory(self, user_id: str, text: str, tags: list[str] | None = None) -> dict[str, Any]:
        tags = tags or []
        if self.mode == "mem0":
            return self._mem0_add(user_id=user_id, text=text, tags=tags)
        rec = {"user_id": user_id, "text": text, "tags": tags}
        with self._local_path(user_id).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"status": "ok", "mode": "local", "saved": rec}

    def search_memory(self, user_id: str, query: str, limit: int = 5) -> dict[str, Any]:
        if self.mode == "mem0":
            return self._mem0_search(user_id=user_id, query=query, limit=limit)

        path = self._local_path(user_id)
        if not path.exists():
            return {"status": "ok", "mode": "local", "results": []}

        results = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            text = rec.get("text", "")
            if query.lower() in text.lower():
                results.append(rec)
        return {"status": "ok", "mode": "local", "results": results[:limit]}

    # --- mem0 integration ---
    def _mem0_client(self):
        from mem0 import MemoryClient  # mem0ai package provides `mem0`
        s = get_settings()
        return MemoryClient(
            api_key=s.mem0_api_key,
            org_id=s.mem0_org_id,
            project_id=s.mem0_project_id,
        )

    def _mem0_add(self, user_id: str, text: str, tags: list[str]) -> dict[str, Any]:
        client = self._mem0_client()
        messages = [{"role": "user", "content": text}]
        # mem0 expects a user_id in many setups; we store it in metadata-compatible fields.
        resp = client.add_memories(messages=messages, user_id=user_id, metadata={"tags": tags})
        return {"status": "ok", "mode": "mem0", "response": resp}

    def _mem0_search(self, user_id: str, query: str, limit: int) -> dict[str, Any]:
        client = self._mem0_client()
        resp = client.search_memories(query=query, user_id=user_id, limit=limit)
        return {"status": "ok", "mode": "mem0", "response": resp}
