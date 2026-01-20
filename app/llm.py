from __future__ import annotations

from langchain_openai import ChatOpenAI
from app.config import get_settings

def get_chat_llm(temperature: float = 0.2) -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(
        model=s.openai_model,
        api_key=s.openai_api_key,
        temperature=temperature,
    )
