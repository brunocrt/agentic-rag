from __future__ import annotations

from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor

from app.llm import get_chat_llm
from agents.tools import tool_rag_search, tool_graph_query, tool_graph_expand, tool_get_memory, tool_save_memory

@tool
def rag_search(query: str, k: int = 6) -> dict:
    """Search the vector DB and return the most relevant text chunks."""
    return tool_rag_search(query=query, k=k)

@tool
def graph_query(cypher: str, params: dict | None = None) -> dict:
    """Run a Cypher query against Neo4j."""
    return tool_graph_query(cypher=cypher, params=params or {})

@tool
def graph_expand(entities: list[str], limit: int = 50) -> dict:
    """Expand a local neighborhood around entity names in the graph."""
    return tool_graph_expand(entities=entities, limit=limit)

@tool
def get_memory(user_id: str, query: str, limit: int = 5) -> dict:
    """Retrieve durable user/org memory."""
    return tool_get_memory(user_id=user_id, query=query, limit=limit)

@tool
def save_memory(user_id: str, text: str, tags: list[str] | None = None) -> dict:
    """Save durable memory (preference/fact) for later personalization."""
    return tool_save_memory(user_id=user_id, text=text, tags=tags or [])

def run_langchain_agent(question: str, user_id: str) -> str:
    llm = get_chat_llm(temperature=0.2)

    tools = [rag_search, graph_query, graph_expand, get_memory, save_memory]

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful research copilot. Use tools when useful. "
         "Ground your answers in retrieved evidence. "
         "When you use rag_search, cite chunk_id and title from metadata."),
        ("user", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

    result = executor.invoke({"input": f"[user_id={user_id}] {question}"})
    return str(result.get("output", ""))
