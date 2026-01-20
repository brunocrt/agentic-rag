from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from agents.tools import TOOLS
from rag.retriever import RAGRetriever

# AutoGen AgentChat (v0.2.* line)
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.messages import TextMessage

@dataclass
class AutoGenTeamResult:
    final: str
    transcript: list[dict[str, Any]]

def _llm_config() -> dict:
    s = get_settings()
    return {
        "config_list": [
            {
                "model": s.openai_model,
                "api_key": s.openai_api_key,
            }
        ],
        "temperature": 0.2,
    }

def run_autogen_team(question: str, user_id: str) -> AutoGenTeamResult:
    s = get_settings()
    if not s.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required. Set it in .env.")

    # --- Agents ---
    planner = AssistantAgent(
        name="planner",
        llm_config=_llm_config(),
        system_message=(
            "You are the Planner. Decide whether to use RAG, the knowledge graph, and/or memory. "
            "Delegate tasks to other agents. Keep the plan short."
        ),
    )

    researcher = AssistantAgent(
        name="researcher",
        llm_config=_llm_config(),
        system_message=(
            "You are the Researcher. Use rag_search to gather evidence from documents. "
            "Return an evidence summary with citations (chunk_id, title)."
        ),
    )

    graph_analyst = AssistantAgent(
        name="graph_analyst",
        llm_config=_llm_config(),
        system_message=(
            "You are the Graph Analyst. Use graph_query and graph_expand to find relationships and entities. "
            "Prefer simple Cypher. Return graph findings succinctly."
        ),
    )

    writer = AssistantAgent(
        name="writer",
        llm_config=_llm_config(),
        system_message=(
            "You are the Writer. Combine evidence from RAG + graph findings into a final answer. "
            "Include a short 'Evidence' section listing chunk citations and graph facts."
        ),
    )

    critic = AssistantAgent(
        name="critic",
        llm_config=_llm_config(),
        system_message=(
            "You are the Critic. Check for hallucinations. "
            "If claims lack evidence, request more tool calls. "
            "Be strict but concise."
        ),
    )

    user = UserProxyAgent(
        name="user",
        input_func=None,  # non-interactive
    )

    # --- Tool registration (function/tool calling) ---
    # In AgentChat v0.2, agents can be given tools via function_map at creation time or register_function helpers.
    # We use register_function style if available, otherwise we attach via 'tools' attribute.
    for a in [planner, researcher, graph_analyst, writer, critic]:
        try:
            for tool_name, fn in TOOLS.items():
                a.register_function(fn, name=tool_name, description=f"Tool: {tool_name}")
        except Exception:
            # Best-effort compatibility across minor versions.
            a.tools = getattr(a, "tools", {})
            a.tools.update(TOOLS)

    # --- Team orchestration ---
    team = RoundRobinGroupChat([user, planner, researcher, graph_analyst, writer, critic], max_rounds=10)

    # Seed memory into the conversation via tool call from planner
    intro = (
        f"User question: {question}\n"
        f"User id: {user_id}\n"
        "First, retrieve any relevant durable memory using get_memory(user_id, query)."
    )

    transcript = []
    # Start conversation
    team_state = team.run(messages=[TextMessage(content=intro, source="user")])

    # Collect messages
    try:
        for m in team_state.messages:
            transcript.append({"source": getattr(m, "source", "unknown"), "content": getattr(m, "content", "")})
    except Exception:
        transcript.append({"source": "system", "content": str(team_state)})

    final = ""
    # Try to find the last writer message as final answer
    for m in reversed(transcript):
        if m["source"] in ("writer", "critic", "planner", "researcher", "graph_analyst"):
            final = m["content"]
            if final:
                break

    return AutoGenTeamResult(final=final, transcript=transcript)
