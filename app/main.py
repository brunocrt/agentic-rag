from __future__ import annotations

import json
from pathlib import Path
import typer
from rich import print as rprint
from rich.panel import Panel

from app.config import get_settings
from ingestion.ingest_docs import Ingestor
from ingestion.extract_kg import KGBuilder
from graph.neo4j_client import Neo4jClient
from agents.langchain_agent import run_langchain_agent
from agents.autogen_team import run_autogen_team

app = typer.Typer(no_args_is_help=True)

@app.command()
def ingest(path: str, user_id: str = typer.Option(None, help="User id for memory context"), max_chunks: int = 80):
    """Ingest documents, index chunks into Chroma, and store chunks in Neo4j."""
    s = get_settings()
    user_id = user_id or s.default_user_id

    ingestor = Ingestor.from_env()
    res = ingestor.ingest(Path(path), max_chunks=max_chunks)
    rprint(Panel.fit(f"Indexed {res['chunks_indexed']} chunks into Chroma and wrote chunks to Neo4j."))

    # After ingest, extract a small KG for the first N chunks (demo-friendly).
    # Get the chunk ids we just wrote (most recent), then extract entities/relations.
    neo = Neo4jClient.from_env()
    try:
        rows = neo.run(
            """
            MATCH (c:Chunk)
            RETURN c.id as id
            ORDER BY c.id DESC
            LIMIT $n
            """,
            {"n": min(max_chunks, 40)},
        )
        chunk_ids = [r["id"] for r in rows]
        builder = KGBuilder(neo)
        kg_res = builder.extract_and_write_for_chunks(chunk_ids=chunk_ids, max_chunks=min(max_chunks, 40))
        rprint(Panel.fit("KG extraction complete:\n" + json.dumps(kg_res, indent=2)))
    finally:
        neo.close()

@app.command()
def ask(
    question: str,
    mode: str = typer.Option("autogen", help="autogen or langchain"),
    user_id: str = typer.Option(None, help="User id for memory context"),
    show_transcript: bool = typer.Option(False, help="Show multi-agent transcript (autogen mode)"),
):
    """Ask a question using either AutoGen multi-agent orchestration or a LangChain agent."""
    s = get_settings()
    user_id = user_id or s.default_user_id

    if mode.lower() == "langchain":
        out = run_langchain_agent(question=question, user_id=user_id)
        rprint(Panel(out, title="LangChain Answer"))
        raise typer.Exit(0)

    res = run_autogen_team(question=question, user_id=user_id)
    rprint(Panel(res.final or "(no output)", title="AutoGen Final Answer"))

    if show_transcript:
        rprint(Panel(json.dumps(res.transcript, indent=2), title="Transcript"))

def main():
    app()

if __name__ == "__main__":
    main()
