# Agentic RAG + Knowledge Graph (Neo4j) + mem0 + LangChain + AutoGen

A **reference GitHub project** that combines:
- **LangChain** tool-using agent + RAG
- **AutoGen** multi-agent orchestration (Planner / Researcher / Graph Analyst / Writer / Critic)
- **Vector DB (Chroma)** for retrieval
- **Neo4j** for knowledge representation (entities + relationships)
- **Function/Tool-calling** across agents
- **Memory module** with **mem0** (with a local fallback if mem0 isn’t configured)

This project is intentionally **simple but real**: ingest a few documents, build a vector index + a small knowledge graph, then answer questions using both.

## Multi-agent orchestration pattern (AutoGen “team”)

4–5 agents with tight responsibilities:

Planner: decides plan, which tools to call, which agents to involve

Researcher: does RAG search + produces evidence summary

Graph Analyst: queries Neo4j, resolves entities, finds relationships

Writer: produces final answer + structure (ADR, summary, etc.)

Critic: checks hallucinations, demands citations/evidence, flags gaps

## Flow:

1. Planner creates a task plan
2. Researcher + Graph Analyst run in parallel (conceptually)
3. Writer drafts
4. Critic reviews
5. Writer revises
6. Save durable learnings to mem0


## Functions:

```bash
rag_search(query, k=6) → returns top chunks + metadata

graph_query(cypher, params) → runs Cypher, returns records

graph_expand(entities) → fetches neighbors + key relationships

save_memory(user_id, text, tags) → writes to mem0

get_memory(user_id, query) → retrieves from mem0

ingest_document(path_or_url) → runs ingestion pipeline
```

---

## Quickstart

### 1) Requirements
- Python **3.10+**
- Docker (for Neo4j)
- OpenAI API key

### 2) Start Neo4j
```bash
docker compose up -d
```
Neo4j Browser will be available at `http://localhost:7474`.
Default credentials (change in `docker-compose.yml`):
- user: `neo4j`
- pass: `neo4j_password`

### 3) Setup Python env
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set at least:
- `OPENAI_API_KEY=...`

(Optional for mem0):
- `MEM0_API_KEY=...`
- `MEM0_ORG_ID=...`
- `MEM0_PROJECT_ID=...`

### 4) Add sample docs
Put files into `data/raw/` (some examples are included).

### 5) Ingest
```bash
python -m app.main ingest data/raw
```

### 6) Ask a question (AutoGen multi-agent)
```bash
python -m app.main ask "What vendors are mentioned for identity and payments, and what systems do they relate to?"
```

Or use the LangChain-only agent:
```bash
python -m app.main ask "Summarize key risks and decisions mentioned." --mode langchain
```

---

## What gets stored where?

### Vector DB (Chroma)
- Stores chunk embeddings in `data/processed/chroma/`

### Neo4j Knowledge Graph
Nodes:
- `Document {id, title, source, created_at}`
- `Chunk {id, doc_id, text, sha1}`
- `Entity {name, type}` where type in {System, Vendor, Capability, Risk, Decision, Person}

Relationships:
- `(Document)-[:HAS_CHUNK]->(Chunk)`
- `(Chunk)-[:MENTIONS]->(Entity)`
- `(Entity)-[:RELATED_TO]->(Entity)` (optional, extracted)
- `(Entity)-[:EVIDENCED_BY]->(Chunk)` (traceability)

The graph is intentionally generic so you can evolve it into a richer schema later.

### Memory (mem0 or fallback)
- Saves durable “preferences” or “learned facts” per `user_id`.
- If `MEM0_*` env vars are missing, the project uses a simple JSONL local store in `data/processed/local_memory/`.

---

## CLI

### Ingest
```bash
python -m app.main ingest <path> [--user-id USER] [--max-chunks 50]
```

### Ask
```bash
python -m app.main ask "<question>" [--mode autogen|langchain] [--user-id USER]
```

---

## Notes
- Entity extraction uses the LLM for a **small number of chunks** by default. For larger corpora, you would batch, cache, and/or do NER pre-pass.
- This repo is meant as a starting point; it’s not a production hardening guide.

---

## License
MIT
