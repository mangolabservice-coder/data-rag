"""
graph.py — LangGraph agent with Qdrant hybrid search
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Frameworks used
───────────────
  LangGraph       langgraph>=0.2.0
                    · StateGraph        — declares the node/edge topology
                    · AgentState        — typed shared state dict
                    · START / END       — built-in entry & exit nodes
                    · add_conditional_edges — route based on state value

  LangChain       langchain-core, langchain-ollama / langchain-openai
                    · ChatOllama / ChatOpenAI — generation LLM
                    · HumanMessage / SystemMessage — structured chat input

  Qdrant          qdrant-client
                    · Prefetch          — sub-query for dense OR sparse results
                    · FusionQuery(RRF)  — Reciprocal Rank Fusion combiner
                    · SparseVector      — query-side BM25 sparse vector

  embeddings.py   embed_dense() / embed_sparse()
                    · Convert the query string into TWO vector representations
                      used in the parallel Prefetch sub-queries

Agent reasoning flow
────────────────────
  User question
       │
       ▼
  [retrieve_node]  ── hybrid search (dense Prefetch + sparse Prefetch → RRF)
       │
       ├─── top RRF score ≥ THRESHOLD  →  [generate_node]  →  LLM with context
       │
       └─── top RRF score < THRESHOLD  →  [direct_node]    →  LLM general knowledge

What's new vs. doc-agent
─────────────────────────
  doc-agent:   one cosine similarity query (LlamaIndex FAISS) → threshold route
  data-rag:    TWO parallel queries → RRF fusion → combined score:

    Prefetch(dense_vector,  using="dense",  limit=20)   ← semantic candidates
    Prefetch(sparse_vector, using="sparse", limit=20)   ← keyword candidates
    FusionQuery(Fusion.RRF)                             ← combine via RRF

  RRF score range is 0.0–1.0 but much lower than cosine (typical: 0.05–0.35).
  RELEVANCE_THRESHOLD=0.20 is calibrated for this range.

  Key insight: a question like "nomic embedding dimensions" returns low cosine
  similarity (technical jargon) but high BM25 (exact term "nomic"). Hybrid
  search catches BOTH cases that pure vector search misses.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from analytics import log_query
from config import QDRANT_COLLECTION, RELEVANCE_THRESHOLD, get_llm, get_qdrant
from embeddings import embed_dense, embed_sparse


# ── Agent state ────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question:  str
    context:   str          # retrieved chunks joined as context
    answer:    str
    route:     str          # "docs" | "direct"
    rrf_score: float        # top RRF score from hybrid search
    sources:   list[str]    # source filenames of retrieved chunks


# ── Graph nodes ────────────────────────────────────────────────────────────────

def retrieve_node(state: AgentState) -> dict[str, Any]:
    """
    Hybrid search: run dense + sparse queries in parallel, fuse with RRF.

    Qdrant's Prefetch API runs both sub-queries server-side and returns
    a fused ranked list. The RRF score of the top hit determines the route.
    """
    from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

    question = state["question"]
    client   = get_qdrant()

    dense_vec  = embed_dense(question)
    sparse_vec = embed_sparse(question)

    results = client.query_points(
        collection_name=QDRANT_COLLECTION,
        prefetch=[
            Prefetch(query=dense_vec.vector,  using="dense",  limit=20),
            Prefetch(
                query=SparseVector(
                    indices=sparse_vec.indices,
                    values=sparse_vec.values,
                ),
                using="sparse",
                limit=20,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=5,
        with_payload=True,
    )

    points    = results.points
    rrf_score = points[0].score if points else 0.0
    route     = "docs" if rrf_score >= RELEVANCE_THRESHOLD else "direct"

    context = "\n\n---\n\n".join(
        p.payload.get("text", "") for p in points
    ) if points else ""
    sources = list({p.payload.get("source", "") for p in points})

    return {
        "context":   context,
        "route":     route,
        "rrf_score": rrf_score,
        "sources":   sources,
    }


def generate_node(state: AgentState) -> dict[str, Any]:
    """Answer from retrieved context (RAG path)."""
    llm = get_llm()
    messages = [
        SystemMessage(content=(
            "You are a precise assistant. Use ONLY the provided context to answer. "
            "If the context does not contain the answer, say so clearly."
        )),
        HumanMessage(content=(
            f"Context:\n{state['context']}\n\n"
            f"Question: {state['question']}"
        )),
    ]
    answer = llm.invoke(messages).content
    return {"answer": answer}


def direct_node(state: AgentState) -> dict[str, Any]:
    """Answer from general knowledge (no relevant docs found)."""
    llm = get_llm()
    messages = [
        SystemMessage(content="You are a helpful assistant. Answer from general knowledge."),
        HumanMessage(content=state["question"]),
    ]
    answer = llm.invoke(messages).content
    return {"answer": answer}


def log_node(state: AgentState) -> dict[str, Any]:
    """Append query + result to DuckDB query_log (for dbt analytics)."""
    log_query(
        question=state["question"],
        route=state["route"],
        dense_score=state.get("rrf_score", 0.0),   # same value, labelled for clarity
        rrf_score=state.get("rrf_score", 0.0),
        answer=state.get("answer", ""),
    )
    return {}


# ── Routing ────────────────────────────────────────────────────────────────────

def decide_route(state: AgentState) -> str:
    return state["route"]   # "docs" or "direct"


# ── Graph construction ────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)

    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_node("direct",   direct_node)
    g.add_node("log",      log_node)

    g.add_edge(START, "retrieve")

    g.add_conditional_edges(
        "retrieve",
        decide_route,
        {"docs": "generate", "direct": "direct"},
    )

    g.add_edge("generate", "log")
    g.add_edge("direct",   "log")
    g.add_edge("log",      END)

    return g.compile()


app = build_graph()
