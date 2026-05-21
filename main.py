"""
main.py — CLI entry point for data-rag
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Frameworks used
───────────────
  LangGraph       graph.py → app.invoke()
                    · Runs the full retrieve → (generate | direct) → log pipeline

  Rich            rich>=13.0.0
                    · Console, Panel, Table — terminal formatting
                    · Displays route badge (📄 docs | 💡 direct),
                      RRF score, sources, and DuckDB analytics table

  DuckDB          analytics.py → chunk_stats() / recent_queries()
                    · Rendered at startup and on /stats command

Usage
─────
  python main.py                    # interactive Q&A loop
  python main.py --stats            # print DuckDB stats and exit
  python main.py --export-parquet   # export DuckDB → Parquet (Iceberg ready)

Special commands (inside the loop)
────────────────────────────────────
  /stats    — print chunk_stats() + recent_queries() from DuckDB
  /parquet  — export DuckDB tables to data/parquet/ (Parquet → Iceberg step)
  /exit     — quit
"""

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from analytics import chunk_stats, export_parquet, recent_queries
from config import (
    EMBED_MODEL, LLM_MODEL, PROVIDER,
    QDRANT_COLLECTION, QDRANT_HOST, RELEVANCE_THRESHOLD,
)
from graph import AgentState, app

console = Console()


# ── Pretty printers ───────────────────────────────────────────────────────────

def print_banner() -> None:
    console.print(Panel.fit(
        f"[bold cyan]data-rag[/]  ·  Hybrid Search Document Agent\n"
        f"[dim]LLM:[/] [yellow]{LLM_MODEL}[/]  via [yellow]{PROVIDER}[/]   "
        f"[dim]Embed:[/] [yellow]{EMBED_MODEL}[/]\n"
        f"[dim]Qdrant:[/] [yellow]{QDRANT_HOST}[/]  collection=[yellow]{QDRANT_COLLECTION}[/]\n"
        f"[dim]Threshold:[/] [yellow]{RELEVANCE_THRESHOLD}[/]  (RRF score)\n"
        f"[dim]Type [bold]/stats[/] for index info · [bold]/parquet[/] to export · [bold]/exit[/] to quit[/]",
        title="[bold]data-rag[/]",
        border_style="cyan",
    ))


def print_stats() -> None:
    """Show DuckDB chunk stats + recent queries."""
    stats = chunk_stats()
    if not stats:
        console.print("[yellow]No chunks indexed yet. Run: python ingest.py[/]")
        return

    t = Table(title="📊 Indexed Chunks (DuckDB: raw.chunks)", show_header=True)
    t.add_column("Source",      style="cyan")
    t.add_column("Chunks",      justify="right")
    t.add_column("Avg chars",   justify="right")
    t.add_column("Total chars", justify="right")
    t.add_column("Strategy",    style="dim")
    for row in stats:
        t.add_row(row["source"], str(row["chunk_count"]),
                  str(int(row["avg_chars"])), str(row["total_chars"]),
                  row["strategy"])
    console.print(t)

    queries = recent_queries(5)
    if queries:
        q = Table(title="🔍 Recent Queries (DuckDB: raw.query_log)", show_header=True)
        q.add_column("Question",  style="white", max_width=50)
        q.add_column("Route",     style="cyan")
        q.add_column("RRF score", justify="right")
        for row in queries:
            q.add_row(row["question"][:50], row["route"],
                      f"{row['rrf_score']:.3f}")
        console.print(q)


def answer_panel(state: dict) -> None:
    route = state.get("route", "?")
    score = state.get("rrf_score", 0.0)
    sources = state.get("sources", [])

    if route == "docs":
        badge = f"[green]📄 from docs[/]  [dim](RRF score={score:.3f})[/]"
        if sources:
            badge += f"  [dim]sources: {', '.join(sources)}[/]"
    else:
        badge = f"[blue]💡 general knowledge[/]  [dim](RRF score={score:.3f})[/]"

    console.print(Panel(
        state.get("answer", ""),
        title=badge,
        border_style="green" if route == "docs" else "blue",
        padding=(1, 2),
    ))


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(args) -> None:
    if args.stats:
        print_stats()
        return

    if args.export_parquet:
        export_parquet()
        return

    print_banner()
    print_stats()
    console.print()

    while True:
        try:
            question = console.input("[bold cyan]You ▶[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/]")
            break

        if not question:
            continue
        if question.lower() in {"/exit", "exit", "quit", "q"}:
            break
        if question.lower() == "/stats":
            print_stats()
            continue
        if question.lower() == "/parquet":
            export_parquet()
            continue

        with console.status("[dim]Retrieving (hybrid search) …[/]"):
            state: AgentState = {
                "question":  question,
                "context":   "",
                "answer":    "",
                "route":     "direct",
                "rrf_score": 0.0,
                "sources":   [],
            }
            result = app.invoke(state)

        answer_panel(result)
        console.print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", action="store_true",
                        help="Print index stats from DuckDB and exit.")
    parser.add_argument("--export-parquet", action="store_true",
                        help="Export DuckDB tables to Parquet files (Iceberg-ready).")
    run(parser.parse_args())
