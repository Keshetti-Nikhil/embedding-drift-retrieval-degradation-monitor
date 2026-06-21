"""Typer CLI: ``embdrift info`` and ``embdrift bench``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.table import Table

from embdrift.runner import run
from embdrift.types import DataSpec

app = typer.Typer(add_completion=False, help="Embedding-drift retrieval-degradation monitor.")
console = Console()


@app.command()
def info() -> None:
    spec = DataSpec()
    console.print(
        f"[bold]Docs:[/bold] {spec.n_docs:,}  dim: {spec.dim}  queries: {spec.n_queries:,}"
    )


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_docs: int = typer.Option(1_200_000),
    seed: int = typer.Option(80551),
) -> None:
    spec = DataSpec(n_docs=n_docs, seed=seed)
    summary = run(out_dir, spec)
    console.print(f"vectors = {summary['n_vectors']:,}  (recall@{spec.k})")
    t = Table(title="Embedding drift: monitor signals vs retrieval recall")
    for c in ("scenario", "recall@k", "centroid_drift", "query_alignment"):
        t.add_column(c)
    for r in cast("list[dict[str, Any]]", summary["results"]):
        t.add_row(
            r["scenario"],
            f"{r['recall_at_k']:.3f}",
            f"{r['centroid_drift']:.3f}",
            f"{r['query_alignment']:.3f}",
        )
    console.print(t)


if __name__ == "__main__":
    app()
