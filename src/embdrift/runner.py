"""Orchestration: generate the corpus, run each drift scenario, measure, chart."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from embdrift.data.generate import generate
from embdrift.monitor import retrieval as R
from embdrift.monitor.scenarios import apply
from embdrift.types import DataSpec, Scenario, ScenarioResult


def run(out_dir: Path, spec: DataSpec) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = generate(spec)
    base_centroid = corpus.docs.mean(axis=0)
    base_centroid = base_centroid / max(float(np.linalg.norm(base_centroid)), 1e-12)

    results: list[ScenarioResult] = []
    for scenario in Scenario:
        docs, queries = apply(scenario, corpus, spec)
        recall, align = R.retrieve(queries, docs, corpus.relevant, spec.k)
        drift = R.centroid_drift(base_centroid, docs)
        results.append(
            ScenarioResult(
                scenario=scenario,
                recall_at_k=recall,
                centroid_drift=drift,
                query_alignment=align,
            )
        )

    summary: dict[str, Any] = {
        "spec": spec.model_dump(),
        "n_docs": spec.n_docs,
        "n_vectors": spec.n_docs + spec.n_queries,
        "results": [r.model_dump() for r in results],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    from embdrift.viz.charts import render_all

    render_all(results, Path("results/figures"))
    return summary
