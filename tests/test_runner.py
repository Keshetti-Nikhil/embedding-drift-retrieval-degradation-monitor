"""End-to-end smoke test for the runner."""

from __future__ import annotations

import json
from pathlib import Path

from embdrift.runner import run
from embdrift.types import DataSpec


def test_run_writes_summary_and_figures(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs" / "latest"
    run(out, DataSpec(n_docs=50000, n_queries=300))
    assert (out / "summary.json").exists()
    data = json.loads((out / "summary.json").read_text())
    assert len(data["results"]) == 4
    figs = list((tmp_path / "results" / "figures").glob("chart_*.png"))
    assert len(figs) == 6


def test_monitor_misses_what_matters(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    summary = run(tmp_path / "r", DataSpec(n_docs=60000, n_queries=400))
    by = {r["scenario"]: r for r in summary["results"]}
    # query-only rotation: recall collapses, centroid monitor stays at ~0.
    assert by["query_only_rotation"]["recall_at_k"] < 0.1
    assert by["query_only_rotation"]["centroid_drift"] < 1e-6
    # consistent rotation: recall fine, centroid monitor false-alarms.
    assert by["consistent_rotation"]["recall_at_k"] > 0.9
    assert by["consistent_rotation"]["centroid_drift"] > 0.3
