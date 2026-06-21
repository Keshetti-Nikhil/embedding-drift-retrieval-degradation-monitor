"""Tests for retrieval, the scenarios, and the headline anti-correlation."""

from __future__ import annotations

import numpy as np
import pytest

from embdrift.data.generate import generate
from embdrift.monitor import retrieval as R
from embdrift.monitor.scenarios import apply
from embdrift.types import DataSpec, Scenario


@pytest.fixture(scope="module")
def spec() -> DataSpec:
    return DataSpec(n_docs=60000, n_queries=400, seed=3)


@pytest.fixture(scope="module")
def corpus(spec: DataSpec):  # type: ignore[no-untyped-def]
    return generate(spec)


def _eval(scenario: Scenario, corpus, spec):  # type: ignore[no-untyped-def]
    docs, queries = apply(scenario, corpus, spec)
    recall, align = R.retrieve(queries, docs, corpus.relevant, spec.k)
    base_centroid = corpus.docs.mean(axis=0)
    base_centroid = base_centroid / np.linalg.norm(base_centroid)
    drift = R.centroid_drift(base_centroid, docs)
    return recall, align, drift


def test_baseline_retrieves_planted_docs(corpus, spec) -> None:  # type: ignore[no-untyped-def]
    recall, align, drift = _eval(Scenario.BASELINE, corpus, spec)
    assert recall > 0.9
    assert align > 0.8
    assert drift < 1e-6


def test_consistent_rotation_preserves_recall_but_moves_centroid(corpus, spec) -> None:  # type: ignore[no-untyped-def]
    recall, _align, drift = _eval(Scenario.CONSISTENT_ROTATION, corpus, spec)
    assert recall > 0.9  # retrieval is fine...
    assert drift > 0.3  # ...yet the marginal monitor screams (false alarm)


def test_query_only_rotation_collapses_recall_but_not_centroid(corpus, spec) -> None:  # type: ignore[no-untyped-def]
    recall, align, drift = _eval(Scenario.QUERY_ONLY_ROTATION, corpus, spec)
    assert recall < 0.1  # retrieval collapses...
    assert drift < 1e-6  # ...yet the marginal monitor sees nothing (blind)
    assert align < 0.7  # only the alignment signal catches it


def test_centroid_drift_is_anticorrelated_with_recall(corpus, spec) -> None:  # type: ignore[no-untyped-def]
    cr, _, cd = _eval(Scenario.CONSISTENT_ROTATION, corpus, spec)
    qr, _, qd = _eval(Scenario.QUERY_ONLY_ROTATION, corpus, spec)
    # the higher-drift scenario has the HIGHER recall -- the monitor is backwards.
    assert cd > qd
    assert cr > qr


def test_alignment_tracks_recall(corpus, spec) -> None:  # type: ignore[no-untyped-def]
    base_r, base_a, _ = _eval(Scenario.BASELINE, corpus, spec)
    q_r, q_a, _ = _eval(Scenario.QUERY_ONLY_ROTATION, corpus, spec)
    assert base_a > q_a  # alignment drops...
    assert base_r > q_r  # ...exactly when recall drops
