"""The four drift scenarios as transforms on (docs, queries)."""

from __future__ import annotations

import numpy as np

from embdrift.data.generate import Corpus, random_rotation
from embdrift.types import DataSpec, Scenario


def _normalize(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return out


def apply(scenario: Scenario, corpus: Corpus, spec: DataSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return (docs, queries) for the scenario."""
    docs, queries = corpus.docs, corpus.queries
    if scenario is Scenario.BASELINE:
        return docs, queries
    if scenario is Scenario.CORPUS_NOISE:
        rng = np.random.default_rng(spec.seed + 7)
        noisy = _normalize(docs + spec.noise_sigma * rng.standard_normal(docs.shape))
        return noisy, queries
    rot = random_rotation(spec.dim, spec.seed + 13)
    if scenario is Scenario.CONSISTENT_ROTATION:
        # a new model version applied to corpus AND queries: geometry preserved.
        return docs @ rot, queries @ rot
    # QUERY_ONLY_ROTATION: only the queries were re-embedded (version mismatch).
    return docs, queries @ rot
