"""Deterministic generator of a unit-sphere embedding corpus with planted relevance.

Most documents are random unit vectors (background). For each evaluation query we plant a
tight cluster of `rel_per_query` documents around a random centre and place the query near
the same centre, so those planted documents are the query's genuine nearest neighbours --
they out-rank the background. Drift scenarios then transform the corpus and/or queries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from embdrift.types import DataSpec

_REL_NOISE = 0.04  # how tightly relevant docs cluster around the query centre
_QUERY_NOISE = 0.05


def _normalize(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return out


@dataclass
class Corpus:
    docs: np.ndarray  # [n_docs, dim] unit vectors
    queries: np.ndarray  # [n_queries, dim] unit vectors
    relevant: np.ndarray  # [n_queries, rel_per_query] doc indices


def generate(spec: DataSpec) -> Corpus:
    rng = np.random.default_rng(spec.seed)
    n_planted = spec.n_queries * spec.rel_per_query
    n_bg = max(0, spec.n_docs - n_planted)

    background = _normalize(rng.standard_normal((n_bg, spec.dim)))
    centres = _normalize(rng.standard_normal((spec.n_queries, spec.dim)))

    # planted relevant docs: a tight cluster around each query centre.
    rep = np.repeat(centres, spec.rel_per_query, axis=0)
    planted = _normalize(rep + _REL_NOISE * rng.standard_normal(rep.shape))
    docs = np.vstack([background, planted])

    relevant = (n_bg + np.arange(n_planted)).reshape(spec.n_queries, spec.rel_per_query)
    queries = _normalize(centres + _QUERY_NOISE * rng.standard_normal(centres.shape))
    return Corpus(docs=docs, queries=queries, relevant=relevant)


def random_rotation(dim: int, seed: int) -> np.ndarray:
    """A random orthonormal rotation matrix [dim, dim] (a stand-in for a new model version)."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q *= np.sign(np.diag(r))
    return q
