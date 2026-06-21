"""Tests for the embedding corpus generator."""

from __future__ import annotations

import numpy as np

from embdrift.data.generate import generate, random_rotation
from embdrift.types import DataSpec


def test_shapes_and_unit_norm() -> None:
    c = generate(DataSpec(n_docs=20000, n_queries=200, dim=32))
    assert c.docs.shape == (20000, 32)
    assert c.queries.shape == (200, 32)
    assert c.relevant.shape == (200, 5)
    assert np.allclose(np.linalg.norm(c.docs, axis=1), 1.0, atol=1e-5)


def test_determinism() -> None:
    a = generate(DataSpec(n_docs=10000, n_queries=100, seed=4))
    b = generate(DataSpec(n_docs=10000, n_queries=100, seed=4))
    assert np.allclose(a.docs, b.docs)
    assert np.array_equal(a.relevant, b.relevant)


def test_relevant_ids_are_in_range() -> None:
    c = generate(DataSpec(n_docs=20000, n_queries=200))
    assert c.relevant.min() >= 0
    assert c.relevant.max() < 20000


def test_planted_docs_are_near_their_query() -> None:
    # a query's relevant docs sit much closer than a random background doc.
    c = generate(DataSpec(n_docs=20000, n_queries=200, seed=1))
    q = c.queries[0]
    rel_cos = (c.docs[c.relevant[0]] @ q).mean()
    bg_cos = (c.docs[:100] @ q).mean()
    assert rel_cos > 0.7
    assert rel_cos > bg_cos + 0.5


def test_random_rotation_is_orthonormal() -> None:
    r = random_rotation(16, 7)
    assert np.allclose(r @ r.T, np.eye(16), atol=1e-6)
