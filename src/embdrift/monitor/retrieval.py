"""Chunked exact retrieval and the drift metrics."""

from __future__ import annotations

import numpy as np


def retrieve(
    queries: np.ndarray, docs: np.ndarray, relevant: np.ndarray, k: int, chunk: int = 20_000
) -> tuple[float, float]:
    """Return (recall@k, mean top-1 cosine) for queries against docs.

    Exact nearest neighbours by cosine (vectors are unit-norm), computed in chunks over the
    corpus so the score matrix never has to be fully materialized. Mean top-1 cosine is the
    query-corpus alignment signal.
    """
    q = queries.shape[0]
    n = docs.shape[0]
    best_scores = np.full((q, k), -np.inf)
    best_idx = np.zeros((q, k), dtype=np.int64)
    top1 = np.full(q, -np.inf)
    for start in range(0, n, chunk):
        d = docs[start : start + chunk]
        sc = queries @ d.T  # [q, c]
        top1 = np.maximum(top1, sc.max(axis=1))
        cc = min(k, sc.shape[1])
        part = np.argpartition(-sc, cc - 1, axis=1)[:, :cc]
        cand_scores = np.take_along_axis(sc, part, axis=1)
        cand_idx = part + start
        all_scores = np.concatenate([best_scores, cand_scores], axis=1)
        all_idx = np.concatenate([best_idx, cand_idx], axis=1)
        sel = np.argpartition(-all_scores, k - 1, axis=1)[:, :k]
        best_scores = np.take_along_axis(all_scores, sel, axis=1)
        best_idx = np.take_along_axis(all_idx, sel, axis=1)

    hits = 0
    for i in range(q):
        found = set(best_idx[i].tolist())
        hits += sum(1 for r in relevant[i].tolist() if r in found)
    recall = hits / relevant.size
    return recall, float(top1.mean())


def centroid_drift(base_centroid: np.ndarray, docs: np.ndarray) -> float:
    """Marginal corpus monitor: 1 - cosine between the baseline and current corpus centroid."""
    c = docs.mean(axis=0)
    c = c / max(float(np.linalg.norm(c)), 1e-12)
    return float(1.0 - base_centroid @ c)
