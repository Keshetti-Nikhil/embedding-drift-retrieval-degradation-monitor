"""Typed specs and results for the embedding-drift / retrieval-degradation monitor."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Scenario(StrEnum):
    BASELINE = "baseline"
    CORPUS_NOISE = "corpus_noise"  # corpus vectors perturbed (content/model noise)
    CONSISTENT_ROTATION = "consistent_rotation"  # new model applied to corpus AND queries
    QUERY_ONLY_ROTATION = "query_only_rotation"  # version mismatch: only queries re-embedded


class DataSpec(BaseModel):
    n_docs: int = Field(default=1_200_000, ge=1000)
    dim: int = Field(default=64, ge=8)
    n_queries: int = Field(default=1500, ge=10)  # evaluation queries
    rel_per_query: int = Field(default=5, ge=1)  # planted relevant docs per query
    noise_sigma: float = Field(default=0.12, ge=0.0)  # corpus_noise magnitude
    k: int = Field(default=10, ge=1)  # recall@k
    seed: int = Field(default=80551)


class ScenarioResult(BaseModel):
    scenario: Scenario
    recall_at_k: float  # the thing that actually matters
    centroid_drift: float  # marginal corpus monitor: 1 - cos(centroid_base, centroid_now)
    query_alignment: float  # mean top-1 cosine of queries to the corpus
