# embedding-drift-retrieval-degradation-monitor

[![CI](https://github.com/Keshetti-Nikhil/embedding-drift-retrieval-degradation-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/Keshetti-Nikhil/embedding-drift-retrieval-degradation-monitor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![mypy strict](https://img.shields.io/badge/mypy-strict-2a6db2.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An embedding-drift monitor for retrieval / RAG over **1.2M vectors** (a 1.2M-document corpus
with planted relevance). It asks the question every RAG system in production eventually faces:
**which drift signal actually predicts that retrieval has degraded?** Four drift scenarios are
applied to the corpus and/or queries, and each is scored on retrieval **recall@10**, a marginal
**centroid-drift** monitor, and a **query–corpus alignment** signal. Retrieval is exact cosine
nearest-neighbour, computed in chunks over the full corpus.

> **Headline finding — the standard "monitor the embedding distribution" approach is backwards:
> it screams when nothing is wrong and stays silent when retrieval has collapsed.** A new model
> version applied consistently to the corpus *and* the queries moves the corpus centroid almost
> completely (**centroid drift 1.012**) yet leaves **recall at 1.000** — a pure false alarm. A
> version *mismatch*, where only the queries are re-embedded, leaves the corpus centroid
> **unchanged (drift 0.000)** while **recall collapses to 0.000** — the marginal monitor is
> totally blind to the failure that matters. The centroid monitor is *anti*-correlated with
> recall across the two cases. Only the **query–corpus alignment** signal (mean top-1 cosine of
> queries to the corpus) tracks recall: it falls from 0.904 to 0.564 exactly when recall falls
> from 1.000 to 0.000.

## Results (1.2M vectors · dim 64 · recall@10 · seed 80551)

| Scenario | recall@10 | centroid drift (marginal monitor) | query–corpus alignment |
|---|---|---|---|
| baseline | 1.000 | 0.000 | 0.904 |
| corpus_noise | 0.965 | 0.246 | 0.708 |
| **consistent_rotation** | **1.000** | **1.012** | 0.904 |
| **query_only_rotation** | **0.000** | **0.000** | 0.564 |

*Centroid drift is the largest for the scenario with perfect recall and zero for the scenario
with zero recall — it points the wrong way. Alignment moves with recall in every scenario.*

## The two failure modes of marginal monitoring

- **Consistent rotation → false alarm.** A new embedding model applied to everything (corpus and
  queries re-embedded together) rotates the whole space. The corpus's marginal distribution looks
  completely different — centroid drift 1.012, the maximum — so a distribution monitor fires a
  critical alert. But the *relative* geometry is untouched, so every query still finds its
  documents: recall 1.000. The monitor cried wolf, and a team that re-indexes or rolls back in
  response wasted the effort.
- **Query-only rotation → silent failure.** The far more dangerous case: the query encoder was
  upgraded but the corpus was never re-embedded (a version skew between the indexing job and the
  serving path). The corpus distribution is byte-for-byte the same — centroid drift 0.000, the
  monitor sees nothing — while every query now lands in the wrong part of the space and retrieves
  garbage: recall 0.000. The dashboard is green while the product is broken.

The lesson is that retrieval quality is a property of the *relationship* between queries and the
corpus, not of either marginal distribution. Monitoring the corpus embedding distribution — the
most common "embedding drift" setup — measures the wrong thing. The cheap, label-free signal that
actually tracks recall is the **alignment** between live queries and the corpus.

## Architecture

```mermaid
flowchart LR
    G[generate 1.2M-doc corpus + planted-relevance queries] --> S{drift scenario}
    S --> B[baseline]
    S --> N[corpus noise]
    S --> C[consistent rotation]
    S --> Q[query-only rotation]
    B & N & C & Q --> R[chunked exact retrieval: recall@k + alignment]
    B & N & C & Q --> D[centroid drift]
    R & D --> J[runs/latest/summary.json]
    R & D --> F[results/figures/*.png]
```

## Charts

| | |
|---|---|
| ![recall](results/figures/chart_1.png) | ![centroid drift](results/figures/chart_2.png) |
| ![alignment](results/figures/chart_3.png) | ![recall vs drift](results/figures/chart_4.png) |
| ![recall vs alignment](results/figures/chart_5.png) | ![two failure modes](results/figures/chart_6.png) |

## Test pyramid

- `test_generate.py` — shapes/unit-norm, determinism, relevant ids in range, **planted docs are near their query**, rotation is orthonormal
- `test_monitor.py` — baseline retrieves planted docs, **consistent rotation preserves recall but moves the centroid**, **query-only rotation collapses recall but not the centroid**, **centroid drift is anti-correlated with recall**, alignment tracks recall
- `test_runner.py` — end-to-end summary + 6 figures, the monitor misses what matters

12 tests, `mypy --strict` clean, `ruff` clean.

## Quickstart

```bash
make install        # uv sync --extra dev
make bench          # 1.2M vectors -> runs/latest/summary.json + results/figures/*.png (~60s)
make bench-fast     # 150k docs
make test           # 12 tests
```

Deterministic (seeded NumPy); exact chunked retrieval, no ANN index — the numbers are reproducible.

## Report

A deep write-up — the planted-relevance corpus, the two rotation scenarios, why marginal drift is
the wrong signal, and why query–corpus alignment is the right one — is at
[`docs/research_report.pdf`](docs/research_report.pdf).

## License

MIT
