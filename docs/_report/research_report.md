---
title: "Your Drift Dashboard Is Looking the Wrong Way: A 1.2M-Vector Retrieval Monitor"
subtitle: "Why corpus-distribution monitoring misses the query-corpus mismatch that breaks RAG"
author: "Nikhil Keshetti"
date: "2025-08-06"
---

# 1. The premise

RAG systems degrade silently. The embeddings that power retrieval drift — a model is upgraded,
content shifts, an indexing job falls out of sync with the serving path — and the first
symptom is usually a user complaint, not an alert. The standard defence is "embedding-drift
monitoring": watch the distribution of the embedding vectors and alarm when it moves. This
benchmark builds a 1.2-million-vector corpus and shows that the standard defence watches the
wrong thing. It fires on changes that do not hurt retrieval and stays silent on the change that
destroys it, because retrieval quality lives in the relationship between queries and the corpus,
not in either marginal distribution.

# 2. The corpus

Documents are random unit vectors in 64 dimensions. For each evaluation query the generator
plants a tight cluster of five documents around a random centre and places the query near the
same centre, so those five documents are the query's genuine nearest neighbours and out-rank the
million-plus background documents. With a million background vectors the nearest random document
sits around cosine 0.66, while a planted relevant document sits near 0.9, so baseline retrieval
recovers the planted set cleanly: recall@10 is 1.000. `test_generate.py` verifies the planted
documents are near their query and well above the background.

# 3. Four drift scenarios

- **baseline** — no change.
- **corpus_noise** — the corpus vectors are perturbed and renormalized (content or model noise).
- **consistent_rotation** — a random orthonormal rotation is applied to the corpus *and* the
  queries: a new embedding model re-embeds everything together.
- **query_only_rotation** — the rotation is applied to the queries only: the query encoder was
  upgraded but the corpus was never re-indexed, a version skew between indexing and serving.

Each scenario is scored on recall@10 (exact chunked nearest-neighbour over the full corpus), on a
marginal centroid-drift monitor (one minus the cosine between the baseline and current corpus
centroid), and on query-corpus alignment (the mean top-1 cosine of queries to the corpus).

# 4. Results

| Scenario | recall@10 | centroid drift | query-corpus alignment |
|---|---|---|---|
| baseline | 1.000 | 0.000 | 0.904 |
| corpus_noise | 0.965 | 0.246 | 0.708 |
| consistent_rotation | 1.000 | 1.012 | 0.904 |
| query_only_rotation | 0.000 | 0.000 | 0.564 |

![Recall@k](../../results/figures/chart_1.png){width=49%}
![Centroid drift](../../results/figures/chart_2.png){width=49%}

![Query-corpus alignment](../../results/figures/chart_3.png){width=49%}
![Recall vs centroid drift](../../results/figures/chart_4.png){width=49%}

# 5. The monitor is anti-correlated with recall

The two rotation scenarios are the heart of the result, and they are a clean inversion. Consistent
rotation produces the largest centroid drift in the table, 1.012 — the corpus centroid points in a
completely different direction — and retrieval is perfect, recall 1.000. Query-only rotation
produces zero centroid drift — the corpus is untouched — and retrieval is completely broken, recall
0.000. A monitor watching the corpus distribution would raise its loudest alarm on the harmless
change and no alarm at all on the catastrophic one. Plotting recall against centroid drift (chart
4) shows the point at zero drift with zero recall sitting beside the point at maximum drift with
full recall: there is no functional relationship. The marginal monitor is not merely noisy; it is
pointed the wrong way.

# 6. Why marginal distributions cannot see it

The reason is geometric. An orthonormal rotation preserves every angle between vectors. When it is
applied to both the corpus and the queries, every query-document cosine is exactly preserved, so the
ranking — and therefore recall — is identical, even though the absolute positions, and hence the
corpus centroid, have moved arbitrarily far. When it is applied to the queries only, the corpus does
not move at all, so its distribution and centroid are unchanged, but the query-document cosines are
now scrambled and the ranking is destroyed. Retrieval depends on the *cross* relationship between
the two sets; the corpus marginal distribution contains no information about it. This is why the
most common embedding-drift setup — fit a drift detector on the document embeddings and alarm on
distribution shift — is structurally incapable of catching a query-corpus version skew, which is one
of the most common and most damaging production failures.

# 7. The signal that works

The query-corpus alignment — the mean top-1 cosine of queries to the corpus — tracks recall in every
scenario: 0.904 at baseline and consistent rotation (recall 1.000), 0.708 under corpus noise (recall
0.965), and 0.564 under query-only rotation (recall 0.000). It is cheap (a single top-1 score per
query, already computed during retrieval), label-free (no ground-truth relevance needed), and it
measures the right thing — how well live queries actually match the corpus they are being served
against. Chart 5 shows recall rising monotonically with alignment. The practical recommendation is to
stop monitoring the document embedding distribution in isolation and start monitoring the alignment
between the live query stream and the index.

![Recall vs alignment](../../results/figures/chart_5.png){width=49%}
![Two failure modes](../../results/figures/chart_6.png){width=49%}

# 8. Threats to validity

The scenarios are idealized: a pure rotation is the cleanest possible version skew, and real model
upgrades also change angles, so a real query-only change would dent the corpus-side statistics
slightly. The alignment signal also needs a healthy baseline to compare against and can be fooled by
a query stream that genuinely shifts topic. But the structural claim is robust: any transform that
preserves query-document geometry leaves recall intact while moving marginal statistics, and any
transform that scrambles it breaks recall while leaving the corpus marginal untouched. No amount of
corpus-only distribution monitoring closes that gap.

# 9. Takeaways

1. **Monitor query-corpus alignment, not the corpus distribution.** Alignment tracked recall in
   every scenario; centroid drift was anti-correlated with it.
2. **Consistent re-embedding is a false alarm.** Maximum marginal drift, perfect recall.
3. **Query-corpus version skew is the silent killer.** Zero marginal drift, zero recall — invisible
   to distribution monitoring.
4. **Retrieval quality is a cross-relationship, not a marginal property** — measure it as one.
