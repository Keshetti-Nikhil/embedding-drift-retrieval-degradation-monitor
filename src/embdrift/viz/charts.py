"""Six charts for the embedding-drift monitor. Palette 'Vector Indigo', unique to this repo."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from embdrift.types import ScenarioResult

_C = ["#26344D", "#3D5A80", "#5C8AA6", "#98C1D9", "#E0A458", "#C0473E"]
_BG, _GRID, _ACCENT, _OK = "#F2F4F7", "#D9DEE6", "#C0473E", "#3F7D5A"
_LABEL = {
    "baseline": "baseline",
    "corpus_noise": "corpus noise",
    "consistent_rotation": "consistent\nrotation",
    "query_only_rotation": "query-only\nrotation",
}


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "figure.facecolor": _BG,
            "axes.facecolor": _BG,
            "savefig.facecolor": _BG,
            "axes.edgecolor": _GRID,
            "axes.grid": True,
            "grid.color": _GRID,
            "grid.alpha": 0.7,
            "font.size": 10,
            "axes.titlesize": 12,
        }
    )


def render_all(results: list[ScenarioResult], out: Path) -> None:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    names = [_LABEL.get(r.scenario.value, r.scenario.value) for r in results]
    recall = [r.recall_at_k for r in results]
    drift = [r.centroid_drift for r in results]
    align = [r.query_alignment for r in results]

    def bar(
        vals: list[float], title: str, ylabel: str, fname: str, accent_min: bool = False
    ) -> None:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        pick = (min if accent_min else max)(range(len(vals)), key=lambda i: vals[i])
        cols = [_ACCENT if i == pick else _C[1] for i in range(len(vals))]
        b = ax.bar(names, vals, color=cols)
        ax.set(ylabel=ylabel, title=title)
        for bar_, v in zip(b, vals, strict=True):
            ax.text(
                bar_.get_x() + bar_.get_width() / 2,
                v,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        fig.tight_layout()
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)

    bar(
        recall,
        "Retrieval recall@k (what actually matters)",
        "recall",
        "chart_1.png",
        accent_min=True,
    )
    bar(drift, "Centroid drift (marginal corpus monitor)", "1 - cos", "chart_2.png")
    bar(align, "Query-corpus alignment (top-1 cosine)", "alignment", "chart_3.png", accent_min=True)

    # 4. recall vs centroid drift -- the monitor that misses and false-alarms.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for i in range(len(results)):
        ax.scatter(drift[i], recall[i], s=180, color=_C[i if i < len(_C) else 0])
        ax.annotate(
            names[i].replace("\n", " "),
            (drift[i], recall[i]),
            fontsize=8,
            xytext=(6, 4),
            textcoords="offset points",
        )
    ax.set(
        xlabel="centroid drift (marginal monitor)",
        ylabel="recall@k",
        title="Centroid drift does NOT track recall",
    )
    fig.tight_layout()
    fig.savefig(out / "chart_4.png", dpi=130)
    plt.close(fig)

    # 5. recall vs alignment -- the signal that does track recall.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    order = np.argsort(align)
    ax.plot([align[i] for i in order], [recall[i] for i in order], "o-", color=_OK, lw=2)
    for i in range(len(results)):
        ax.annotate(
            names[i].replace("\n", " "),
            (align[i], recall[i]),
            fontsize=8,
            xytext=(6, -4),
            textcoords="offset points",
        )
    ax.set(
        xlabel="query-corpus alignment",
        ylabel="recall@k",
        title="Query-corpus alignment tracks recall",
    )
    fig.tight_layout()
    fig.savefig(out / "chart_5.png", dpi=130)
    plt.close(fig)

    # 6. the two failure modes of the marginal monitor side by side.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    x = np.arange(len(names))
    ax.bar(x - 0.2, recall, 0.4, label="recall@k", color=_OK)
    ax.bar(x + 0.2, drift, 0.4, label="centroid drift", color=_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set(title="Monitor blind to query-only, false-alarms on consistent")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_6.png", dpi=130)
    plt.close(fig)
