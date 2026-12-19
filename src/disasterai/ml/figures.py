"""Figures of the hazard profiles (PNG), in the palette of the analytics figures.

Clusters take the first categorical slots in order (blue, orange, aqua, ...). Every figure
names the clusters in text as well, so colour is never the only key.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from disasterai.analytics.figures import (
    BLUE,
    GRID,
    ORANGE,
    SURFACE,
    TEXT,
    TEXT_2,
    _save,
    _style,
    plt,
)
from disasterai.ml.profiles import PART_LABELS, PARTS, Profiles

CLUSTER_COLORS = [BLUE, ORANGE, "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BACKGROUND_DOT = "#d9d9d9"


def _title(profiles: Profiles, cluster: int) -> str:
    size = int((profiles.labels == cluster).sum())
    return f"Profile {cluster + 1}: {profiles.names()[cluster]}, {size} municipalities"


def mixes(profiles: Profiles, path: Path) -> Path:
    """One panel per profile: its geometric-mean share of each hazard."""
    shares = profiles.cluster_shares()
    fig, axes = plt.subplots(profiles.k, 1, figsize=(7.5, 1.9 * profiles.k), sharex=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(PARTS))[::-1]
    for cluster, ax in enumerate(axes):
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.barh(y, shares[cluster], height=0.62, color=CLUSTER_COLORS[cluster])
        for yi, value in zip(y, shares[cluster], strict=True):
            ax.annotate(
                f"{value:.0%}",
                (value, yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        ax.set_yticks(y)
        ax.set_yticklabels([PART_LABELS[p] for p in PARTS], fontsize=9, color=TEXT)
        ax.set_title(_title(profiles, cluster), loc="left", fontsize=10, color=TEXT)
        ax.set_xlim(0, max(0.75, shares.max() * 1.15))
    axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[-1].set_xlabel("share of the profile's events (geometric mean)", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    return _save(fig, path)


def map_panels(profiles: Profiles, path: Path) -> Path:
    """Municipality centres, one panel per profile (the others in grey)."""
    table = profiles.table
    fig, axes = plt.subplots(1, profiles.k, figsize=(3.1 * profiles.k, 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    # Leave out the Caribbean islands so the mainland keeps its size; they are in the CSV.
    mainland = table.longitudes > -80
    for cluster, ax in enumerate(axes):
        ax.set_facecolor(SURFACE)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        member = (profiles.labels == cluster) & mainland
        other = (profiles.labels != cluster) & mainland
        ax.scatter(table.longitudes[other], table.latitudes[other], s=4, color=BACKGROUND_DOT)
        ax.scatter(
            table.longitudes[member],
            table.latitudes[member],
            s=9,
            color=CLUSTER_COLORS[cluster],
            edgecolor="white",
            linewidth=0.3,
        )
        ax.set_aspect("equal")
        name = profiles.names()[cluster]
        size = int((profiles.labels == cluster).sum())
        ax.set_title(
            f"Profile {cluster + 1}\n{name}\n{size} municipalities",
            fontsize=9,
            color=TEXT,
        )
    fig.text(
        0.5,
        0.02,
        "Each dot is a municipality centre (DIVIPOLA); grey dots belong to other profiles. "
        "San Andrés and Providencia are counted but not drawn.",
        ha="center",
        fontsize=8,
        color=TEXT_2,
    )
    return _save(fig, path)


def biplot(profiles: Profiles, path: Path) -> Path:
    """First two principal components of the CLR mixes, with each hazard's direction."""
    scores = profiles.pca_scores
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for cluster in range(profiles.k):
        member = profiles.labels == cluster
        ax.scatter(
            scores[member, 0],
            scores[member, 1],
            s=12,
            color=CLUSTER_COLORS[cluster],
            alpha=0.75,
            edgecolor="white",
            linewidth=0.3,
            label=f"Profile {cluster + 1}: {profiles.names()[cluster]}",
        )
    scale = 0.9 * np.abs(scores).max()
    for part, (dx, dy) in zip(PARTS, profiles.pca_loadings[:2].T, strict=True):
        ax.annotate(
            "",
            xy=(dx * scale, dy * scale),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": TEXT_2, "linewidth": 1},
        )
        ax.annotate(
            PART_LABELS[part],
            (dx * scale * 1.08, dy * scale * 1.08),
            ha="center",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    variance = profiles.pca_variance
    ax.set_xlabel(f"PC1 ({variance[0]:.0%} of variance)", fontsize=9, color=TEXT_2)
    ax.set_ylabel(f"PC2 ({variance[1]:.0%} of variance)", fontsize=9, color=TEXT_2)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=1,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )
    ax.set_title(
        "Hazard mixes of municipalities (centred log-ratios), first two components",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    return _save(fig, path)


def all_figures(profiles: Profiles, out_dir: Path) -> list[Path]:
    return [
        mixes(profiles, out_dir / "mixes.png"),
        map_panels(profiles, out_dir / "map.png"),
        biplot(profiles, out_dir / "biplot.png"),
    ]
