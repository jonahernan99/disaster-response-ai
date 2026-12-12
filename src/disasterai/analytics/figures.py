"""Static figures (PNG) for the analytics report.

Colours come from the reference data-viz palette: blue and orange as the first two
categorical slots, a blue <-> red diverging pair with a grey midpoint, recessive grey grid and
axes, and text in text colours rather than series colours. One value axis per panel; related
series are shown as small multiples instead of sharing a second axis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from disasterai.analytics.questions import MONTHS  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"
RED = "#ec4647"
MID_GREY = "#efefef"
LA_NINA_BAND = "#cce3fd"
EL_NINO_BAND = "#fbd9d9"

LABELS = {
    "flood": "Floods",
    "mass_movement": "Landslides and mass movements",
    "storm": "Storms",
    "wildfire": "Wildfires",
    "structural_fire": "Structural fires",
}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def seasonality(result: dict, path: Path) -> Path:
    hazards = list(result["hazards"])
    fig, axes = plt.subplots(len(hazards), 1, figsize=(7.5, 2.0 * len(hazards)), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(12)
    for ax, hazard in zip(np.atleast_1d(axes), hazards, strict=True):
        data = result["hazards"][hazard]
        _style(ax)
        ax.bar(x, data["ratio"], width=0.6, color=BLUE)
        ax.axhline(1.0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_ylim(0, max(3.0, max(data["ratio"]) * 1.1))
        ax.set_title(
            f"{LABELS.get(hazard, hazard)} (n = {data['n']:,})",
            loc="left",
            fontsize=10,
            color=TEXT,
        )
        ax.set_ylabel("× expected", fontsize=9, color=TEXT_2)
    axes[0].annotate(
        "dashed line: as many events as the month's days predict",
        xy=(1.0, 1.0),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8,
        color=TEXT_2,
    )
    axes[-1].set_xticks(x, MONTHS)
    years = result["years"]
    fig.suptitle(
        f"Events per month relative to month length, Colombia {years[0]}-{years[1]}",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, path)


def regions(result: dict, path: Path) -> Path:
    residuals = np.asarray(result["adjusted_residuals"], dtype=float)
    limit = max(4.0, float(np.abs(residuals).max()))
    cmap = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE, MID_GREY, RED])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    fig.patch.set_facecolor(SURFACE)
    image = ax.imshow(residuals, cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    ax.set_xticks(range(len(result["hazards"])), [LABELS.get(h, h) for h in result["hazards"]])
    ax.set_yticks(range(len(result["regions"])), result["regions"])
    ax.tick_params(colors=TEXT, labelsize=9, length=0)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (row, col), value in np.ndenumerate(residuals):
        ax.text(col, row, f"{value:+.0f}", ha="center", va="center", fontsize=8, color=TEXT)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.ax.tick_params(labelsize=8, colors=TEXT_2)
    bar.outline.set_visible(False)
    bar.set_label(
        "adjusted residual\nred: more than expected\nblue: fewer", fontsize=8, color=TEXT_2
    )
    ax.set_title(
        f"Hazard mix by natural region (Cramér's V = {result['cramers_v']:.2f}, "
        f"n = {result['n']:,})",
        loc="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, path)


def impacts(result: dict, path: Path) -> Path:
    groups = result["groups"]
    fig, ax = plt.subplots(figsize=(7.5, 0.7 * len(groups) + 1.4))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = np.arange(len(groups))[::-1]
    for row, median, p90 in zip(y, result["medians"], result["p90"], strict=True):
        ax.plot([median + 1, p90 + 1], [row, row], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(median + 1, row, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE)
        ax.plot(p90 + 1, row, "|", color=BLUE, markersize=12, markeredgewidth=2)
    ax.set_xscale("log")
    ticks = [1, 2, 6, 11, 21, 51, 101, 201, 501, 1001]
    ax.set_xticks(ticks, [str(t - 1) for t in ticks])
    ax.set_yticks(
        y,
        [
            f"{LABELS.get(g, g)}\n{share:.0%} report 0 people"
            for g, share in zip(groups, result["zero_share"], strict=True)
        ],
    )
    ax.tick_params(axis="y", colors=TEXT)
    ax.set_xlabel("people affected per event (log scale)", fontsize=9, color=TEXT_2)
    ax.set_title(
        "People affected per event: median (dot) to 90th percentile (bar)",
        loc="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, path)


def _phase_bands(ax, months: list[str], phase: list[str]) -> None:
    colours = {"la_nina": LA_NINA_BAND, "el_nino": EL_NINO_BAND}
    for i, label in enumerate(phase):
        if label in colours:
            ax.axvspan(i - 0.5, i + 0.5, color=colours[label], linewidth=0)


def enso(result: dict, path: Path) -> Path:
    months, phase = result["months"], result["phase"]
    x = np.arange(len(months))
    series = result["series"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    panels = [
        (axes[0], result["oni"], TEXT, "Oceanic Niño Index (°C)"),
        (
            axes[1],
            series["wet"]["anomaly"],
            BLUE,
            f"Floods and landslides vs. usual for the month "
            f"(Spearman with ONI {series['wet']['spearman']:+.2f})",
        ),
        (
            axes[2],
            series["wildfire"]["anomaly"],
            ORANGE,
            f"Wildfires vs. usual for the month "
            f"(Spearman with ONI {series['wildfire']['spearman']:+.2f})",
        ),
    ]
    for ax, values, colour, title in panels:
        _style(ax)
        _phase_bands(ax, months, phase)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.plot(x, values, color=colour, linewidth=2)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    axes[1].set_ylabel("log ratio", fontsize=9, color=TEXT_2)
    axes[2].set_ylabel("log ratio", fontsize=9, color=TEXT_2)
    years = sorted({m[:4] for m in months})
    starts = [months.index(f"{year}-01") for year in years if f"{year}-01" in months]
    axes[-1].set_xticks(starts, [months[i][:4] for i in starts])
    axes[0].annotate(
        "shading: La Niña (blue), El Niño (red), by NOAA's five-season rule",
        xy=(1.0, 1.02),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8,
        color=TEXT_2,
    )
    fig.suptitle(
        "El Niño / La Niña and monthly emergencies in Colombia",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, path)


def all_figures(results: dict, folder: Path) -> dict[str, Path]:
    return {
        "seasonality": seasonality(results["seasonality"], folder / "seasonality.png"),
        "regions": regions(results["regions"], folder / "regions.png"),
        "impacts": impacts(results["impacts"], folder / "impacts.png"),
        "enso": enso(results["enso"], folder / "enso.png"),
    }
