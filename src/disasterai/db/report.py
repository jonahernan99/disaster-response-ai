"""The index benchmark as ``results.json``, a figure and a Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

from disasterai.db.bench import QUERIES

TITLES = {
    "hazard_period": "Floods, Apr-Jun 2022",
    "near_town": "Within 30 km of Mocoa",
    "municipality_history": "Latest 20 in Medellín",
    "text_search": "'avenida torrencial' in notes",
    "monthly_counts": "Monthly counts (control)",
}


def _ms(value: float) -> str:
    return f"{value:,.2f}" if value < 10 else f"{value:,.0f}"


def ratio(value: float) -> str:
    """``×15`` from 10 up, ``×1.1`` below: more digits than that is noise between runs."""
    return f"×{value:,.0f}" if value >= 10 else f"×{value:.1f}"


def _size(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} MB"


def figure(results: dict, path: Path) -> Path:
    """Dot plot: median execution time without and with the indexes, log scale."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    from disasterai.analytics.figures import BLUE, ORANGE, TEXT, TEXT_2, _save, _style, plt

    queries = results["queries"]
    fig, ax = plt.subplots(figsize=(7.5, 0.62 * len(queries) + 1.2))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    for row, query in enumerate(reversed(queries)):
        without, with_ = query["without"]["median_ms"], query["with"]["median_ms"]
        ax.plot([with_, without], [row, row], color="#cccccc", linewidth=2, zorder=1)
        ax.scatter([without], [row], s=64, color=ORANGE, edgecolor="white", linewidth=2, zorder=2)
        ax.scatter([with_], [row], s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(
            ratio(query["speedup"]),
            (max(without, with_), row),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(queries)))
    ax.set_yticklabels([TITLES.get(q["name"], q["name"]) for q in reversed(queries)], color=TEXT)
    ax.set_xlabel("median execution time, ms (log scale)", fontsize=9, color=TEXT_2)
    low = min(q["with"]["median_ms"] for q in queries)
    high = max(q["without"]["median_ms"] for q in queries)
    ax.set_xlim(low / 2, high * 6)
    ax.scatter([], [], s=64, color=ORANGE, label="no secondary index")
    ax.scatter([], [], s=64, color=BLUE, label="with indexes")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )
    ax.set_title(
        f"Same query, same {results['events']:,} events: what each index buys",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    return _save(fig, path)


def markdown(results: dict) -> str:
    by_name = {q.name: q for q in QUERIES}
    lines = [
        "# Module 2: indexes and query plans",
        "",
        f"PostgreSQL {results['server_version']} with PostGIS, {results['events']:,} events "
        f"({_size(results['table_bytes'])} of table data), one laptop. Each query ran "
        f"{results['repeat']} times after two warm-up runs, without the secondary indexes of "
        "[`indexes.sql`](../../src/disasterai/db/indexes.sql) and then with them. Times are "
        "PostgreSQL's own execution time from `EXPLAIN (ANALYZE, BUFFERS)`, with the table "
        "already in memory, so they measure the work each plan does, not the disk. Generated "
        "by `disasterai db bench`; numbers vary between runs and machines, the ratios much less.",
        "",
        "![Median execution time without and with indexes](figures/indexes.png)",
        "",
        "| Question | Without: plan | ms (median) | With: plan | ms (median) | Speed-up |",
        "|---|---|---:|---|---:|---:|",
    ]
    for query in results["queries"]:
        without, with_ = query["without"], query["with"]
        cells = [
            query["question"],
            ", ".join(without["scans"]),
            _ms(without["median_ms"]),
            ", ".join(with_["scans"]),
            _ms(with_["median_ms"]),
            ratio(query["speedup"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Quartiles and buffer counts are in [`results.json`](results.json).",
        "",
        "## What the indexes cost",
        "",
        "| Index | Kind | Build (ms) | Size |",
        "|---|---|---:|---:|",
    ]
    kinds = {
        "event_hazard_start_idx": "B-tree",
        "event_geom_idx": "GiST (PostGIS)",
        "event_admin2_start_idx": "B-tree",
        "event_description_es_idx": "GIN, partial (Colombia)",
    }
    for name, index in results["indexes"].items():
        lines.append(
            f"| `{name}` | {kinds.get(name, '')} | {index['build_ms']:,.0f} | "
            f"{_size(index['bytes'])} |"
        )
    write = results["write_ms"]
    total = sum(index["bytes"] for index in results["indexes"].values())
    build = {name: index["build_ms"] for name, index in results["indexes"].items()}
    slowest = max(build, key=build.get)
    slowest_label = f"`{slowest}`"
    lines += [
        "",
        f"Together they take {_size(total)}, against {_size(results['table_bytes'])} of table "
        f"data. Inserting all {results['events']:,} events into an empty copy of the table "
        f"takes {write['without']:,.0f} ms with only the primary key and "
        f"{write['with']:,.0f} ms with the {len(results['indexes'])} indexes (median of three, "
        "rolled back): every index is maintained on every write. "
        f"The {slowest_label} index takes the longest to build ({build[slowest]:,.0f} of "
        f"{sum(build.values()):,.0f} ms), and is worth it only because searching the notes "
        "without it parses every one of them.",
        "",
        "## Reading the plans",
        "",
    ]
    notes = {
        "hazard_period": (
            "a two-column B-tree on (hazard, start_date) turns a full scan into a range scan; "
            "equality column first, range column second."
        ),
        "near_town": (
            "without an index PostGIS computes the geodesic distance to all events with a "
            "point; the GiST index first keeps only points whose bounding box is near Mocoa."
        ),
        "municipality_history": (
            "PostgreSQL does not index foreign keys by itself. With (country_code, "
            "admin2_code, start_date) the plan reads the 20 newest rows straight from the "
            "index, already in order, and stops: no sort."
        ),
        "text_search": (
            "without the index every note is parsed into a tsvector at query time. The GIN "
            "index only works because the query repeats its expression exactly "
            "(`to_tsvector('spanish', coalesce(description, ''))`) and its condition "
            "(`country_code = 'CO'`); the phrase is then rechecked on the matching rows."
        ),
        "monthly_counts": (
            "a question about every row gains almost nothing: at best the planner reads the "
            "smaller (hazard, start_date) index instead of the table. Indexes help selective "
            "queries."
        ),
    }
    for query in results["queries"]:
        question = by_name[query["name"]].question if query["name"] in by_name else query["name"]
        lines.append(f"- **{question}:** {notes.get(query['name'], '')}")
    return "\n".join(lines) + "\n"


def write_report(results: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    figure(results, out_dir / "figures" / "indexes.png")
    path = out_dir / "README.md"
    path.write_text(markdown(results), encoding="utf-8")
    return path
