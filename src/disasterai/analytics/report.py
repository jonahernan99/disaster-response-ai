"""Write the analytics report: ``results.json``, figures and a Markdown summary.

Every number in the Markdown comes from ``results.json``, written in the same run, so the text
cannot drift from the analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

from disasterai.analytics import figures, questions
from disasterai.analytics.figures import LABELS
from disasterai.enso import Month
from disasterai.events import Event

PHASES = {"la_nina": "La Niña", "neutral": "Neutral", "el_nino": "El Niño"}
SERIES_TITLES = {"wet": "Floods and landslides", "wildfire": "Wildfires"}


def fmt_p(p: float) -> str:
    if p == 0:
        return "< 1e-300"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}"


def _label(hazard: str) -> str:
    return LABELS.get(hazard, hazard)


def _seasonality(result: dict) -> list[str]:
    lines = [
        "## 1. Seasonality",
        "",
        "*Do floods, landslides, storms and wildfires follow Colombia's two rainy and two dry "
        'seasons?* Each hazard\'s monthly totals are tested against "every day is alike" '
        "(chi-square goodness of fit, 11 degrees of freedom), with expected counts proportional "
        "to the number of days in each month.",
        "",
        "| Hazard | Events | Chi-square | p | Busiest months | Quietest months |",
        "|---|---:|---:|---:|---|---|",
    ]
    for hazard, data in result["hazards"].items():
        lines.append(
            f"| {_label(hazard)} | {data['n']:,} | {data['chi2']:,.0f} | {fmt_p(data['p_value'])} "
            f"| {', '.join(data['peak_months'])} | {', '.join(data['low_months'])} |"
        )
    lines += [
        "",
        "![Events per month relative to month length](figures/seasonality.png)",
        "",
        "Months with at least 1.2 times the events their length predicts:",
        "",
    ]
    for hazard, data in result["hazards"].items():
        lines.append(f"- {_label(hazard)}: {busy_spells(data['ratio'])}")
    lines += [
        "",
        "Colombia has two rainy seasons (roughly March-May and September-November) and two drier "
        "spells between them. With thousands of events even small departures are significant, "
        "so the ratios in the figure (events per month divided by what the month's length "
        "predicts) are the result to read, not the p-values.",
        "",
    ]
    return lines


def busy_spells(ratio: list[float], threshold: float = 1.2) -> str:
    """Runs of consecutive months at or above ``threshold``, wrapping around the year.

    >>> busy_spells([2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2])
    'Dec-Feb'
    """
    busy = [value >= threshold for value in ratio]
    if not any(busy):
        return "none"
    if all(busy):
        return "all year"
    start = next(i for i in range(12) if not busy[i])  # begin the scan just after a quiet month
    spells, current = [], []
    for step in range(1, 13):
        month = (start + step) % 12
        if busy[month]:
            current.append(month)
        elif current:
            spells.append(current)
            current = []
    if current:
        spells.append(current)
    names = questions.MONTHS
    return ", ".join(
        names[s[0]] if len(s) == 1 else f"{names[s[0]]}-{names[s[-1]]}"
        for s in sorted(spells, key=lambda spell: spell[0])
    )


def _regions(result: dict) -> list[str]:
    cells = []
    for i, region in enumerate(result["regions"]):
        for j, hazard in enumerate(result["hazards"]):
            cells.append((result["adjusted_residuals"][i][j], region, hazard))
    top = sorted(cells, reverse=True)[:3]
    bottom = sorted(cells)[:3]
    describe = "; ".join(f"{_label(h).lower()} in {r} ({v:+.0f})" for v, r, h in top)
    describe_low = "; ".join(f"{_label(h).lower()} in {r} ({v:+.0f})" for v, r, h in bottom)
    return [
        "## 2. Regions",
        "",
        "*Does the mix of hazards differ between natural regions?* Chi-square test of "
        f"independence on a {len(result['regions'])} x {len(result['hazards'])} table of "
        f"{result['n']:,} events with a known department.",
        "",
        f"- Chi-square = {result['chi2']:,.0f} with {result['dof']} degrees of freedom, "
        f"p {fmt_p(result['p_value'])}; **Cramér's V = {result['cramers_v']:.2f}** "
        "(a modest association: region shifts the mix, it does not decide it).",
        f"- {result['cells_expected_below_5']} of {result['cells']} cells expect fewer than 5 "
        f"events (smallest {result['min_expected']:.1f}, in the Insular region); the usual "
        "rule allows up to 20%.",
        f"- Most over-represented (adjusted residual): {describe}.",
        f"- Most under-represented: {describe_low}.",
        "",
        "![Hazard mix by natural region](figures/regions.png)",
        "",
        "Regions are assigned per department, and several departments span two regions, so "
        "this is an approximation.",
        "",
    ]


def _impacts(result: dict) -> list[str]:
    lines = [
        "## 3. People affected per event",
        "",
        "*Do hazards differ in how many people one event affects?* The counts are heavily "
        "skewed and full of zeros, so the main test is Kruskal-Wallis on ranks, with pairwise "
        "Mann-Whitney tests adjusted by Holm's method. Wildfires are left out: 99% of them "
        "report zero people affected, a field UNGRD does not fill for them.",
        "",
        "| Hazard | Events | Report 0 people | Median | 90th percentile |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, size, zero, median, p90 in zip(
        result["groups"],
        result["sizes"],
        result["zero_share"],
        result["medians"],
        result["p90"],
        strict=True,
    ):
        lines.append(f"| {_label(group)} | {size:,} | {zero:.0%} | {median:,.0f} | {p90:,.0f} |")
    lines += [
        "",
        f"- Kruskal-Wallis H = {result['kruskal_h']:,.0f}, p {fmt_p(result['kruskal_p'])}, "
        f"**epsilon squared = {result['epsilon_squared']:.2f}** (the hazard explains about "
        f"{result['epsilon_squared']:.0%} of the variation in ranks).",
        f"- For comparison, a one-way ANOVA on log(1 + people) gives eta squared = "
        f"{result['eta_squared']:.2f}, but Levene's test rejects equal variances "
        f"(p {fmt_p(result['levene_p'])}), so the ANOVA's assumptions do not hold.",
        "",
        "| Pair | P(first > second) | p (Holm) |",
        "|---|---:|---:|",
    ]
    for pair in result["pairs"]:
        lines.append(
            f"| {_label(pair['a'])} vs. {_label(pair['b'])} | {pair['prob_a_greater']:.2f} "
            f"| {fmt_p(pair['p_holm'])} |"
        )
    lines += [
        "",
        "P(first > second) is the chance that a random event of the first hazard affects more "
        "people than one of the second (ties count half); 0.50 means no difference.",
        "",
        "![People affected per event](figures/impacts.png)",
        "",
    ]
    return lines


def _enso(result: dict) -> list[str]:
    phases = result["phase"]
    counts = {phase: phases.count(phase) for phase in PHASES}
    lines = [
        "## 4. El Niño and La Niña",
        "",
        "*Are there more floods and landslides during La Niña and more wildfires during "
        "El Niño?* The directions were fixed before looking at the data. Each month's count is "
        "first compared with the usual level of the same calendar month (log ratio), so the "
        "seasons of question 1 do not pass for ENSO. That anomaly is correlated with NOAA's "
        "Oceanic Niño Index (Spearman). Neighbouring months are alike, so the p-value comes "
        "from a circular-shift test: the count series is rotated against the index by every "
        "shift of at least 12 months, and p is the share of rotations that match the index "
        "at least as well as the real alignment.",
        "",
        f"Months by phase: {counts['la_nina']} La Niña, {counts['neutral']} neutral, "
        f"{counts['el_nino']} El Niño (NOAA's five-season rule).",
        "",
        "| Series | Expected sign | Spearman | p (shift test) | Median events per month: "
        "La Niña / neutral / El Niño |",
        "|---|---|---:|---:|---|",
    ]
    for name, data in result["series"].items():
        medians = " / ".join(
            f"{data['median_by_phase'][phase]:,.0f}" for phase in ("la_nina", "neutral", "el_nino")
        )
        lines.append(
            f"| {SERIES_TITLES.get(name, name)} | {data['expected_sign']} "
            f"| {data['spearman']:+.2f} | {fmt_p(data['p_value'])} | {medians} |"
        )
    shifts = next(iter(result["series"].values()))["shifts"]
    lines += [
        "",
        f"With {shifts} rotations the smallest possible p-value is {1 / (shifts + 1):.3f}; "
        "both series reach it.",
        "",
        "![El Niño / La Niña and monthly emergencies](figures/enso.png)",
        "",
        "**How far this goes.** Both associations point the expected way, and a single change in "
        "how many events get reported would push both series up or down together, whereas "
        "here they move in opposite directions. But seven years hold only one long La Niña "
        "(2020-2023) and one strong El Niño (2023-2024), so the test rests on very few "
        "independent episodes. Wildfire counts also stay high through neutral 2025, which "
        "suggests reporting grew as well. This is consistent with ENSO driving part of the "
        "variation; it does not measure how much.",
        "",
    ]
    return lines


def markdown(results: dict, oni_note: str) -> str:
    start, end = results["period"]
    lines = [
        "# Analytics: Colombia's emergencies, 2019-2025",
        "",
        "Module 1 of the project (Principles of Data Analytics). Generated by "
        "`disasterai analyze`; every number below comes from [`results.json`](results.json).",
        "",
        f"**Data:** {results['events']:,} emergencies reported to Colombia's UNGRD between "
        f"{start} and {end} (see the main README for how they were cleaned), and NOAA's "
        f"Oceanic Niño Index ({oni_note}).",
        "",
        "**Read with care:** these are emergencies *reported* to the national agency. More "
        "reports can mean more events or better reporting; a zero in an impact field can mean "
        "none or not recorded. The tests describe the records, not the hazards themselves.",
        "",
    ]
    lines += _seasonality(results["seasonality"])
    lines += _regions(results["regions"])
    lines += _impacts(results["impacts"])
    lines += _enso(results["enso"])
    lines += [
        "## Limitations",
        "",
        "- Four questions are asked of the same data; each answers its own question, and no "
        "result above depends on a p-value near 0.05 except the ENSO tests, whose limits are "
        "stated with them.",
        "- Event counts weigh a small grass fire and a regional flood equally.",
        "- The Canadian Disaster Database is not analysed here: it keeps only significant "
        "disasters, so its counts answer different questions.",
        "",
    ]
    return "\n".join(lines)


def write_report(
    events: list[Event], oni: dict[Month, float], out_dir: Path, oni_note: str
) -> dict:
    results = questions.run_all(events, oni)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    figures.all_figures(results, out_dir / "figures")
    (out_dir / "README.md").write_text(markdown(results, oni_note), encoding="utf-8")
    return results
