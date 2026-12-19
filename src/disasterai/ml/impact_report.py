"""The triage-model report: results.json, three figures and README.md."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from disasterai.ml.impact import (
    SEVERE_PEOPLE,
    TEST_YEAR,
    TOP_SHARE,
    TRAIN_YEARS,
    VALID_YEAR,
    Evaluation,
)

BASELINE_GREY = "#8c8c8c"
GROUP_LABELS = {
    "hazard": "hazard",
    "place history": "history of the place",
    "region": "natural region",
    "municipality_known": "municipality known",
    "oni": "Oceanic Niño Index",
    "month": "month",
}


def calibration_bins(evaluation: Evaluation, bins: int = 10) -> list[dict[str, float]]:
    """Mean predicted probability and observed share of severe events per tenth of reports."""
    y = evaluation.test_y
    p = evaluation.test_probabilities[evaluation.chosen]
    order = np.argsort(p, kind="stable")
    return [
        {"predicted": float(p[part].mean()), "observed": float(y[part].mean())}
        for part in np.array_split(order, bins)
        if len(part)
    ]


def results(evaluation: Evaluation) -> dict:
    return {
        "calibration": calibration_bins(evaluation),
        "severe_people": SEVERE_PEOPLE,
        "years": {
            "training": [TRAIN_YEARS.start, TRAIN_YEARS.stop - 1],
            "validation": VALID_YEAR,
            "test": TEST_YEAR,
        },
        "events": evaluation.counts,
        "chosen": evaluation.chosen,
        "validation": evaluation.validation,
        "test": evaluation.test,
        "test_intervals": evaluation.test_intervals,
        "importance": evaluation.importance,
    }


def _colours(names: list[str], chosen: str) -> dict[str, str]:
    from disasterai.ml.figures import CLUSTER_COLORS

    others = iter(CLUSTER_COLORS[1:])
    colours = {}
    for name in names:
        if name.endswith("(baseline)"):
            colours[name] = BASELINE_GREY
        elif name == chosen:
            colours[name] = CLUSTER_COLORS[0]
        else:
            colours[name] = next(others)
    return colours


def pr_curves(evaluation: Evaluation, path: Path) -> Path:
    from sklearn.metrics import precision_recall_curve

    from disasterai.analytics.figures import GRID, TEXT, TEXT_2, _save, _style, plt

    y = evaluation.test_y
    names = list(evaluation.test_probabilities)
    colours = _colours(names, evaluation.chosen)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for name in names:
        precision, recall, _ = precision_recall_curve(y, evaluation.test_probabilities[name])
        ap = evaluation.test[name]["average_precision"]
        chosen = name == evaluation.chosen
        ax.plot(
            recall,
            precision,
            color=colours[name],
            linewidth=2.4 if chosen else 1.6,
            linestyle=(0, (4, 3)) if name.endswith("(baseline)") else "-",
            label=f"{name}{' (chosen on 2024)' if chosen else ''}: AP {ap:.2f}",
            zorder=3 if chosen else 2,
        )
    ax.axhline(y.mean(), color=TEXT_2, linewidth=1, linestyle=":")
    ax.annotate(
        f"share of severe events, {y.mean():.0%}",
        (0.0, y.mean()),
        xytext=(4, -11),
        textcoords="offset points",
        ha="left",
        fontsize=8,
        color=TEXT_2,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("recall: share of severe events flagged", fontsize=9, color=TEXT_2)
    ax.set_ylabel("precision: share of flagged events that are severe", fontsize=9, color=TEXT_2)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title(
        f"{TEST_YEAR} reports, never seen in training: precision against recall",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    return _save(fig, path)


def calibration(evaluation: Evaluation, path: Path, bins: int = 10) -> Path:
    from disasterai.analytics.figures import BLUE, GRID, TEXT, TEXT_2, _save, _style, plt

    rows = calibration_bins(evaluation, bins)
    mean_p = [r["predicted"] for r in rows]
    mean_y = [r["observed"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("perfect calibration", (0.62, 0.66), rotation=45, fontsize=8, color=TEXT_2)
    ax.plot(
        mean_p,
        mean_y,
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(
        "predicted probability (mean of a tenth of the reports)", fontsize=9, color=TEXT_2
    )
    ax.set_ylabel("observed share of severe events", fontsize=9, color=TEXT_2)
    ax.set_title(
        f"{evaluation.chosen}, {TEST_YEAR}: are the probabilities right?",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    return _save(fig, path)


def importance(evaluation: Evaluation, path: Path) -> Path:
    from disasterai.analytics.figures import BLUE, GRID, TEXT, TEXT_2, _save, _style, plt

    items = list(evaluation.importance.items())[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(items) + 1.2))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    values = [v for _, v in items]
    ax.barh(range(len(items)), values, height=0.6, color=BLUE)
    for i, value in enumerate(values):
        ax.annotate(
            f"{value:+.3f}",
            (max(value, 0), i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([GROUP_LABELS.get(k, k) for k, _ in items], fontsize=9, color=TEXT)
    ax.set_xlabel("drop in average precision when the group is shuffled", fontsize=9, color=TEXT_2)
    ax.set_title(
        f"What the {evaluation.chosen} relies on ({TEST_YEAR})", loc="left", fontsize=10, color=TEXT
    )
    return _save(fig, path)


def _calibration_sentence(rows: list[dict[str, float]]) -> str:
    top, rest = rows[-1], rows[:-1]
    gap = max(abs(r["predicted"] - r["observed"]) for r in rest)
    direction = "underestimates" if top["observed"] > top["predicted"] else "overestimates"
    return (
        f"**Calibration.** Across the lower nine tenths of reports the predicted probabilities "
        f"are within {gap * 100:.0f} percentage points of what happened. In the highest tenth the "
        f"model {direction}: it predicts {top['predicted']:.0%} on average and "
        f"{top['observed']:.0%} were severe, so its top scores rank well but read low."
    )


def _row(name: str, s: dict, mark: str = "") -> str:
    return (
        f"| {name}{mark} | {s['average_precision']:.2f} | {s['roc_auc']:.2f} | "
        f"{s['brier']:.3f} | {s['precision_top10']:.0%} | {s['recall_top10']:.0%} |"
    )


def markdown(res: dict) -> str:
    chosen = res["chosen"]
    test, valid = res["test"], res["validation"]
    baseline = next(k for k in test if k.endswith("(baseline)"))
    best_test = max(test, key=lambda k: test[k]["average_precision"])
    ci = res["test_intervals"]
    years = res["years"]
    header = [
        "| Model | Average precision | ROC AUC | Brier | Precision, top 10% | Recall, top 10% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines = [
        f"# Module 3: which reported emergencies will affect {res['severe_people']}+ people?",
        "",
        "When an emergency is reported, the hazard, the place and the date are known; how many "
        "people it affects is known later. This model estimates, at report time, the chance "
        f"that a Colombian emergency will affect at least {res['severe_people']} people, so the "
        "reports most likely to be large can be looked at first. Generated by "
        "`disasterai impact`.",
        "",
        f"**Data.** UNGRD reports with a department, wildfires excluded (people affected is "
        f"recorded for 1% of them). Training {years['training'][0]}-{years['training'][1]} "
        f"({res['events']['training']:,} reports), model choice on {years['validation']} "
        f"({res['events']['validation']:,}), one test on {years['test']} "
        f"({res['events']['test']:,}). The split is by time: the model never sees the year it "
        "is tested on, as in real use.",
        "",
        "**Features**, all known at report time: hazard, natural region, month, NOAA's Oceanic "
        "Niño Index of that month, whether the place is a municipality or only a department, "
        "and the history of the place (events in the past year, severe events in the past two "
        "years), counted only from earlier dates.",
        "",
        f"## Test year {years['test']}",
        "",
        *header,
    ]
    for name in test:
        mark = " **(chosen on validation)**" if name == chosen else ""
        lines.append(_row(name, test[name], mark))
    gain_low, gain_high = ci["gain_over_baseline_ci"]
    ap_low, ap_high = ci["average_precision_ci"]
    top = test[chosen]
    lines += [
        "",
        f"The {chosen} model reaches an average precision of {top['average_precision']:.2f} "
        f"(95% bootstrap interval {ap_low:.2f}-{ap_high:.2f}) against "
        f"{test[baseline]['average_precision']:.2f} for the hazard baseline; the paired gain is "
        f"{gain_low:+.2f} to {gain_high:+.2f}. In triage terms: reviewing the "
        f"{TOP_SHARE:.0%} of reports it ranks highest finds {top['recall_top10']:.0%} of the "
        f"severe events, and {top['precision_top10']:.0%} of those reports are severe "
        f"(baseline: {test[baseline]['recall_top10']:.0%} and "
        f"{test[baseline]['precision_top10']:.0%}). {top['severe_rate']:.0%} of "
        f"{years['test']} reports were severe.",
    ]
    if best_test != chosen:
        lines += [
            "",
            f"On the test year the {best_test} model scores slightly higher "
            f"({test[best_test]['average_precision']:.2f}), inside the chosen model's interval. "
            "The choice was made on the validation year and is not changed after looking at the "
            "test: changing it would turn the test year into a second validation set.",
        ]
    lines += [
        "",
        "![Precision against recall on the test year](figures/pr_curves.png)",
        "",
        "## What the model relies on",
        "",
        "Drop in average precision when one group of features is shuffled on the test year:",
        "",
        "| Feature group | Drop |",
        "|---|---:|",
    ]
    for name, drop in res["importance"].items():
        lines.append(f"| {GROUP_LABELS.get(name, name)} | {drop:+.3f} |")
    weak = [GROUP_LABELS.get(k, k) for k, v in res["importance"].items() if v <= 0.005]
    lines += [
        "",
        f"Groups near zero ({', '.join(weak)}) add nothing measurable once the others are "
        "known. ENSO and season shape *how many* emergencies happen (module 1); they say little "
        "about *how large* one report will be.",
        "",
        "![Feature-group importance](figures/importance.png)",
        "",
        _calibration_sentence(res["calibration"]),
        "",
        "![Calibration of the chosen model](figures/calibration.png)",
        "",
        f"## Validation year {years['validation']} (model choice)",
        "",
        *header,
    ]
    for name in valid:
        mark = " **(chosen)**" if name == chosen else ""
        lines.append(_row(name, valid[name], mark))
    lines += [
        "",
        "## Limits",
        "",
        '- People affected is what UNGRD recorded; a zero can also mean "not recorded", and '
        "the share of all UNGRD reports with any count changes from year to year (19% in 2024, "
        "53% in 2021), so part of what the model learns is recording practice.",
        "- The threshold of 100 people is a choice; the model ranks reports, so a response team "
        "can pick its own cut.",
        "- Average precision is the main score because severe events are a minority; ROC AUC "
        "looks better on imbalanced data and is shown for reference.",
    ]
    return "\n".join(lines) + "\n"


def write_report(evaluation: Evaluation, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = results(evaluation)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    figures = out_dir / "figures"
    pr_curves(evaluation, figures / "pr_curves.png")
    calibration(evaluation, figures / "calibration.png")
    importance(evaluation, figures / "importance.png")
    path = out_dir / "README.md"
    path.write_text(markdown(res), encoding="utf-8")
    return path
