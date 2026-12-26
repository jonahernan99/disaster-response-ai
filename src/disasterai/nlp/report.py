"""The crisis-text report: results.json, two figures and README.md (aggregates only: no tweet
is quoted, for the authors' privacy and the dataset's licence)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from disasterai.nlp.baseline import Evaluation
from disasterai.nlp.humaid import LABELS

# Names of disasters in HumAID that a model could learn as words.
DISASTER_NAMES = frozenset(
    [
        "irma",
        "harvey",
        "maria",
        "matthew",
        "florence",
        "dorian",
        "idai",
        "kerala",
        "kaikoura",
        "ecuador",
        "puebla",
        "maryland",
        "midwest",
    ]
)
REQUESTS = "requests_or_urgent_needs"


def _name(label: str) -> str:
    return LABELS.get(label, label)


def results(evaluation: Evaluation) -> dict:
    return asdict(evaluation)


def _off_diagonal(res: dict) -> list[dict]:
    return confusions(res, count=len(res["labels"]) ** 2)


def confusions(res: dict, count: int = 3) -> list[dict]:
    """The largest off-diagonal cells, as shares of the true category."""
    matrix = np.array(res["confusion"], dtype=float)
    totals = matrix.sum(axis=1, keepdims=True)
    shares = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
    np.fill_diagonal(shares, 0)
    order = np.argsort(-shares, axis=None)[:count]
    labels = res["labels"]
    return [
        {
            "true": labels[i],
            "predicted": labels[j],
            "share": float(shares[i, j]),
            "tweets": int(matrix[i, j]),
        }
        for i, j in (np.unravel_index(k, shares.shape) for k in order)
    ]


def per_class_figure(res: dict, path: Path) -> Path:
    from disasterai.analytics.figures import BLUE, GRID, TEXT, TEXT_2, _save, _style, plt

    items = sorted(res["per_class"].items(), key=lambda item: item[1]["f1"])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(items) + 1.3))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    values = [v["f1"] for _, v in items]
    ax.barh(range(len(items)), values, height=0.6, color=BLUE)
    for i, (_, v) in enumerate(items):
        ax.annotate(
            f"{v['f1']:.2f}  ({v['support']:,} tweets)",
            (v["f1"], i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([_name(k) for k, _ in items], fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("F1 on the test split", fontsize=9, color=TEXT_2)
    ax.set_title(
        "Linear baseline: F1 by humanitarian category", loc="left", fontsize=10, color=TEXT
    )
    return _save(fig, path)


def confusion_figure(res: dict, path: Path) -> Path:
    from matplotlib.colors import LinearSegmentedColormap

    from disasterai.analytics.figures import SURFACE, TEXT, TEXT_2, _save, plt

    matrix = np.array(res["confusion"], dtype=float)
    shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    names = [_name(label) for label in res["labels"]]
    ramp = LinearSegmentedColormap.from_list("blues", ["#f5f9fe", "#257de0", "#0d3b73"])
    fig, ax = plt.subplots(figsize=(9, 7.5))
    fig.patch.set_facecolor(SURFACE)
    ax.imshow(shares, cmap=ramp, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if shares[i, j] >= 0.01:
                ax.annotate(
                    f"{shares[i, j]:.0%}",
                    (j, i),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if shares[i, j] >= 0.45 else TEXT,
                )
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8, color=TEXT)
    ax.set_xlabel("predicted category", fontsize=9, color=TEXT_2)
    ax.set_ylabel("true category", fontsize=9, color=TEXT_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        "Where each category goes (share of its test tweets; cells under 1% left blank)",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    return _save(fig, path)


def _ci(values: list[float]) -> str:
    return f"{values[0]:.3f}-{values[1]:.3f}"


def markdown(res: dict) -> str:
    test, majority, ci = res["test"], res["majority"], res["intervals"]
    chosen = res["chosen"]
    counts = res["counts"]
    dup = res["near_duplicates"]
    lines = [
        "# Module 5 (started early): sorting crisis tweets into humanitarian categories",
        "",
        "During a disaster, thousands of messages a day mix requests for help, damage "
        "reports, warnings and sympathy. A classifier that sorts them lets responders read "
        "the requests first. This is the linear baseline that the transformer models of the "
        "NLP course will have to beat. Generated by `disasterai crisis-text`; the course "
        "comes in the next term, and this is a head start, not coursework.",
        "",
        f"**Data.** [HumAID](https://huggingface.co/datasets/QCRI/HumAID-all) (Alam et al., "
        "ICWSM 2021): English tweets from 19 disasters of 2016-2019, labelled with ten "
        "humanitarian categories, CC BY-NC-SA 4.0. The authors' split is kept: "
        f"{counts['train']:,} tweets to train, {counts['validation']:,} to choose settings, "
        f"{counts['test']:,} to test once. No tweet is copied into this repository or quoted "
        "here.",
        "",
        f"**Leakage check.** Retweets and copies with another short link can sit on both "
        f"sides of a split. Reduced to their words, {dup['test in train']} test tweets have "
        f"a copy in training, {dup['test in validation']} in validation, and "
        f"{dup['validation in train']} validation tweets one in training: the release is "
        "already deduplicated.",
        "",
        "**Model.** TF-IDF of word 1-2-grams"
        + (" and character 2-5-grams" if chosen["features"] == "words + characters" else "")
        + f", linear SVM (C = {chosen['cost']}, class weighting: {chosen['class_weight']}), "
        "chosen among 16 settings by macro F1 on the validation split and refitted on train "
        "+ validation. Macro F1 weighs every category equally, so the rare ones (requests, "
        "missing people) count as much as the common ones; the paper's weighted F1 is shown "
        "too.",
        "",
        "## Test split",
        "",
        "| Model | Accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|",
        f"| Most frequent category | {majority['accuracy']:.3f} | {majority['macro_f1']:.3f} | "
        f"{majority['weighted_f1']:.3f} |",
        f"| TF-IDF + linear SVM | {test['accuracy']:.3f} | {test['macro_f1']:.3f} "
        f"({_ci(ci['macro_f1'])}) | {test['weighted_f1']:.3f} ({_ci(ci['weighted_f1'])}) |",
        "",
        "In brackets: 95% bootstrap intervals over test tweets.",
        "",
        "## By category",
        "",
        "| Category | Precision | Recall | F1 | Test tweets |",
        "|---|---:|---:|---:|---:|",
    ]
    items = sorted(res["per_class"].items(), key=lambda item: -item[1]["f1"])
    for label, s in items:
        lines.append(
            f"| {_name(label)} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} | "
            f"{s['support']:,} |"
        )
    best, worst = items[0], items[-1]
    lines += [
        "",
        f"From {_name(best[0])} (F1 {best[1]['f1']:.2f}) down to {_name(worst[0])} "
        f"(F1 {worst[1]['f1']:.2f}).",
        "",
        "![F1 by category](figures/per_class.png)",
        "",
        "**The largest confusions**, as shares of the true category:",
        "",
    ]
    for c in confusions(res):
        lines.append(
            f"- {_name(c['true'])} read as {_name(c['predicted'])}: {c['share']:.0%} "
            f"({c['tweets']:,} tweets)"
        )
    if REQUESTS in res["per_class"]:
        requests = res["per_class"][REQUESTS]
        worst_for = max(
            (c for c in _off_diagonal(res) if c["true"] == REQUESTS), key=lambda c: c["share"]
        )
        lines += [
            "",
            f"**Requests or urgent needs is the category responders most need to see, and one "
            f"of the hardest**: F1 {requests['f1']:.2f}, recall {requests['recall']:.2f}. "
            f"{worst_for['share']:.0%} of requests are read as {_name(worst_for['predicted'])}"
            ": both speak of help, and word counts alone separate asking for help from "
            "offering it poorly.",
        ]
    lines += [
        "",
        "![Confusion matrix](figures/confusion.png)",
        "",
        "## What the model relies on",
        "",
        "The word features with the largest weight for each category (after normalization: "
        "`httpurl` stands for a link, `atuser` for a user name):",
        "",
        "| Category | Words |",
        "|---|---|",
    ]
    for label, words in res["terms"].items():
        lines.append(f"| {_name(label)} | {', '.join(words)} |")
    named = sorted(
        {w for words in res["terms"].values() for w in words if set(w.split()) & DISASTER_NAMES}
    )
    if named:
        lines += [
            "",
            "Most weights are words any responder would pick. Some name disasters in the data "
            f"({', '.join(named)}): the model has learned those disasters, and that part will "
            "not carry over to a new one.",
        ]
    lines += [
        "",
        "## Validation split (setting choice)",
        "",
        "| Features | Class weighting | Best C | Macro F1 | Weighted F1 |",
        "|---|---|---:|---:|---:|",
    ]
    groups: dict[tuple[str, str], dict] = {}
    for row in res["validation"]:
        key = (row["features"], row["class_weight"])
        if key not in groups or row["macro_f1"] > groups[key]["macro_f1"]:
            groups[key] = row
    for (features, weight), row in groups.items():
        lines.append(
            f"| {features} | {weight} | {row['cost']} | {row['macro_f1']:.3f} | "
            f"{row['weighted_f1']:.3f} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- English only. The project's plan is a cross-lingual test on Spanish messages, "
        "hand-labelled for that purpose; HumAID has no Spanish or French tweets.",
        "- The published split mixes the 19 disasters, and the release does not say which "
        "disaster a tweet comes from, so this measures tweets from known disasters, not a new "
        "one. A model in use meets a new disaster with new place names and hashtags.",
        "- Tweets from 2016-2019; the platform and the way people write have changed since.",
        "- A bag of words ignores word order and negation; that is what the next models are for.",
    ]
    return "\n".join(lines) + "\n"


def write_report(evaluation: Evaluation, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = results(evaluation)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    figures = out_dir / "figures"
    per_class_figure(res, figures / "per_class.png")
    confusion_figure(res, figures / "confusion.png")
    path = out_dir / "README.md"
    path.write_text(markdown(res), encoding="utf-8")
    return path
