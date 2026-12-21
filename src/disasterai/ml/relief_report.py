"""The relief-simulator report: results.json, three figures and README.md."""

from __future__ import annotations

import json
from pathlib import Path

from disasterai.ml.impact import SEVERE_PEOPLE
from disasterai.ml.relief import (
    HINDSIGHT,
    MINOR_DAYS,
    POLICIES,
    SEVERE_DAYS,
    TEST_YEAR,
    TRAIN_YEARS,
    VALID_YEAR,
)

AQUA = "#00b894"
BASELINE_GREY = "#8c8c8c"
FIRST_COME, HAZARD_CUT, TRIAGE_CUT, Q = POLICIES


def colours() -> dict[str, str]:
    from disasterai.analytics.figures import BLUE, ORANGE, TEXT_2

    return {
        FIRST_COME: BASELINE_GREY,
        HAZARD_CUT: ORANGE,
        TRIAGE_CUT: AQUA,
        Q: BLUE,
        HINDSIGHT: TEXT_2,
    }


def results(evaluations: list[dict], settings: dict) -> dict:
    return {
        "severe_people": SEVERE_PEOPLE,
        "severe_days": SEVERE_DAYS,
        "minor_days": MINOR_DAYS,
        "years": {
            "training": [TRAIN_YEARS.start, TRAIN_YEARS.stop - 1],
            "validation": VALID_YEAR,
            "test": TEST_YEAR,
        },
        "settings": settings,
        "by_teams": evaluations,
    }


def policies(res: dict, path: Path) -> Path:
    """Left: share of severe events reached; right: extra severe events over first come."""
    from disasterai.analytics.figures import GRID, TEXT, TEXT_2, _save, _style, plt

    rows = res["by_teams"]
    teams = [r["teams"] for r in rows]
    colour = colours()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax in (left, right):
        _style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks(teams)
        ax.set_xticklabels([str(t) for t in teams], fontsize=9, color=TEXT)
        ax.minorticks_off()
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("response teams", fontsize=9, color=TEXT_2)

    for name in [HINDSIGHT, *POLICIES]:
        values = [r["test"][name]["share_of_severe"] for r in rows]
        dashed = name in (HINDSIGHT, FIRST_COME)
        left.plot(
            teams,
            values,
            color=colour[name],
            linewidth=2.4 if name == Q else 1.8,
            linestyle=(0, (4, 3)) if dashed else "-",
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label="hindsight (upper bound)" if name == HINDSIGHT else name,
            zorder=3 if name == Q else 2,
        )
    left.set_ylim(0, 1)
    left.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    left.set_ylabel(f"severe events of {TEST_YEAR} reached", fontsize=9, color=TEXT_2)
    left.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    left.set_title("Share of severe events reached", loc="left", fontsize=10, color=TEXT)

    right.axhline(0, color=colour[FIRST_COME], linewidth=1.6, linestyle=(0, (4, 3)))
    for name in POLICIES[1:]:
        gains = [
            r["test"][name]["severe_reached"] - r["test"][FIRST_COME]["severe_reached"]
            for r in rows
        ]
        right.plot(
            teams,
            gains,
            color=colour[name],
            linewidth=2.4 if name == Q else 1.8,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=3 if name == Q else 2,
        )
    right.grid(axis="y", color=GRID, linewidth=0.8)
    right.set_ylabel("severe events reached minus first come", fontsize=9, color=TEXT_2)
    right.set_title(
        "Extra severe events reached, compared with first come, first served",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    fig.suptitle(
        f"{TEST_YEAR} replayed, mean over random orders of each day's reports",
        x=0.01,
        ha="left",
        fontsize=9,
        color=TEXT_2,
    )
    return _save(fig, path)


def _cut(bucket: int, edges: list[float]) -> float:
    """The lowest score in a bucket: 0 for the first, 1 when no bucket is sent."""
    if bucket == 0:
        return 0.0
    return edges[bucket - 1] if bucket <= len(edges) else 1.0


def policy_map(res: dict, path: Path) -> Path:
    """The learned rule: the lowest triage score sent a team, by free teams and season."""
    from disasterai.analytics.figures import BLUE, ORANGE, TEXT, TEXT_2, _save, _style, plt

    rows = res["by_teams"]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3.8), sharey=True)
    axes = list(axes) if len(rows) > 1 else [axes]
    for ax, row in zip(axes, rows, strict=True):
        _style(ax)
        free = list(range(1, row["teams"] + 1))
        for column, (season, colour) in enumerate((("dry", ORANGE), ("rainy", BLUE))):
            cuts = [_cut(b[column], row["edges"]) for b in row["lowest_sent"]]
            ax.step(free, cuts, where="mid", color=colour, linewidth=2, label=f"{season} season")
        ax.axhline(row["cuts"][TRIAGE_CUT], color=AQUA, linewidth=1.6, linestyle=(0, (4, 3)))
        ax.set_title(f"{row['teams']} teams", loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("free teams", fontsize=9, color=TEXT_2)
        ax.set_xticks(free if row["teams"] <= 8 else free[::3])
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("lowest triage score sent a team", fontsize=9, color=TEXT_2)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    axes[0].annotate(
        "fixed threshold",
        (1, rows[0]["cuts"][TRIAGE_CUT]),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
    )
    fig.suptitle(
        "What Q-learning learned: send a team only above this score (1 = never)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TEXT,
    )
    return _save(fig, path)


def learning(res: dict, path: Path) -> Path:
    """Learning curves on the validation year, relative to the tuned threshold."""
    from disasterai.analytics.figures import BLUE, GRID, TEXT, TEXT_2, _save, _style, plt

    rows = res["by_teams"]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3.4), sharey=True)
    axes = list(axes) if len(rows) > 1 else [axes]
    for ax, row in zip(axes, rows, strict=True):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        base = row["validation"][TRIAGE_CUT]
        episodes = [e for e, _ in row["curve"]]
        ax.plot(episodes, [v / base for _, v in row["curve"]], color=BLUE, linewidth=2)
        ax.axhline(1, color=AQUA, linewidth=1.6, linestyle=(0, (4, 3)))
        ax.set_title(
            f"{row['teams']} teams, discount {row['gamma']}", loc="left", fontsize=10, color=TEXT
        )
        ax.set_xlabel("training episodes (60 days each)", fontsize=9, color=TEXT_2)
    axes[0].set_ylabel(
        f"severe events reached in {VALID_YEAR}\nrelative to the fixed threshold",
        fontsize=9,
        color=TEXT_2,
    )
    return _save(fig, path)


def _share(value: float) -> str:
    return f"{value:.0%}"


def markdown(res: dict) -> str:
    rows = res["by_teams"]
    years = res["years"]
    names = [*POLICIES, HINDSIGHT]
    lines = [
        "# Module 3: where should a few response teams go?",
        "",
        "A small reinforcement-learning simulator built on the triage model. A national body has "
        "a handful of response teams; Colombian emergency reports arrive day by day, and for "
        "each one, while a team is free, it decides at once whether to send one. The question "
        "is whether a learned policy reaches more severe emergencies than simple rules. "
        "Generated by `disasterai relief`.",
        "",
        "**The setting**, stylised on purpose:",
        "",
        f"- Reports: UNGRD emergencies with a department, wildfires excluded, as in the triage "
        f"model. An event is severe if it affected {res['severe_people']} or more people.",
        f"- A team sent to a severe event is busy for {res['severe_days']} days; sent to a "
        f"minor one, it is back after {res['minor_days']} day. A free team is the only "
        "resource: no travel times, no regions, no team types.",
        "- The data has dates but no time of day, so the reports of one day arrive in random "
        f"order; every result is a mean over {res['settings']['orderings']} such orders, the "
        "same for every policy.",
        "- Risk scores are forward-chained: the scores of each year come from the triage model "
        "(random forest) and the per-hazard baseline fitted on earlier years only.",
        "",
        "**Policies:**",
        "",
        "- *first come, first served*: send a team whenever one is free;",
        "- *hazard-rate threshold*: send when the per-hazard baseline's score reaches a cut;",
        "- *triage threshold*: send when the triage model's score reaches a cut;",
        "- *Q-learning*: tabular Q-learning over (free teams, decile of the triage score, rainy "
        "or dry season) with actions wait or send, rewarded 1 for each severe event reached; "
        "same-day decisions are not discounted, later ones by a daily discount;",
        "- *hindsight*: send teams only to the events that turned out severe. An upper bound, "
        "not a policy: with equal busy times, taking every severe event while a team is free "
        "is optimal.",
        "",
        f"**Protocol**, as for the triage model: cuts tuned and Q-learning trained on "
        f"{years['training'][0]}-{years['training'][1]}, Q-learning's discount chosen on "
        f"{years['validation']}; then everything tuned again on "
        f"{years['training'][0]}-{years['validation']} and tested once on {years['test']}. "
        f"Q-learning: {res['settings']['episodes']:,} episodes of 60 days, "
        f"{res['settings']['seeds']} seeds (the result is their mean)"
        + (
            f", states with {res['settings']['free_cap']} or more free teams merged."
            if res["settings"].get("free_cap")
            else "."
        ),
        "",
        f"## Test year {years['test']}: severe events reached",
        "",
        "| Teams | " + " | ".join(names) + " |",
        "|---:|" + "---:|" * len(names),
    ]
    for row in rows:
        cells = [
            f"{row['test'][n]['severe_reached']:.0f} ({_share(row['test'][n]['share_of_severe'])})"
            for n in names
        ]
        lines.append(f"| {row['teams']} | " + " | ".join(cells) + " |")
    first = rows[0]
    lines += [
        "",
        f"Out of {first['severe_events']:,} severe events among {first['reports']:,} reports. "
        "Percentages are shares of all severe events.",
        "",
        "![Policies compared by number of teams](figures/policies.png)",
        "",
        "Paired differences in severe events reached (2.5th-97.5th percentile over the orders; "
        "they show how much the order of a day's reports matters, not how another year would "
        "go), and the range of Q-learning's seeds:",
        "",
        "| Teams | Q-learning - triage threshold | triage threshold - first come | "
        "triage threshold - hazard-rate threshold | Q-learning seeds |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        d = row["differences"]
        cells = [
            d["Q-learning - triage threshold"],
            d["triage threshold - first come, first served"],
            d["triage threshold - hazard-rate threshold"],
        ]
        low, high = row["q_seed_range"]
        lines.append(
            f"| {row['teams']} | "
            + " | ".join(f"{a:+.0f} to {b:+.0f}" for a, b in cells)
            + f" | {low:.0f}-{high:.0f} |"
        )
    lines += ["", *_findings(rows), "", "## What Q-learning learned", ""]
    lines += [
        "The lowest triage score the learned policy sends a team to, by the number of free "
        "teams and the season (first seed). The dashed line is the fixed threshold tuned on "
        "the same years.",
        "",
        "![The learned policy](figures/policy_map.png)",
        "",
        f"## Validation year {years['validation']}",
        "",
        "Q-learning's daily discount was chosen here (mean over seeds of severe events "
        "reached); the threshold and first come are shown for reference.",
        "",
        "| Teams | first come | triage threshold | Q-learning by discount | chosen |",
        "|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        v = row["validation"]
        by_discount = ", ".join(f"{g}: {x:.0f}" for g, x in v["Q-learning by discount"].items())
        lines.append(
            f"| {row['teams']} | {v[FIRST_COME]:.0f} | {v[TRIAGE_CUT]:.0f} | {by_discount} | "
            f"{row['gamma']} |"
        )
    lines += [
        "",
        "![Learning curves on the validation year](figures/learning.png)",
        "",
        "## Limits",
        "",
        "- A toy model of response: real teams travel, specialise and are sent by regional "
        "bodies; reports are not decided one by one at once. The simulator shows how a risk "
        "score and a learned rule interact with scarce capacity, not how UNGRD should work.",
        "- The reward counts severe events reached, all equal; a flood that affects 50,000 "
        "people counts the same as one that affects 100.",
        "- One test year. The intervals cover only the order of reports within days.",
        "- 2022 holds three times as many reports as the other years (module 0), so it weighs "
        "heavily in the tuned threshold.",
    ]
    return "\n".join(lines) + "\n"


def _findings(rows: list[dict]) -> list[str]:
    """Sentences generated from the numbers, so the text follows the results."""
    out = []
    scarce, ample = rows[0], rows[-1]

    def gain(row, a, b):
        return row["test"][a]["severe_reached"] - row["test"][b]["severe_reached"]

    relative = gain(scarce, TRIAGE_CUT, FIRST_COME) / scarce["test"][FIRST_COME]["severe_reached"]

    out.append(
        f"**The risk score matters most when teams are scarce.** With {scarce['teams']} teams "
        f"the triage threshold reaches {gain(scarce, TRIAGE_CUT, FIRST_COME):+.0f} severe "
        f"events over first come ({relative:+.0%}); "
        f"with {ample['teams']} the difference is {gain(ample, TRIAGE_CUT, FIRST_COME):+.0f}, "
        "because there is a team for nearly every report."
    )
    better = [r["teams"] for r in rows if r["differences"]["Q-learning - triage threshold"][0] > 0]
    worse = [r["teams"] for r in rows if r["differences"]["Q-learning - triage threshold"][1] < 0]
    q_text = (
        "**Q-learning against the fixed threshold.** "
        + (
            f"Q-learning reaches more severe events in every order with {_teams_list(better)} teams"
            if better
            else "Q-learning is never ahead in every order"
        )
        + (f"; it reaches fewer with {_teams_list(worse)}" if worse else "")
        + ". Its edge is that the rule can depend on how many teams are free: it waits for "
        "higher scores when one team is left and sends more readily when several are idle, "
        "which a single cut cannot do."
    )
    out += ["", q_text]
    gap = scarce["test"][TRIAGE_CUT]["share_of_hindsight"]
    q_gap = scarce["test"][Q]["share_of_hindsight"]
    out += [
        "",
        f"**The model, not the policy, is the main limit.** With {scarce['teams']} teams the "
        f"best policy reaches {max(gap, q_gap):.0%} of what hindsight reaches. The rest is lost "
        "to the risk score: the triage model ranks reports well but far from perfectly "
        "([triage report](../impact/README.md)), and no dispatch rule can recover what the "
        "score does not see.",
    ]
    return out


def _teams_list(teams: list[int]) -> str:
    words = [str(t) for t in teams]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def write_report(evaluations: list[dict], settings: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = results(evaluations, settings)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    figures = out_dir / "figures"
    policies(res, figures / "policies.png")
    policy_map(res, figures / "policy_map.png")
    learning(res, figures / "learning.png")
    path = out_dir / "README.md"
    path.write_text(markdown(res), encoding="utf-8")
    return path
