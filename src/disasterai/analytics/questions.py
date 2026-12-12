"""The four questions of the analytics module, asked of Colombia's UNGRD records.

1. Seasonality: do floods, landslides, storms and wildfires follow Colombia's two rainy and two
   dry seasons?
2. Regions: does the mix of hazards differ between natural regions?
3. Impacts: do hazards differ in how many people one event affects?
4. ENSO: are there more floods and landslides during La Niña and more wildfires during
   El Niño?

Every function takes plain :class:`~disasterai.events.Event` records and returns a
JSON-ready dictionary, so the report, the figures and the tests all read the same numbers.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from disasterai.analytics import stats as st
from disasterai.colombia import NATURAL_REGIONS, REGION_ORDER
from disasterai.enso import Month, phases
from disasterai.events import Event

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
SEASONAL_HAZARDS = ("flood", "mass_movement", "storm", "wildfire")
REGIONAL_HAZARDS = ("wildfire", "flood", "mass_movement", "storm", "structural_fire")
IMPACT_HAZARDS = ("flood", "mass_movement", "storm", "structural_fire")
ENSO_SERIES = {"wet": ("flood", "mass_movement"), "wildfire": ("wildfire",)}


def colombian(events: Sequence[Event]) -> list[Event]:
    return [event for event in events if event.country == "CO"]


def _years(events: Sequence[Event]) -> list[int]:
    return sorted({int(event.start_date[:4]) for event in events})


def seasonality(events: Sequence[Event], hazards: Sequence[str] = SEASONAL_HAZARDS) -> dict:
    years = _years(events)
    result = {"years": [years[0], years[-1]], "hazards": {}}
    for hazard in hazards:
        months = Counter(int(e.start_date[5:7]) for e in events if e.hazard == hazard)
        test = st.seasonality([months.get(m, 0) for m in range(1, 13)], years)
        ranked = sorted(range(12), key=lambda m: test.ratio[m], reverse=True)
        result["hazards"][hazard] = {
            "n": test.n,
            "chi2": test.statistic,
            "dof": test.dof,
            "p_value": test.p_value,
            "observed": test.observed,
            "ratio": test.ratio,
            "peak_months": [MONTHS[m] for m in ranked[:4]],
            "low_months": [MONTHS[m] for m in ranked[-3:][::-1]],
        }
    return result


def regions(events: Sequence[Event], hazards: Sequence[str] = REGIONAL_HAZARDS) -> dict:
    counts = Counter()
    for event in events:
        region = NATURAL_REGIONS.get(event.admin1_code or "")
        if region is not None and event.hazard in hazards:
            counts[(region, event.hazard)] += 1
    rows = [region for region in REGION_ORDER if any(counts[(region, h)] for h in hazards)]
    table = [[counts[(region, hazard)] for hazard in hazards] for region in rows]
    test = st.chi_square_independence(table)
    return {
        "regions": rows,
        "hazards": list(hazards),
        "table": table,
        "chi2": test.statistic,
        "dof": test.dof,
        "p_value": test.p_value,
        "cramers_v": test.cramers_v,
        "n": test.n,
        "min_expected": float(test.expected.min()),
        # Rule of thumb for the chi-square approximation: under 20% of cells below 5.
        "cells_expected_below_5": int((test.expected < 5).sum()),
        "cells": int(test.expected.size),
        "adjusted_residuals": test.adjusted_residuals.round(1).tolist(),
    }


def impacts(events: Sequence[Event], hazards: Sequence[str] = IMPACT_HAZARDS) -> dict:
    samples = {
        hazard: [
            e.people_affected
            for e in events
            if e.hazard == hazard and e.people_affected is not None
        ]
        for hazard in hazards
    }
    test = st.compare_groups(samples)
    zero_share = {
        hazard: float(np.mean([v == 0 for v in values])) if values else None
        for hazard, values in samples.items()
    }
    return {
        "measure": "people_affected",
        "groups": test.groups,
        "sizes": test.sizes,
        "medians": test.medians,
        "zero_share": [zero_share[g] for g in test.groups],
        "p90": [float(np.percentile(samples[g], 90)) for g in test.groups],
        "kruskal_h": test.kruskal_h,
        "kruskal_p": test.kruskal_p,
        "epsilon_squared": test.epsilon_squared,
        "anova_log1p_f": test.anova_f,
        "anova_log1p_p": test.anova_p,
        "eta_squared": test.eta_squared,
        "levene_p": test.levene_p,
        "pairs": test.pairs,
    }


def monthly_counts(
    events: Sequence[Event], hazards: Sequence[str], months: list[Month]
) -> list[int]:
    counts = Counter(
        (int(e.start_date[:4]), int(e.start_date[5:7])) for e in events if e.hazard in hazards
    )
    return [counts.get(month, 0) for month in months]


def deseasonalize(counts: Sequence[int], months: Sequence[Month]) -> list[float]:
    """log(count + 1) minus the mean of the same calendar month over all years."""
    logs = np.log1p(np.asarray(counts, dtype=float))
    calendar_month = np.array([month for _, month in months])
    out = logs.copy()
    for m in range(1, 13):
        mask = calendar_month == m
        if mask.any():
            out[mask] = logs[mask] - logs[mask].mean()
    return out.tolist()


def enso(events: Sequence[Event], oni: dict[Month, float]) -> dict:
    """Monthly counts against the ONI, after removing each calendar month's usual level.

    The expected signs are set before looking at the data: wet hazards rise in La Niña (ONI
    below zero), so their test statistic is the *negative* Spearman correlation; wildfires
    rise in El Niño, so theirs is the correlation itself. Significance comes from the
    circular-shift test, which respects that neighbouring months are alike.
    """
    years = _years(events)
    months = [(y, m) for y in years for m in range(1, 13) if (y, m) in oni]
    labels = phases(oni)
    index = [oni[month] for month in months]
    result = {
        "months": [f"{y}-{m:02d}" for y, m in months],
        "oni": index,
        "phase": [labels[month] for month in months],
        "series": {},
    }
    for name, hazards in ENSO_SERIES.items():
        counts = monthly_counts(events, hazards, months)
        anomaly = deseasonalize(counts, months)
        sign = -1.0 if name == "wet" else 1.0
        test = st.circular_shift_test(index, anomaly, lambda x, y, s=sign: s * st.spearman(x, y))
        by_phase = {
            phase: [c for c, p in zip(counts, result["phase"], strict=True) if p == phase]
            for phase in ("la_nina", "neutral", "el_nino")
        }
        result["series"][name] = {
            "hazards": list(hazards),
            "counts": counts,
            "anomaly": anomaly,
            "expected_sign": "negative" if sign < 0 else "positive",
            "spearman": sign * test.statistic,
            "p_value": test.p_value,
            "shifts": test.shifts,
            "months_by_phase": {phase: len(values) for phase, values in by_phase.items()},
            "median_by_phase": {
                phase: float(np.median(values)) if values else None
                for phase, values in by_phase.items()
            },
        }
    return result


def run_all(events: Sequence[Event], oni: dict[Month, float]) -> dict:
    co = colombian(events)
    return {
        "events": len(co),
        "period": [min(e.start_date for e in co), max(e.start_date for e in co)],
        "seasonality": seasonality(co),
        "regions": regions(co),
        "impacts": impacts(co),
        "enso": enso(co, oni),
    }
