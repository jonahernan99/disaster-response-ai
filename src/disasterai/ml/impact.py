"""Which reported emergencies will affect 100 or more people? A triage model for Colombia.

When UNGRD receives a report, the hazard, the place and the date are known; the number of
people affected comes later. The model estimates, from what is known at report time, the
probability that an event will affect at least ``SEVERE_PEOPLE`` people.

* Wildfires are left out: UNGRD records people affected for 1% of them, so they would
  inflate every score without testing anything.
* Features known at report time: hazard, natural region, month (as a point on a circle),
  NOAA's Oceanic Niño Index of that month, whether the place is a municipality or only a
  department, and the history of the place, counted only from events on EARLIER dates
  (events of the same day are not known yet).
* Split by time, never at random: train on 2019-2023, choose the model on 2024, test once
  on 2025, the way it would be used.
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from disasterai.colombia import NATURAL_REGIONS, REGION_ORDER
from disasterai.events import Event

SEVERE_PEOPLE = 100
EXCLUDED_HAZARDS = frozenset({"wildfire"})
TRAIN_YEARS = range(2019, 2024)
VALID_YEAR = 2024
TEST_YEAR = 2025
HISTORY_DAYS = 365
SEVERE_HISTORY_DAYS = 730
TOP_SHARE = 0.10  # triage: reviewing the 10% highest-risk reports


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    years: np.ndarray
    hazards: list[str]
    event_ids: list[str]
    feature_names: list[str]
    days: np.ndarray  # report date as a proleptic Gregorian ordinal
    people: np.ndarray  # people affected, known only later (0 when not recorded)
    groups: dict[str, list[int]] = field(default_factory=dict)  # feature group -> columns

    def subset(self, mask: np.ndarray) -> Dataset:
        index = np.flatnonzero(mask)
        return Dataset(
            x=self.x[index],
            y=self.y[index],
            years=self.years[index],
            hazards=[self.hazards[i] for i in index],
            event_ids=[self.event_ids[i] for i in index],
            feature_names=self.feature_names,
            days=self.days[index],
            people=self.people[index],
            groups=self.groups,
        )


def is_severe(event: Event) -> bool:
    return (event.people_affected or 0) >= SEVERE_PEOPLE


class History:
    """Counts of earlier events per place, by date, for features known at report time."""

    def __init__(self, events: Iterable[Event]):
        self._all: dict[str, list[int]] = defaultdict(list)
        self._severe: dict[tuple[str, str], list[int]] = defaultdict(list)
        self._severe_any: dict[str, list[int]] = defaultdict(list)
        for event in events:
            place, day = self.place(event), _ordinal(event.start_date)
            self._all[place].append(day)
            if is_severe(event):
                self._severe[(place, event.hazard)].append(day)
                self._severe_any[place].append(day)
        for table in (self._all, self._severe, self._severe_any):
            for days in table.values():
                days.sort()

    @staticmethod
    def place(event: Event) -> str:
        """The municipality; for an event known only by department, the department's other
        department-level events (not its municipalities', which would not be comparable)."""
        return event.admin2_code or f"dept-{event.admin1_code}"

    @staticmethod
    def _between(days: list[int], start: int, end: int) -> int:
        """Days in ``[start, end)``: strictly before ``end``."""
        return bisect.bisect_left(days, end) - bisect.bisect_left(days, start)

    def counts(self, event: Event) -> tuple[int, int, int]:
        place, day = self.place(event), _ordinal(event.start_date)
        return (
            self._between(self._all.get(place, []), day - HISTORY_DAYS, day),
            self._between(
                self._severe.get((place, event.hazard), []), day - SEVERE_HISTORY_DAYS, day
            ),
            self._between(self._severe_any.get(place, []), day - SEVERE_HISTORY_DAYS, day),
        )


def _ordinal(iso: str) -> int:
    return date.fromisoformat(iso[:10]).toordinal()


def build_dataset(events: Iterable[Event], oni: dict[tuple[int, int], float]) -> Dataset:
    colombian = [e for e in events if e.country == "CO"]
    history = History(colombian)  # all hazards count as activity, wildfires included
    rows = [e for e in colombian if e.hazard not in EXCLUDED_HAZARDS and e.admin1_code]
    rows.sort(key=lambda e: (e.start_date, e.event_id))
    hazards = sorted({e.hazard for e in rows})
    names = [f"hazard={h}" for h in hazards] + [f"region={r}" for r in REGION_ORDER]
    names += [
        "month_sin",
        "month_cos",
        "oni",
        "municipality_known",
        "log_events_past_year",
        "log_severe_same_hazard_past_2y",
        "log_severe_any_past_2y",
    ]
    groups = {
        "hazard": list(range(len(hazards))),
        "region": list(range(len(hazards), len(hazards) + len(REGION_ORDER))),
    }
    base = len(hazards) + len(REGION_ORDER)
    groups.update(
        {
            "month": [base, base + 1],
            "oni": [base + 2],
            "municipality_known": [base + 3],
            "place history": [base + 4, base + 5, base + 6],
        }
    )
    x = np.zeros((len(rows), len(names)))
    for i, event in enumerate(rows):
        year, month = int(event.start_date[:4]), int(event.start_date[5:7])
        x[i, hazards.index(event.hazard)] = 1
        region = NATURAL_REGIONS.get(event.admin1_code)
        if region in REGION_ORDER:
            x[i, len(hazards) + REGION_ORDER.index(region)] = 1
        angle = 2 * math.pi * (month - 1) / 12
        past, severe_same, severe_any = history.counts(event)
        x[i, base:] = [
            math.sin(angle),
            math.cos(angle),
            oni.get((year, month), 0.0),
            1.0 if event.admin2_code else 0.0,
            math.log1p(past),
            math.log1p(severe_same),
            math.log1p(severe_any),
        ]
    return Dataset(
        x=x,
        y=np.array([is_severe(e) for e in rows], dtype=int),
        years=np.array([int(e.start_date[:4]) for e in rows]),
        hazards=[e.hazard for e in rows],
        event_ids=[e.event_id for e in rows],
        feature_names=names,
        days=np.array([_ordinal(e.start_date) for e in rows], dtype=int),
        people=np.array([e.people_affected or 0 for e in rows], dtype=float),
        groups=groups,
    )


class HazardRate:
    """Baseline: the training share of severe events of the event's hazard."""

    def __init__(self, hazard_columns: list[int]):
        self.columns = hazard_columns

    def fit(self, x: np.ndarray, y: np.ndarray) -> HazardRate:
        hazard = x[:, self.columns].argmax(axis=1)
        overall = y.mean()
        self.rates = np.array(
            [
                y[hazard == h].mean() if (hazard == h).any() else overall
                for h in range(len(self.columns))
            ]
        )
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = self.rates[x[:, self.columns].argmax(axis=1)]
        return np.column_stack([1 - p, p])


def models(dataset: Dataset, seed: int = 0) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "hazard rate (baseline)": HazardRate(dataset.groups["hazard"]),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=seed
        ),
        "gradient boosting": HistGradientBoostingClassifier(random_state=seed),
    }


def top_share_recall(y: np.ndarray, p: np.ndarray, share: float = TOP_SHARE) -> tuple[float, float]:
    """Precision and recall when only the ``share`` highest-risk reports are reviewed."""
    n = max(1, int(round(share * len(y))))
    top = np.argsort(-p, kind="stable")[:n]
    caught = y[top].sum()
    return float(caught / n), float(caught / max(1, y.sum()))


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    precision, recall = top_share_recall(y, p)
    return {
        "events": int(len(y)),
        "severe_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "precision_top10": precision,
        "recall_top10": recall,
    }


def bootstrap_difference(
    y: np.ndarray, p_model: np.ndarray, p_base: np.ndarray, draws: int = 1000, seed: int = 0
) -> dict[str, list[float]]:
    """95% bootstrap intervals for the model's average precision and its gain over a baseline
    (events resampled together, so the comparison is paired)."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(seed)
    model_ap, gains = [], []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        a = average_precision_score(y[i], p_model[i])
        model_ap.append(a)
        gains.append(a - average_precision_score(y[i], p_base[i]))
    return {
        "average_precision_ci": np.percentile(model_ap, [2.5, 97.5]).round(4).tolist(),
        "gain_over_baseline_ci": np.percentile(gains, [2.5, 97.5]).round(4).tolist(),
    }


def group_importance(model, dataset: Dataset, repeats: int = 5, seed: int = 0) -> dict[str, float]:
    """Drop in average precision when one feature group is shuffled (columns together)."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(seed)
    base = average_precision_score(dataset.y, model.predict_proba(dataset.x)[:, 1])
    result = {}
    for name, columns in dataset.groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = dataset.x.copy()
            order = rng.permutation(len(shuffled))
            shuffled[:, columns] = shuffled[order][:, columns]
            p = model.predict_proba(shuffled)[:, 1]
            drops.append(base - average_precision_score(dataset.y, p))
        result[name] = float(np.mean(drops))
    return dict(sorted(result.items(), key=lambda item: -item[1]))


@dataclass
class Evaluation:
    validation: dict[str, dict]
    chosen: str
    test: dict[str, dict]
    test_intervals: dict[str, list[float]]
    importance: dict[str, float]
    test_probabilities: dict[str, np.ndarray]
    test_y: np.ndarray
    counts: dict[str, int]


def evaluate(dataset: Dataset, seed: int = 0, draws: int = 1000) -> Evaluation:
    """Fit on 2019-2023, choose by average precision on 2024, refit on 2019-2024, test 2025."""
    train = dataset.subset(np.isin(dataset.years, list(TRAIN_YEARS)))
    valid = dataset.subset(dataset.years == VALID_YEAR)
    test = dataset.subset(dataset.years == TEST_YEAR)
    for name, part in (("training", train), ("validation", valid), ("test", test)):
        if len(part.y) == 0 or part.y.sum() == 0:
            raise ValueError(f"the {name} years hold no severe events")

    validation = {}
    for name, model in models(dataset, seed).items():
        model.fit(train.x, train.y)
        validation[name] = scores(valid.y, model.predict_proba(valid.x)[:, 1])
    learned = {k: v for k, v in validation.items() if not k.endswith("(baseline)")}
    chosen = max(learned, key=lambda k: learned[k]["average_precision"])

    seen = dataset.subset(dataset.years <= VALID_YEAR)
    test_scores, probabilities, fitted = {}, {}, {}
    for name, model in models(dataset, seed).items():
        model.fit(seen.x, seen.y)
        probabilities[name] = model.predict_proba(test.x)[:, 1]
        test_scores[name] = scores(test.y, probabilities[name])
        fitted[name] = model
    baseline = next(k for k in probabilities if k.endswith("(baseline)"))
    return Evaluation(
        validation=validation,
        chosen=chosen,
        test=test_scores,
        test_intervals=bootstrap_difference(
            test.y, probabilities[chosen], probabilities[baseline], draws=draws, seed=seed
        ),
        importance=group_importance(fitted[chosen], test, seed=seed),
        test_probabilities=probabilities,
        test_y=test.y,
        counts={"training": len(train.y), "validation": len(valid.y), "test": len(test.y)},
    )
