"""Sending a few response teams where they matter most: a reinforcement-learning simulator.

The setting is stylised on purpose. A national body has a handful of response teams.
Colombian emergency reports (UNGRD, wildfires left out as in the triage model) arrive day by
day, and for each report, while a team is free, it decides at once whether to send one. A
team sent to an event that turns out to affect ``SEVERE_PEOPLE`` or more people is busy for
``SEVERE_DAYS`` days; sent to a minor one, it is back after ``MINOR_DAYS``. The aim is to
reach as many severe events as possible.

The decision is sequential: a team sent to a doubtful report now may be missing when a severe
one arrives tomorrow. Every policy is replayed on the same reports in the same order:

* first come, first served: send a team whenever one is free;
* a fixed threshold on a risk score: the triage model's, or the per-hazard baseline's;
* tabular Q-learning, whose decision may depend on how many teams are free and the season;
* hindsight: sending teams only to the events that turned out severe. An upper bound, not a
  policy: with equal busy times, taking every severe event while a team is free is optimal.

Scores are forward-chained: the scores of year y come from models fitted only on earlier
years, so policies are tuned and tested on scores as good as they would be in use. The data
records dates but no time of day, so reports of one day arrive in random order; results are
averaged over many such orders.
"""

from __future__ import annotations

import bisect
import heapq
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np

from disasterai.ml.impact import Dataset, models

SEVERE_DAYS = 3
MINOR_DAYS = 1
TEAMS = (2, 4, 8, 16)
FIRST_SCORED_YEAR = 2020  # 2019 has no earlier year to fit a model on
TRAIN_YEARS = range(2020, 2024)
VALID_YEAR = 2024
TEST_YEAR = 2025
RAINY_MONTHS = frozenset({4, 5, 6, 10, 11})  # Colombia's two rainy seasons
TRIAGE, HAZARD, HINDSIGHT = "triage model", "hazard rate", "hindsight"

State = tuple[int, float, bool]  # free teams, risk score, rainy season
Policy = Callable[[State], bool]


@dataclass
class Stream:
    """Scored reports in date order."""

    days: np.ndarray
    years: np.ndarray
    rainy: np.ndarray
    severe: np.ndarray
    people: np.ndarray
    scores: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.days)

    def subset(self, mask: np.ndarray) -> Stream:
        return Stream(
            days=self.days[mask],
            years=self.years[mask],
            rainy=self.rainy[mask],
            severe=self.severe[mask],
            people=self.people[mask],
            scores={k: v[mask] for k, v in self.scores.items()},
        )

    def year(self, year: int) -> Stream:
        return self.subset(self.years == year)

    def years_in(self, years: range) -> Stream:
        return self.subset(np.isin(self.years, list(years)))


def forward_scores(dataset: Dataset, model: str = "random forest", seed: int = 0) -> Stream:
    """Score each year from ``FIRST_SCORED_YEAR`` with models fitted on earlier years only."""
    keep = dataset.years >= FIRST_SCORED_YEAR
    triage, hazard = np.zeros(len(dataset.y)), np.zeros(len(dataset.y))
    for year in sorted(set(dataset.years[keep].tolist())):
        seen, now = dataset.years < year, dataset.years == year
        if dataset.y[seen].sum() == 0:
            raise ValueError(f"no severe events before {year} to fit a model on")
        for target, name in ((triage, model), (hazard, "hazard rate (baseline)")):
            fitted = models(dataset, seed)[name].fit(dataset.x[seen], dataset.y[seen])
            target[now] = fitted.predict_proba(dataset.x[now])[:, 1]
    months = np.array([date.fromordinal(int(d)).month for d in dataset.days])
    severe = dataset.y.astype(bool)
    return Stream(
        days=dataset.days,
        years=dataset.years,
        rainy=np.isin(months, list(RAINY_MONTHS)),
        severe=severe,
        people=dataset.people,
        scores={TRIAGE: triage, HAZARD: hazard, HINDSIGHT: severe.astype(float)},
    ).subset(keep)


def replay_order(stream: Stream, rng: np.random.Generator) -> np.ndarray:
    """Report indices by day, in random order within a day."""
    return np.lexsort((rng.random(len(stream)), stream.days))


@dataclass
class Outcome:
    severe_reached: int
    severe_total: int
    people_reached: float
    sent: int

    @property
    def share(self) -> float:
        return self.severe_reached / self.severe_total if self.severe_total else 0.0


def run(
    stream: Stream,
    teams: int,
    policy: Policy,
    order: np.ndarray,
    score: str = TRIAGE,
    severe_days: int = SEVERE_DAYS,
    minor_days: int = MINOR_DAYS,
    learner=None,
) -> Outcome:
    """Replay the reports in ``order``. A ``learner`` sees every decision with its reward, the
    next decision's state and the days in between (``None`` after the last decision)."""
    busy: list[int] = []  # the days on which busy teams come back
    reached = sent = 0
    people = 0.0
    previous = None
    # Plain lists: indexing them is much faster than indexing arrays one item at a time.
    scores, days = stream.scores[score].tolist(), stream.days.tolist()
    rainy, severity, affected = stream.rainy.tolist(), stream.severe.tolist(), stream.people
    for i in order.tolist():
        day = days[i]
        while busy and busy[0] <= day:
            heapq.heappop(busy)
        free = teams - len(busy)
        if free == 0:
            continue
        state = (free, scores[i], rainy[i])
        if learner is not None and previous is not None:
            learner.update(*previous[:3], state, day - previous[3])
        send = policy(state)
        reward = 0
        if send:
            sent += 1
            severe = severity[i]
            heapq.heappush(busy, day + (severe_days if severe else minor_days))
            if severe:
                reached += 1
                people += float(affected[i])
                reward = 1
        previous = (state, send, reward, day)
    if learner is not None and previous is not None:
        learner.update(*previous[:3], None, 0)
    return Outcome(reached, int(stream.severe.sum()), people, sent)


def first_come(state: State) -> bool:
    return True


@dataclass
class Threshold:
    """Send a team when the risk score reaches ``cut``."""

    cut: float

    def __call__(self, state: State) -> bool:
        return state[1] >= self.cut


def orders(stream: Stream, count: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [replay_order(stream, rng) for _ in range(count)]


def mean_reached(stream: Stream, teams: int, policy: Policy, replays, score: str) -> float:
    return float(np.mean([run(stream, teams, policy, o, score).severe_reached for o in replays]))


def tune_threshold(
    stream: Stream, teams: int, score: str = TRIAGE, replays: int = 3, seed: int = 0
) -> float:
    """The cut, among the score's 0th to 95th percentiles in steps of 5, that reaches the most
    severe events on ``stream`` (ties: the lowest cut)."""
    candidates = sorted(set(np.percentile(stream.scores[score], range(0, 100, 5)).tolist()))
    fixed = orders(stream, replays, seed)
    results = [mean_reached(stream, teams, Threshold(c), fixed, score) for c in candidates]
    return candidates[int(np.argmax(results))]


class QLearner:
    """Tabular Q-learning over (free teams, score bucket, rainy season) x (wait, send).

    Score buckets are the deciles of the training scores. With ``free_cap``, states with
    that many free teams or more share one row of the table. Decisions on the same day are not
    discounted; between days the discount is ``gamma`` per day, so a free team is worth what
    it can reach in the next week or two. The step size of a state-action pair shrinks with
    its visits, and ties go to sending (first come, first served until learned otherwise).
    The table is a flat list while learning, which is several times faster than an array.
    """

    def __init__(
        self,
        teams: int,
        edges: list[float],
        gamma: float = 0.9,
        epsilon: float = 0.1,
        seed: int = 0,
        free_cap: int | None = None,
    ):
        self.teams, self.edges, self.gamma, self.epsilon = teams, list(edges), gamma, epsilon
        self.free_cap = free_cap or teams
        self.buckets = len(self.edges) + 1
        size = (teams + 1) * self.buckets * 2 * 2
        self._q, self._visits = [0.0] * size, [0] * size
        self.rng = random.Random(seed)
        self.exploring = True

    @classmethod
    def for_scores(cls, teams: int, scores: np.ndarray, **kwargs) -> QLearner:
        return cls(teams, np.percentile(scores, range(10, 100, 10)).tolist(), **kwargs)

    def _base(self, state: State) -> int:
        """Index of the state's 'wait' entry; 'send' is the next one."""
        free, score, rainy = state
        free = min(free, self.free_cap)
        bucket = bisect.bisect_right(self.edges, score)
        return ((free * self.buckets + bucket) * 2 + int(rainy)) * 2

    @property
    def q(self) -> np.ndarray:
        """The table as an array: (free teams, score bucket, rainy, action)."""
        return np.array(self._q).reshape(self.teams + 1, self.buckets, 2, 2)

    def __call__(self, state: State) -> bool:
        if self.exploring and self.rng.random() < self.epsilon:
            return self.rng.random() < 0.5
        base = self._base(state)
        return self._q[base + 1] >= self._q[base]

    def update(self, state, action, reward, next_state, days) -> None:
        index = self._base(state) + int(action)
        self._visits[index] += 1
        target = float(reward)
        if next_state is not None:
            following = self._base(next_state)
            target += self.gamma**days * max(self._q[following], self._q[following + 1])
        self._q[index] += self._visits[index] ** -0.7 * (target - self._q[index])

    def lowest_sent(self) -> np.ndarray:
        """For each number of free teams (rows, 1..teams) and season (columns: dry, rainy),
        the lowest score bucket the greedy policy sends a team to (``buckets``: none).
        Unvisited states keep the default, sending; rows past ``free_cap`` repeat its row."""
        table = self.q
        send = table[..., 1] >= table[..., 0]  # (free, bucket, rainy)
        lowest = np.full((self.teams, 2), self.buckets)
        for free in range(1, self.teams + 1):
            for rainy in (0, 1):
                sent = np.flatnonzero(send[min(free, self.free_cap), :, rainy])
                if len(sent):
                    lowest[free - 1, rainy] = sent.min()
        return lowest


def window(stream: Stream, start_day: int, days: int) -> Stream:
    return stream.subset((stream.days >= start_day) & (stream.days < start_day + days))


def q_learn(
    train: Stream,
    teams: int,
    episodes: int = 3000,
    episode_days: int = 60,
    gamma: float = 0.9,
    epsilon: float = 0.1,
    seed: int = 0,
    free_cap: int | None = None,
    check: Callable[[QLearner], float] | None = None,
    check_every: int = 250,
) -> tuple[QLearner, list[tuple[int, float]]]:
    """Learn on windows of ``episode_days`` drawn at random from the training reports.
    ``check`` scores the greedy policy every ``check_every`` episodes (a learning curve)."""
    learner = QLearner.for_scores(
        teams, train.scores[TRIAGE], gamma=gamma, epsilon=epsilon, seed=seed, free_cap=free_cap
    )
    rng = np.random.default_rng(seed)
    first, last = int(train.days.min()), int(train.days.max()) - episode_days + 1
    starts = np.unique(train.days[train.days <= last])  # windows begin on a reported day
    curve = []
    for episode in range(1, episodes + 1):
        part = window(train, int(rng.choice(starts)) if len(starts) else first, episode_days)
        run(part, teams, learner, replay_order(part, rng), learner=learner)
        if check is not None and episode % check_every == 0:
            learner.exploring = False
            curve.append((episode, check(learner)))
            learner.exploring = True
    learner.exploring = False
    return learner, curve


POLICIES = ("first come, first served", "hazard-rate threshold", "triage threshold", "Q-learning")
GAMMAS = (0.8, 0.9, 0.95)
FREE_CAP = 4  # chosen on 2024: merging 4+ free teams helped with 8 and 16 teams, same below


def _interval(values: np.ndarray) -> list[float]:
    return np.percentile(values, [2.5, 97.5]).round(2).tolist()


def evaluate_teams(
    stream: Stream,
    teams: int,
    orderings: int = 200,
    episodes: int = 5000,
    seeds: int = 3,
    gammas: tuple[float, ...] = GAMMAS,
    free_cap: int | None = FREE_CAP,
    seed: int = 0,
) -> dict:
    """The protocol of the triage model, for one number of teams: tune on 2020-2023 and choose
    Q-learning's daily discount on 2024; then tune again on 2020-2024 and replay 2025 once,
    every policy on the same ``orderings`` random within-day orders.

    Q-learning is trained with ``seeds`` seeds; its result is their mean, and the spread of
    the seeds is reported. Intervals are the 2.5th-97.5th percentiles over the orders, so they
    show how much the order of a day's reports matters, not how another year would go.
    """
    train, valid = stream.years_in(TRAIN_YEARS), stream.year(VALID_YEAR)
    seen, test = stream.subset(stream.years <= VALID_YEAR), stream.year(TEST_YEAR)
    for name, part in (("training", train), ("validation", valid), ("test", test)):
        if not part.severe.any():
            raise ValueError(f"the {name} years hold no severe events")

    valid_orders = orders(valid, 20, seed + 1)
    choice, curves = {}, {}
    for gamma in gammas:
        results = []
        for s in range(seeds):
            learner, curve = q_learn(
                train,
                teams,
                episodes,
                gamma=gamma,
                seed=seed + s,
                free_cap=free_cap,
                check=lambda q: mean_reached(valid, teams, q, valid_orders[:5], TRIAGE),
                check_every=max(1, episodes // 10),
            )
            results.append(mean_reached(valid, teams, learner, valid_orders, TRIAGE))
            curves.setdefault(gamma, []).append(curve)
        choice[gamma] = float(np.mean(results))
    gamma = max(choice, key=choice.get)
    validation = {
        "triage threshold": mean_reached(
            valid, teams, Threshold(tune_threshold(train, teams, TRIAGE)), valid_orders, TRIAGE
        ),
        "first come, first served": mean_reached(valid, teams, first_come, valid_orders, TRIAGE),
        "Q-learning by discount": choice,
    }

    cuts = {
        "triage threshold": tune_threshold(seen, teams, TRIAGE),
        "hazard-rate threshold": tune_threshold(seen, teams, HAZARD),
    }
    learners = [
        q_learn(seen, teams, episodes, gamma=gamma, seed=seed + s, free_cap=free_cap)[0]
        for s in range(seeds)
    ]
    policies = {
        "first come, first served": (first_come, TRIAGE),
        "hazard-rate threshold": (Threshold(cuts["hazard-rate threshold"]), HAZARD),
        "triage threshold": (Threshold(cuts["triage threshold"]), TRIAGE),
        HINDSIGHT: (Threshold(0.5), HINDSIGHT),
    }
    reached = {name: np.zeros(orderings) for name in [*POLICIES, HINDSIGHT]}
    people = {name: np.zeros(orderings) for name in reached}
    by_seed = np.zeros((seeds, orderings))
    for j, order in enumerate(orders(test, orderings, seed + 2)):
        for name, (policy, score) in policies.items():
            out = run(test, teams, policy, order, score)
            reached[name][j], people[name][j] = out.severe_reached, out.people_reached
        outs = [run(test, teams, learner, order, TRIAGE) for learner in learners]
        by_seed[:, j] = [o.severe_reached for o in outs]
        reached["Q-learning"][j] = by_seed[:, j].mean()
        people["Q-learning"][j] = np.mean([o.people_reached for o in outs])

    severe = int(test.severe.sum())
    best = reached[HINDSIGHT]
    return {
        "teams": teams,
        "severe_events": severe,
        "reports": len(test),
        "gamma": gamma,
        "validation": validation,
        "cuts": cuts,
        "test": {
            name: {
                "severe_reached": float(values.mean()),
                "share_of_severe": float(values.mean() / severe),
                "share_of_hindsight": float((values / best).mean()),
                "people_reached": float(people[name].mean()),
            }
            for name, values in reached.items()
        },
        "q_seed_range": [float(by_seed.mean(axis=1).min()), float(by_seed.mean(axis=1).max())],
        "differences": {
            "Q-learning - triage threshold": _interval(
                reached["Q-learning"] - reached["triage threshold"]
            ),
            "triage threshold - first come, first served": _interval(
                reached["triage threshold"] - reached["first come, first served"]
            ),
            "triage threshold - hazard-rate threshold": _interval(
                reached["triage threshold"] - reached["hazard-rate threshold"]
            ),
        },
        "curve": [[e, float(np.mean(v))] for e, *v in _merge(curves[gamma])],
        "lowest_sent": learners[0].lowest_sent().tolist(),
        "edges": learners[0].edges,
    }


def _merge(curves: list[list[tuple[int, float]]]) -> list[tuple]:
    """Learning curves of several seeds, side by side: (episode, value per seed...)."""
    return [(points[0][0], *(p[1] for p in points)) for points in zip(*curves, strict=True)]


def evaluate(stream: Stream, teams: tuple[int, ...] = TEAMS, **kwargs) -> list[dict]:
    return [evaluate_teams(stream, k, **kwargs) for k in teams]
