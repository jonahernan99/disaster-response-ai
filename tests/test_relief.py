import numpy as np
import pytest
from test_impact import synthetic_events

from disasterai.ml import impact as im
from disasterai.ml import relief as rl


def stream(days, severe, scores=None, rainy=None, people=None):
    severe = np.array(severe, dtype=bool)
    n = len(severe)
    scores = np.array(scores if scores is not None else severe, dtype=float)
    return rl.Stream(
        days=np.array(days),
        years=np.full(n, 2024),
        rainy=np.array(rainy if rainy is not None else [False] * n),
        severe=severe,
        people=np.array(people if people is not None else [100.0 * s for s in severe]),
        scores={rl.TRIAGE: scores, rl.HINDSIGHT: severe.astype(float)},
    )


def test_a_team_sent_to_a_severe_event_is_busy_for_days():
    # One team. Day 0: severe event; days 1-2: severe events it cannot reach; day 3: back.
    s = stream([0, 1, 2, 3], [1, 1, 1, 1])
    out = rl.run(s, 1, rl.first_come, np.arange(4), severe_days=3)
    assert (out.severe_reached, out.sent, out.severe_total) == (2, 2, 4)
    assert out.share == 0.5 and out.people_reached == 200


def test_a_minor_event_costs_one_day_and_first_come_wastes_it():
    s = stream([0, 0, 1], [0, 1, 1])
    assert rl.run(s, 1, rl.first_come, np.arange(3), minor_days=1).severe_reached == 1
    hindsight = rl.run(s, 1, rl.Threshold(0.5), np.arange(3), score=rl.HINDSIGHT)
    assert hindsight.severe_reached == 1  # the day-0 severe one; busy on day 1
    assert rl.run(s, 2, rl.first_come, np.arange(3)).severe_reached == 2


def test_no_decision_while_every_team_is_busy():
    seen = []
    rl.run(stream([0, 0, 0], [1, 1, 1]), 1, lambda st: seen.append(st) or True, np.arange(3))
    assert seen == [(1, 1.0, False)]


def test_learner_sees_reward_next_state_and_days_between():
    calls = []

    class Recorder:
        def update(self, state, action, reward, next_state, days):
            following = None if next_state is None else next_state[0]
            calls.append((state[0], action, reward, following, days))

    s = stream([0, 2, 5], [1, 0, 1])
    rl.run(s, 2, rl.first_come, np.arange(3), learner=Recorder())
    assert calls == [(2, True, 1, 1, 2), (1, True, 0, 2, 3), (2, True, 1, None, 0)]


def test_replay_order_keeps_days_and_shuffles_within_them():
    s = stream([0, 0, 0, 0, 1, 1], [0] * 6)
    rng = np.random.default_rng(1)
    shuffled = [tuple(rl.replay_order(s, rng)) for _ in range(20)]
    assert all(set(o[:4]) == {0, 1, 2, 3} and set(o[4:]) == {4, 5} for o in shuffled)
    assert len(set(shuffled)) > 1


def test_tune_threshold_skips_low_scores_when_teams_are_scarce():
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(200), 5)
    severe = rng.random(len(days)) < 0.2
    scores = np.where(severe, rng.uniform(0.5, 1, len(days)), rng.uniform(0, 0.6, len(days)))
    s = stream(days, severe, scores)
    scarce = rl.tune_threshold(s, teams=1)
    assert 0.3 < scarce < 0.9
    first = rl.mean_reached(s, 1, rl.first_come, rl.orders(s, 3, 0), rl.TRIAGE)
    tuned = rl.mean_reached(s, 1, rl.Threshold(scarce), rl.orders(s, 3, 0), rl.TRIAGE)
    assert tuned > 1.3 * first


def test_forward_scores_use_only_earlier_years():
    data = im.build_dataset(synthetic_events(), oni={})
    s = rl.forward_scores(data, model="logistic regression")
    assert set(s.years.tolist()) == set(range(2020, 2026))
    # Changing the 2025 outcomes must not change any score before 2025.
    changed = im.Dataset(**{**data.__dict__, "y": np.where(data.years == 2025, 1, data.y)})
    again = rl.forward_scores(changed, model="logistic regression")
    early = s.years < 2025
    assert np.array_equal(s.scores[rl.TRIAGE][early], again.scores[rl.TRIAGE][early])
    assert not np.array_equal(s.scores[rl.TRIAGE], np.zeros(len(s)))
    assert np.array_equal(s.scores[rl.HINDSIGHT], s.severe.astype(float))
    assert s.rainy.dtype == bool and 0 < s.rainy.mean() < 1


def test_forward_scores_need_earlier_severe_events():
    events = [e for e in synthetic_events() if e.start_date >= "2020"]
    data = im.build_dataset(events, oni={})
    with pytest.raises(ValueError, match="no severe events before 2020"):
        rl.forward_scores(data, model="logistic regression")
