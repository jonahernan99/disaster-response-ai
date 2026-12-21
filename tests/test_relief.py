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


def test_q_update_discounts_by_days_between_decisions():
    learner = rl.QLearner(teams=2, edges=[0.5], gamma=0.5)
    high, low = (1, 0.9, False), (2, 0.1, True)
    learner._q[learner._base(low) + 1] = 4.0  # sending at 'low' is worth 4
    learner.update(high, True, 1, low, days=2)  # first visit: step size 1
    assert learner.q[1, 1, 0, 1] == pytest.approx(1 + 0.5**2 * 4)
    learner.update(high, True, 0, None, days=0)  # second visit: step 2**-0.7 toward 0
    assert learner.q[1, 1, 0, 1] == pytest.approx(2 * (1 - 2**-0.7))
    assert learner.q.shape == (3, 2, 2, 2)


def test_q_learner_ties_send_and_greedy_follows_values():
    learner = rl.QLearner(teams=1, edges=[0.5], epsilon=0.0)
    state = (1, 0.2, False)
    assert learner(state) is True  # untrained: first come, first served
    learner._q[learner._base(state)] = 0.3  # waiting is worth more
    assert learner(state) is False
    assert learner.lowest_sent().tolist() == [[1, 0]]  # dry: only the high bucket; rainy: all


def scarce_stream(years, seed=0):
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(365 * len(years)), 4)
    severe = rng.random(len(days)) < 0.25
    scores = np.clip(np.where(severe, 0.65, 0.35) + rng.normal(0, 0.15, len(days)), 0, 1)
    s = stream(days, severe, scores)
    s.years = np.array(years)[days // 365]
    return s


def test_q_learning_learns_to_keep_scarce_teams_for_likely_severe_reports():
    s = scarce_stream([2020, 2021, 2022])
    train, valid = s.years_in(range(2020, 2022)), s.year(2022)
    checks = []
    learner, curve = rl.q_learn(
        train,
        teams=2,
        episodes=400,
        seed=1,
        check=lambda q: (
            checks.append(1) or rl.mean_reached(valid, 2, q, rl.orders(valid, 1, 0), rl.TRIAGE)
        ),
        check_every=100,
    )
    assert [e for e, _ in curve] == [100, 200, 300, 400] and len(checks) == 4
    assert learner.exploring is False
    replays = rl.orders(valid, 3, 5)
    first = rl.mean_reached(valid, 2, rl.first_come, replays, rl.TRIAGE)
    learned = rl.mean_reached(valid, 2, learner, replays, rl.TRIAGE)
    assert learned > 1.2 * first
    # Dry season only (the stream has no rainy days, so rainy states keep the default).
    # With one free team it waits for scores at least as high as with two.
    one_free, two_free = learner.lowest_sent()[:, 0]
    assert one_free >= two_free >= 3


def scored_years():
    s = scarce_stream([2020, 2021, 2022, 2023, 2024, 2025], seed=2)
    s.scores[rl.HAZARD] = np.full(len(s), 0.25)  # one hazard: the baseline cannot rank
    return s


def test_evaluate_teams_follows_the_protocol():
    result = rl.evaluate_teams(
        scored_years(), teams=2, orderings=8, episodes=200, seeds=2, gammas=(0.8, 0.9)
    )
    assert result["gamma"] in (0.8, 0.9)
    assert set(result["validation"]["Q-learning by discount"]) == {0.8, 0.9}
    test = result["test"]
    assert set(test) == {*rl.POLICIES, rl.HINDSIGHT}
    assert test[rl.HINDSIGHT]["share_of_hindsight"] == 1
    for name in rl.POLICIES:
        assert test[name]["severe_reached"] <= test[rl.HINDSIGHT]["severe_reached"]
    assert (
        test["triage threshold"]["severe_reached"]
        > test["first come, first served"]["severe_reached"]
    )
    low, high = result["q_seed_range"]
    assert low <= test["Q-learning"]["severe_reached"] <= high
    assert len(result["curve"]) == 10 and result["curve"][-1][0] == 200
    assert len(result["lowest_sent"]) == 2 and len(result["edges"]) == 9
    gap = result["differences"]["triage threshold - first come, first served"]
    assert gap[0] <= gap[1] and gap[1] > 0


def test_evaluate_teams_needs_severe_events_in_every_period():
    s = scored_years()
    s.severe = s.severe & (s.years != 2025)
    with pytest.raises(ValueError, match="test years hold no severe events"):
        rl.evaluate_teams(s, teams=2, orderings=2, episodes=10, seeds=1, gammas=(0.9,))


def test_report_and_cli(tmp_path, capsys):
    import json

    from disasterai.cli import main
    from disasterai.events import write_events

    events_csv = tmp_path / "events.csv"
    write_events(synthetic_events(), events_csv)
    oni = tmp_path / "oni.ascii.txt"
    oni.write_text(" SEAS  YR   TOTAL   ANOM\n  DJF 2019  26.00   0.50\n", encoding="utf-8")
    out = tmp_path / "relief"
    args = ["relief", "--events", str(events_csv), "--oni", str(oni), "--out", str(out)]
    assert (
        main([*args, "--teams", "1", "3", "--orderings", "4", "--episodes", "50", "--seeds", "1"])
        == 0
    )
    printed = capsys.readouterr().out
    assert "  1 teams: first come" in printed and "report:" in printed

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Module 3: where should a few response teams go?")
    assert "## Test year 2025: severe events reached" in readme
    assert "**A risk score matters most when teams are scarce.**" in readme
    assert "states with 4 or more free teams merged" in readme
    assert "**Q-learning against the fixed threshold: a small edge at most.**" in readme
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert [r["teams"] for r in res["by_teams"]] == [1, 3]
    assert res["settings"] == {"orderings": 4, "episodes": 50, "seeds": 1, "free_cap": 4}
    for name in ("policies", "policy_map", "learning"):
        assert (out / "figures" / f"{name}.png").stat().st_size > 10_000


def test_cut_of_a_bucket():
    from disasterai.ml.relief_report import _cut, _teams_list

    edges = [0.1, 0.2, 0.3]
    assert [_cut(b, edges) for b in range(5)] == [0.0, 0.1, 0.2, 0.3, 1.0]
    assert _teams_list([2]) == "2" and _teams_list([2, 4, 8]) == "2, 4 and 8"
