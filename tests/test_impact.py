import numpy as np
import pytest

from disasterai.events import Event
from disasterai.ml import impact as im


def event(i, day, hazard="flood", code="05001", people=0, dept=None):
    return Event(
        event_id=f"CO-x-{i:06d}",
        country="CO",
        source="ungrd",
        dataset="x",
        start_date=day,
        end_date=None,
        raw_type=hazard,
        hazard=hazard,
        hazard_group="natural",
        admin1_code=dept or code[:2],
        admin2_code=code,
        location_method="code",
        people_affected=people,
    )


def test_history_counts_only_earlier_days():
    events = [
        event(1, "2022-01-10", people=500),
        event(2, "2022-06-01"),
        event(3, "2022-06-01", people=200),  # same day as 2: not known when 2 is reported
        event(4, "2023-07-01", hazard="storm"),
        event(5, "2020-01-01", code="08001"),  # another place
    ]
    history = im.History(events)
    assert history.counts(events[1]) == (1, 1, 1)  # event 1 only
    assert history.counts(events[3]) == (0, 0, 2)  # past year empty; two severe floods in 2y
    assert history.counts(events[0]) == (0, 0, 0)


def test_build_dataset_features_and_exclusions():
    events = [
        event(1, "2022-01-10", people=500),
        event(2, "2022-03-05", hazard="wildfire", people=0),
        event(3, "2022-03-06", hazard="storm", code="27001"),
        Event(**{**event(4, "2022-04-01").__dict__, "admin2_code": None}),  # department only
    ]
    oni = {(2022, 1): -1.0, (2022, 3): -0.9}
    data = im.build_dataset(events, oni)
    assert data.event_ids == ["CO-x-000001", "CO-x-000003", "CO-x-000004"]  # no wildfire
    assert data.y.tolist() == [1, 0, 0]
    assert data.people.tolist() == [500, 0, 0]
    assert (data.days[1] - data.days[0]) == 55  # 10 January to 6 March
    part = data.subset(np.array([False, True, True]))
    assert part.people.tolist() == [0, 0] and part.days.tolist() == data.days[1:].tolist()
    names = data.feature_names
    row = dict(zip(names, data.x[1], strict=True))
    assert row["hazard=storm"] == 1 and row["region=Pacific"] == 1
    assert row["oni"] == -0.9
    assert row["log_events_past_year"] == pytest.approx(0)  # nothing earlier in Chocó
    january = dict(zip(names, data.x[0], strict=True))
    assert (january["month_sin"], january["month_cos"]) == pytest.approx((0, 1))
    assert dict(zip(names, data.x[2], strict=True))["municipality_known"] == 0
    # A department-level place only has department-level history, not its municipalities'.
    assert dict(zip(names, data.x[2], strict=True))["log_events_past_year"] == 0
    assert sorted(sum(data.groups.values(), [])) == list(range(len(names)))


def test_top_share_recall():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.linspace(1, 0, 10)  # highest risk first
    assert im.top_share_recall(y, p, share=0.2) == (0.5, pytest.approx(1 / 3))


def test_hazard_rate_baseline():
    x = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    y = np.array([1, 0, 0, 0])
    model = im.HazardRate([0, 1]).fit(x, y)
    assert model.predict_proba(x)[:, 1].tolist() == [0.5, 0.5, 0.0, 0.0]


def synthetic_events(seed=0):
    """Severity depends on hazard and on the place: floods in 'risky' places are severe."""
    rng = np.random.default_rng(seed)
    events = []
    places = [f"05{n:03d}" for n in range(1, 21)] + [f"27{n:03d}" for n in range(1, 21)]
    i = 0
    for year in range(2019, 2026):
        for _ in range(400):
            place = places[rng.integers(len(places))]
            hazard = ["flood", "mass_movement", "storm"][rng.integers(3)]
            risky = place.startswith("27")
            chance = 0.6 if (hazard == "flood" and risky) else 0.05
            day = f"{year}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            people = 300 if rng.random() < chance else 5
            events.append(event(i, day, hazard, place, people))
            i += 1
    return events


def test_evaluate_beats_the_baseline_on_learnable_data():
    data = im.build_dataset(synthetic_events(), oni={})
    result = im.evaluate(data, draws=200)
    assert result.counts == {"training": 2000, "validation": 400, "test": 400}
    assert not result.chosen.endswith("(baseline)")
    chosen, base = result.test[result.chosen], result.test["hazard rate (baseline)"]
    assert chosen["average_precision"] > base["average_precision"] + 0.1
    low, high = result.test_intervals["gain_over_baseline_ci"]
    assert 0 < low < high
    assert next(iter(result.importance)) in {"region", "hazard", "place history"}
    assert set(result.test_probabilities) == set(result.test)


def test_evaluate_needs_severe_events_in_every_period():
    events = [e for e in synthetic_events() if not e.start_date.startswith("2025")]
    with pytest.raises(ValueError, match="test years hold no severe events"):
        im.evaluate(im.build_dataset(events, oni={}))


def test_report_and_cli(tmp_path, capsys):
    import json

    from disasterai.cli import main
    from disasterai.events import write_events

    events_csv = tmp_path / "events.csv"
    write_events(synthetic_events(), events_csv)
    oni = tmp_path / "oni.ascii.txt"
    oni.write_text(" SEAS  YR   TOTAL   ANOM\n  DJF 2019  26.00   0.50\n", encoding="utf-8")
    out = tmp_path / "impact"
    args = ["impact", "--events", str(events_csv), "--oni", str(oni), "--out", str(out)]
    assert main([*args, "--draws", "100"]) == 0
    assert "chosen on validation:" in capsys.readouterr().out

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Module 3: which reported emergencies will affect 100+ people?")
    assert "**(chosen on validation)**" in readme
    assert "**Calibration.**" in readme
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert res["events"] == {"training": 2000, "validation": 400, "test": 400}
    assert len(res["calibration"]) == 10
    for name in ("pr_curves", "calibration", "importance"):
        assert (out / "figures" / f"{name}.png").stat().st_size > 10_000


def test_calibration_sentence():
    from disasterai.ml.impact_report import _calibration_sentence

    rows = [{"predicted": 0.1, "observed": 0.12}, {"predicted": 0.46, "observed": 0.66}]
    sentence = _calibration_sentence(rows)
    assert "within 2 percentage points" in sentence
    assert "underestimates: it predicts 46% on average and 66% were severe" in sentence
