import numpy as np
import pytest

from disasterai.events import Event
from disasterai.ml import profiles as pr

MIXES = {  # three clear hazard mixes, 20 events per municipality
    "05": {"mass_movement": 9, "wildfire": 8, "flood": 3},  # Antioquia (Andean)
    "08": {"wildfire": 16, "flood": 2, "storm": 2},  # Atlántico (Caribbean)
    "27": {"flood": 11, "storm": 5, "earthquake": 4},  # Chocó (Pacific); earthquake -> other
}


def make_events(per_department=12, years=(2019, 2025)):
    events = []
    for dept, mix in MIXES.items():
        for m in range(per_department):
            code = f"{dept}{m + 1:03d}"
            n = 0
            # 0-3 extra structural fires and 0-2 extra storms: no two municipalities alike
            varied = {**mix, "structural_fire": m % 4, "storm": mix.get("storm", 0) + m % 3}
            for hazard, count in varied.items():
                for _ in range(count):
                    year = years[0] + n % (years[1] - years[0] + 1)
                    events.append(
                        Event(
                            event_id=f"CO-x-{code}-{n}",
                            country="CO",
                            source="ungrd",
                            dataset="x",
                            start_date=f"{year}-03-01",
                            end_date=None,
                            raw_type=hazard,
                            hazard=hazard,
                            hazard_group="natural",
                            admin1_code=dept,
                            admin2_code=code,
                            admin2_name=f"M{code}",
                            latitude=6.0 + m * 0.01,
                            longitude=-75.0,
                            location_method="code",
                            people_affected=10 if hazard == "flood" else 1,
                        )
                    )
                    n += 1
    return events


def test_municipality_table_counts_parts_and_years():
    events = make_events()
    small = [e for e in events if e.admin2_code == "05001"][:5]
    for e in small:  # a municipality with only five events is left out
        e_copy = Event(**{**e.__dict__, "admin2_code": "05999", "event_id": e.event_id + "s"})
        events.append(e_copy)
    table = pr.municipality_table(events)
    assert len(table.codes) == 36
    assert table.excluded == 1
    assert table.years == 7
    row = table.counts[table.codes.index("27002")]  # m = 1: one extra fire, one extra storm
    assert dict(zip(pr.PARTS, row, strict=True)) == {
        "flood": 11,
        "mass_movement": 0,
        "wildfire": 0,
        "storm": 6,
        "structural_fire": 1,
        "other": 4,
    }
    assert table.events_per_year[0] == pytest.approx(20 / 7)  # 05001: m = 0, no extras
    assert table.people_per_year[table.codes.index("27001")] == pytest.approx((110 + 9) / 7)
    assert set(table.regions) == {"Andean", "Caribbean", "Pacific"}


def test_municipality_table_needs_located_events():
    with pytest.raises(ValueError, match="no Colombian events"):
        pr.municipality_table([])


def test_clr_and_closure_round_trip():
    counts = np.array([[9.5, 0.5, 4.5], [1.0, 1.0, 1.0]]) - 0.5
    x = pr.clr(counts)
    assert np.allclose(x.sum(axis=1), 0)
    assert np.allclose(pr.closure(x), (counts + 0.5) / (counts + 0.5).sum(axis=1, keepdims=True))


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        (
            [
                {"k": 2, "silhouette": 0.22, "stability": 0.9},
                {"k": 3, "silhouette": 0.23, "stability": 0.85},
            ],
            3,
        ),
        (
            [
                {"k": 2, "silhouette": 0.22, "stability": 0.9},
                {"k": 3, "silhouette": 0.30, "stability": 0.6},
            ],
            2,
        ),
        (
            [
                {"k": 2, "silhouette": 0.4, "stability": 0.5},
                {"k": 3, "silhouette": 0.3, "stability": 0.7},
            ],
            3,
        ),
    ],
)
def test_choose_k_prefers_stable_partitions(candidates, expected):
    assert pr.choose_k(candidates) == expected


def test_profile_name():
    assert pr.profile_name(np.array([0.1, 0.05, 0.65, 0.1, 0.05, 0.05])) == "wildfires (65%)"
    assert pr.profile_name(np.array([0.46, 0.06, 0.07, 0.18, 0.09, 0.14])) == (
        "floods (46%) and storms (18%)"
    )


def test_fit_profiles_recovers_the_three_mixes():
    result = pr.fit_profiles(pr.municipality_table(make_events()), boots=10)
    assert result.k == 3
    by_department = {}
    for code, label in zip(result.table.codes, result.labels, strict=True):
        by_department.setdefault(code[:2], set()).add(int(label))
    assert all(len(labels) == 1 for labels in by_department.values())  # one cluster each
    assert len({next(iter(v)) for v in by_department.values()}) == 3
    best = next(c for c in result.candidates if c["k"] == 3)
    assert best["silhouette"] > 0.6 and best["stability"] > 0.95
    names = result.names()
    assert any(name.startswith("wildfires") for name in names)
    assert sum(result.region_table()["Pacific"]) == 12
    assert result.pca_scores.shape == (36, 2)
    assert sum(result.pca_variance) == pytest.approx(1)


def test_report_and_cli(tmp_path, capsys):
    from disasterai.cli import main
    from disasterai.events import write_events

    events_csv = tmp_path / "events.csv"
    write_events(make_events(), events_csv)
    out = tmp_path / "profiles"
    assert main(["profiles", "--events", str(events_csv), "--out", str(out), "--boots", "5"]) == 0
    printed = capsys.readouterr().out
    assert "36 municipalities in 3 profiles:" in printed

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Module 3: hazard profiles")
    assert "| 3 **(chosen)** |" in readme
    assert "| Pacific |" in readme
    rows = (out / "municipalities.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("admin2_code,municipality,department,region,profile")
    assert len(rows) == 37
    for name in ("mixes", "map", "biplot"):
        assert (out / "figures" / f"{name}.png").stat().st_size > 10_000
    import json

    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert res["k"] == 3 and sum(c["municipalities"] for c in res["clusters"]) == 36


def test_close_call_names_a_stable_rival_within_the_margin():
    from disasterai.ml.report import _close_call

    res = {
        "k": 3,
        "min_stability": 0.8,
        "candidates": [
            {"k": 2, "silhouette": 0.229, "stability": 0.91},
            {"k": 3, "silhouette": 0.232, "stability": 0.85},
            {"k": 4, "silhouette": 0.228, "stability": 0.70},  # close but unstable
            {"k": 5, "silhouette": 0.19, "stability": 0.95},  # stable but far
        ],
    }
    (sentence,) = _close_call(res, res["candidates"][1])
    assert sentence.startswith("k = 2 scores almost the same (silhouette 0.229")
