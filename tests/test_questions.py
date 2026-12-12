import numpy as np
import pytest

from disasterai.analytics import questions as q
from disasterai.colombia import DEPARTMENTS, NATURAL_REGIONS
from disasterai.events import Event


def event(date, hazard, department="05", people=None, country="CO"):
    return Event(
        event_id=f"{date}-{hazard}-{department}-{people}",
        country=country,
        source="test",
        dataset="test",
        start_date=date,
        end_date=None,
        raw_type=hazard,
        hazard=hazard,
        hazard_group="natural",
        admin1_code=department,
        people_affected=people,
    )


def test_every_department_has_a_region():
    assert set(NATURAL_REGIONS) == set(DEPARTMENTS)


def test_colombian_keeps_only_colombia():
    events = [event("2020-01-01", "flood"), event("2020-01-01", "flood", country="CA")]
    assert len(q.colombian(events)) == 1


def test_seasonality_finds_the_peak_months():
    events = [event(f"{year}-05-10", "flood") for year in (2020, 2021) for _ in range(30)]
    events += [event(f"{year}-{m:02d}-10", "flood") for year in (2020, 2021) for m in range(1, 13)]
    result = q.seasonality(events, hazards=["flood"])
    flood = result["hazards"]["flood"]
    assert result["years"] == [2020, 2021]
    assert flood["n"] == 84
    assert flood["peak_months"][0] == "May"
    assert flood["p_value"] < 1e-6


def test_regions_cross_tab_and_residuals():
    events = [event("2020-01-01", "wildfire", "50") for _ in range(40)]  # Orinoquía
    events += [event("2020-01-01", "mass_movement", "05") for _ in range(40)]  # Andean
    events += [event("2020-01-01", "wildfire", "05") for _ in range(10)]
    events += [event("2020-01-01", "flood", None)]  # no department: left out
    result = q.regions(events, hazards=["wildfire", "mass_movement"])
    assert result["regions"] == ["Andean", "Orinoquía"]
    assert result["table"] == [[10, 40], [40, 0]]
    assert result["n"] == 90
    assert result["adjusted_residuals"][1][0] > 2  # more wildfires than expected in Orinoquía
    assert result["cells"] == 4


def test_impacts_compares_people_affected():
    rng = np.random.default_rng(0)
    events = [event("2020-01-01", "flood", people=int(v)) for v in rng.poisson(50, 200)]
    events += [event("2020-01-01", "storm", people=int(v)) for v in rng.poisson(5, 200)]
    events += [event("2020-01-01", "storm", people=None)]  # unknown: left out
    result = q.impacts(events, hazards=["flood", "storm"])
    assert result["groups"] == ["flood", "storm"]
    assert result["sizes"] == [200, 200]
    assert result["pairs"][0]["prob_a_greater"] > 0.95
    assert result["kruskal_p"] < 1e-10


def test_deseasonalize_removes_each_calendar_months_level():
    months = [(2020, m) for m in range(1, 13)] + [(2021, m) for m in range(1, 13)]
    counts = [10 * m for m in range(1, 13)] * 2  # same seasonal shape both years
    assert q.deseasonalize(counts, months) == pytest.approx([0.0] * 24)


def test_enso_links_counts_to_the_index():
    months = [(y, m) for y in range(2019, 2026) for m in range(1, 13)]
    oni = {month: float(np.sin(i / 8)) for i, month in enumerate(months)}
    events = []
    for month, value in oni.items():
        date = f"{month[0]}-{month[1]:02d}-15"
        events += [event(date, "flood") for _ in range(int(20 - 15 * value))]  # more in La Niña
        events += [event(date, "wildfire") for _ in range(int(20 + 15 * value))]
    result = q.enso(events, oni)
    assert len(result["months"]) == 84
    wet, fire = result["series"]["wet"], result["series"]["wildfire"]
    assert wet["spearman"] < -0.9 and fire["spearman"] > 0.9
    assert wet["p_value"] < 0.05 and fire["p_value"] < 0.05
    assert wet["expected_sign"] == "negative"
    assert sum(wet["months_by_phase"].values()) == 84


def test_run_all_returns_every_question():
    months = [(y, m) for y in range(2019, 2026) for m in range(1, 13)]
    oni = {month: float(np.cos(i / 6)) for i, month in enumerate(months)}
    rng = np.random.default_rng(3)
    hazards = ["flood", "mass_movement", "storm", "wildfire", "structural_fire"]
    departments = ["05", "08", "19", "50", "18", "88"]
    events = [
        event(
            f"{y}-{m:02d}-01",
            hazards[rng.integers(5)],
            departments[rng.integers(6)],
            int(rng.poisson(10)),
        )
        for (y, m) in months
        for _ in range(12)
    ]
    result = q.run_all(events, oni)
    assert set(result) == {"events", "period", "seasonality", "regions", "impacts", "enso"}
    assert result["events"] == 84 * 12
