import numpy as np

from disasterai.analytics import figures
from disasterai.analytics import questions as q
from disasterai.events import Event


def make_events():
    rng = np.random.default_rng(5)
    hazards = ["flood", "mass_movement", "storm", "wildfire", "structural_fire"]
    departments = ["05", "08", "19", "50", "18", "88"]
    events = []
    for year in range(2019, 2026):
        for month in range(1, 13):
            for i in range(10):
                events.append(
                    Event(
                        event_id=f"{year}-{month}-{i}",
                        country="CO",
                        source="test",
                        dataset="test",
                        start_date=f"{year}-{month:02d}-01",
                        end_date=None,
                        raw_type="x",
                        hazard=hazards[rng.integers(5)],
                        hazard_group="natural",
                        admin1_code=departments[rng.integers(6)],
                        people_affected=int(rng.poisson(10)),
                    )
                )
    return events


def test_all_figures_are_written(tmp_path):
    months = [(y, m) for y in range(2019, 2026) for m in range(1, 13)]
    oni = {month: float(np.sin(i / 7)) for i, month in enumerate(months)}
    results = q.run_all(make_events(), oni)
    paths = figures.all_figures(results, tmp_path / "figures")
    assert set(paths) == {"seasonality", "regions", "impacts", "enso"}
    for path in paths.values():
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
