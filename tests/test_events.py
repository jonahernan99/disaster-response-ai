from disasterai.events import FIELDS, Event, read_events, write_events


def make_event(**overrides):
    values = dict(
        event_id="CO-x-000001",
        country="CO",
        source="ungrd",
        dataset="x",
        start_date="2025-01-01",
        end_date=None,
        raw_type="INUNDACION",
        hazard="flood",
        hazard_group="natural",
    )
    values.update(overrides)
    return Event(**values)


def test_round_trip_keeps_types_and_missing_values(tmp_path):
    events = [
        make_event(deaths=0, people_affected=12, latitude=6.25, total_cost=1.5e6),
        make_event(event_id="CO-x-000002", description='Line one\nline two, "quoted"'),
    ]
    path = tmp_path / "out" / "events.csv"
    assert write_events(events, path) == 2
    assert read_events(path) == events


def test_header_order_matches_the_dataclass(tmp_path):
    path = tmp_path / "events.csv"
    write_events([make_event()], path)
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(FIELDS)
