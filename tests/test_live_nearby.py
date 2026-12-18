"""Alerts near Colombian municipalities. Needs DISASTERAI_TEST_DSN; skipped otherwise."""

import dataclasses
from datetime import datetime, timedelta, timezone

from test_live_ingest import quake

from disasterai.cli import main
from disasterai.db.load import load_events
from disasterai.live.ingest import ingest
from disasterai.live.nearby import near_colombia

NOW = datetime.now(timezone.utc)


def flood(source_id, latitude, longitude, days_ago=1):
    return dataclasses.replace(
        quake(source_id),
        source="gdacs",
        hazard="flood",
        title=f"Flood {source_id}",
        latitude=latitude,
        longitude=longitude,
        event_time=NOW - timedelta(days=days_ago),
        modified=NOW - timedelta(days=days_ago),
    )


def test_alerts_get_the_nearest_municipality_and_its_past_events(live_pg, db_events, divipola_path):
    load_events(live_pg, db_events, divipola_path)  # one past flood in Medellín
    ingest(
        live_pg,
        "gdacs",
        [
            flood("FL1", 6.30, -75.55),  # about 7 km from Medellín's centre
            flood("FL2", 1.25, -77.30),  # Pasto, no past flood there
            flood("FL3", -58.9, -25.6),  # South Atlantic: nowhere near
            flood("FL4", 6.25, -75.58, days_ago=90),  # too old
        ],
    )
    rows = near_colombia(live_pg, km=50, days=30)
    assert [(r["source_id"], r["municipality"], r["past_events"]) for r in rows] == [
        ("FL1", "MEDELLÍN", 1),
        ("FL2", "PASTO", 0),
    ]
    assert 5 < rows[0]["km"] < 10
    assert rows[0]["department"] == "Antioquia"


def test_the_nearest_centre_is_found_with_the_gist_index(live_pg, db_events, divipola_path):
    load_events(live_pg, db_events, divipola_path)
    # Seven municipalities fit in one page, so forbid the cheap plans (read all and sort) to
    # see whether the index *can* return the nearest centre directly.
    with live_pg.transaction(force_rollback=True):
        live_pg.execute("set local enable_seqscan = off")
        live_pg.execute("set local enable_sort = off")
        plan = "\n".join(
            row[0]
            for row in live_pg.execute(
                "explain select admin2_code from admin2 where country_code = 'CO' "
                "and centre is not null order by centre <-> "
                "'SRID=4326;POINT(-75.58 6.25)'::geography limit 1"
            )
        )
    assert "Index Scan using admin2_centre_idx" in plan
    assert "Order By: (centre <-> " in plan


def test_cli_live_near(live_pg, db_events, divipola_path, monkeypatch, capsys):
    import os

    from conftest import TEST_DSN_ENVIRONMENT

    load_events(live_pg, db_events, divipola_path)
    schema = live_pg.execute("select current_schema()").fetchone()[0]
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema},public")
    dsn = os.environ[TEST_DSN_ENVIRONMENT]
    assert main(["live", "near", "--dsn", dsn]) == 0
    assert "no alert of the last 30 days within 100 km" in capsys.readouterr().out
    ingest(live_pg, "gdacs", [flood("FL1", 6.30, -75.55)])
    assert main(["live", "near", "--dsn", dsn, "--km", "20"]) == 0
    out = capsys.readouterr().out
    assert "gdacs flood (green): Flood FL1" in out
    assert "from MEDELLÍN (Antioquia); 1 past flood events there" in out
