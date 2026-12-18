"""Storing live alerts. Needs DISASTERAI_TEST_DSN; skipped otherwise."""

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from disasterai.live import Alert
from disasterai.live.ingest import ingest

T0 = datetime(2026, 12, 17, 18, 0, tzinfo=timezone.utc)


def quake(source_id="us1", minutes=0, **changes):
    alert = Alert(
        source="usgs",
        source_id=source_id,
        hazard="earthquake",
        title=f"M 5.0 - {source_id}",
        event_time=T0,
        modified=T0 + timedelta(minutes=minutes),
        latitude=1.15,
        longitude=-76.65,
        severity=5.0,
        alert_level="green",
    )
    return dataclasses.replace(alert, **changes)


def stored(conn, source_id="us1"):
    return conn.execute(
        "select severity, alert_level, revisions, modified from live_alert "
        "where source = 'usgs' and source_id = %s",
        (source_id,),
    ).fetchone()


def counts(report):
    return report.inserted, report.updated, report.unchanged, report.stale


def test_first_batch_inserts_and_a_repeat_changes_nothing(live_pg):
    batch = [quake("us1"), quake("us2")]
    assert counts(ingest(live_pg, "usgs", batch)) == (2, 0, 0, 0)
    assert counts(ingest(live_pg, "usgs", batch)) == (0, 0, 2, 0)
    assert stored(live_pg)[2] == 1  # revisions


def test_newer_version_replaces_and_the_old_one_is_kept(live_pg):
    ingest(live_pg, "usgs", [quake(minutes=0)])
    report = ingest(live_pg, "usgs", [quake(minutes=30, severity=5.4, alert_level="yellow")])
    assert counts(report) == (0, 1, 0, 0)
    severity, level, revisions, modified = stored(live_pg)
    assert (float(severity), level, revisions) == (5.4, "yellow", 2)
    assert modified == T0 + timedelta(minutes=30)
    history = live_pg.execute(
        "select modified, severity, alert_level from live_alert_version"
    ).fetchall()
    assert [(m, float(s), lvl) for m, s, lvl in history] == [(T0, 5.0, "green")]


def test_an_older_version_arriving_late_is_ignored(live_pg):
    ingest(live_pg, "usgs", [quake(minutes=30, severity=5.4)])
    report = ingest(live_pg, "usgs", [quake(minutes=0, severity=5.0)])
    assert counts(report) == (0, 0, 0, 1)
    assert float(stored(live_pg)[0]) == 5.4
    assert live_pg.execute("select count(*) from live_alert_version").fetchone() == (0,)


def test_a_batch_with_two_versions_keeps_the_newest(live_pg):
    report = ingest(live_pg, "usgs", [quake(minutes=30, severity=5.4), quake(minutes=0)])
    assert report.fetched == 1
    assert counts(report) == (1, 0, 0, 0)
    assert float(stored(live_pg)[0]) == 5.4


def test_merged_usgs_ids_replace_the_old_row(live_pg):
    ingest(live_pg, "usgs", [quake("at00abcd")])
    report = ingest(live_pg, "usgs", [quake("us7000abcd", minutes=5, aliases=("at00abcd",))])
    assert (report.inserted, report.merged) == (1, 1)
    ids = live_pg.execute("select source_id from live_alert").fetchall()
    assert ids == [("us7000abcd",)]


def test_every_run_is_logged(live_pg):
    ingest(live_pg, "usgs", [quake("us1"), quake("us2")])
    ingest(live_pg, "usgs", [quake("us1", minutes=1), quake("us2")])
    runs = live_pg.execute(
        "select source, fetched, inserted, updated, unchanged, stale, merged "
        "from ingest_run order by run_id"
    ).fetchall()
    assert runs == [("usgs", 2, 2, 0, 0, 0, 0), ("usgs", 2, 0, 1, 1, 0, 0)]


def test_a_batch_must_come_from_one_source(live_pg):
    with pytest.raises(ValueError, match="holds alerts from"):
        ingest(live_pg, "gdacs", [quake()])


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        ({"alert_level": "purple"}, "live_alert_level_known"),
        ({"hazard": "meteor"}, "live_alert_hazard_known"),
        ({"end_time": T0 - timedelta(days=1)}, "live_alert_times_ordered"),
    ],
)
def test_bad_alerts_are_refused_and_nothing_is_written(live_pg, changes, constraint):
    import psycopg

    with pytest.raises(psycopg.errors.IntegrityError) as error:
        ingest(live_pg, "usgs", [quake("us9"), quake(**changes)])
    assert error.value.diag.constraint_name == constraint
    assert live_pg.execute("select count(*) from live_alert").fetchone() == (0,)
    assert live_pg.execute("select count(*) from ingest_run").fetchone() == (0,)
