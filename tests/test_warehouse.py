"""The star schema. Needs DISASTERAI_TEST_DSN; skipped otherwise (CI provides it)."""

import dataclasses
from datetime import date

import pytest

from disasterai.db.load import load_events
from disasterai.warehouse.build import SEVERE_PEOPLE, build


@pytest.fixture
def loaded(pg, db_events, divipola_path):
    nowhere = dataclasses.replace(
        db_events[1],
        event_id="CO-wwkg-r6te-000003",
        admin1_code=None,
        location_method="none",
        people_affected=0,
    )
    load_events(pg, [*db_events, nowhere], divipola_path)
    return pg


def fact(conn, event_id):
    """The fact of one event joined to its dimensions, as a dict."""
    cursor = conn.execute(
        "select f.*, h.hazard, p.level, p.admin1_name, p.admin2_name, p.natural_region, "
        "p.latitude, s.dataset_id, d.full_date, d.day_name, d.is_weekend, d.colombia_season, "
        "d.quarter, d.iso_week "
        "from fact_event f join dim_hazard h using (hazard_key) join dim_place p using "
        "(place_key) join dim_source s using (source_key) "
        "join dim_date d on d.date_key = f.start_date_key where f.event_id = %s",
        (event_id,),
    )
    names = [c.name for c in cursor.description]
    return dict(zip(names, cursor.fetchone(), strict=True))


def test_build_loads_one_fact_per_event_with_its_dimensions(loaded):
    report = build(loaded)
    assert (report.inserted, report.updated, report.unchanged, report.deleted) == (4, 0, 0, 0)
    days = (date(2022, 12, 31) - date(2013, 1, 1)).days + 1  # whole years, first to last
    assert report.dimensions["dim_date"] == days + 1  # and the "not recorded" row
    assert report.dimensions["dim_hazard"] == 19
    # One place per country, per department or province and per municipality.
    places = loaded.execute(
        "select (select count(*) from country) + (select count(*) from admin1) "
        "+ (select count(*) from admin2)"
    ).fetchone()[0]
    assert report.dimensions["dim_place"] == places == 2 + 46 + 7  # 33 + 13 first-level areas

    medellin = fact(loaded, "CO-wwkg-r6te-000001")
    assert (medellin["level"], medellin["admin2_name"], medellin["natural_region"]) == (
        "admin2",
        "MEDELLÍN",
        "Andean",
    )
    assert medellin["latitude"] == pytest.approx(6.246631)
    assert medellin["people_affected"] == 120 and medellin["is_severe"] is True
    assert medellin["end_date_key"] == -1 and medellin["duration_days"] is None
    # 10 April 2022 was a Sunday in the first rainy season.
    assert (medellin["day_name"], medellin["is_weekend"], medellin["colombia_season"]) == (
        "Sunday",
        True,
        "rainy",
    )
    assert (medellin["quarter"], medellin["iso_week"]) == (2, 14)

    narino = fact(loaded, "CO-wwkg-r6te-000002")
    assert (narino["level"], narino["natural_region"], narino["admin2_name"]) == (
        "admin1",
        "Pacific",
        None,
    )
    assert narino["people_affected"] is None and narino["is_severe"] is None  # not recorded

    calgary = fact(loaded, "CA-cdd-1")
    assert (calgary["end_date_key"], calgary["duration_days"]) == (20130701, 13)
    assert calgary["natural_region"] is None and calgary["total_cost"] == 5_000_000

    nowhere = fact(loaded, "CO-wwkg-r6te-000003")
    assert (nowhere["level"], nowhere["admin1_name"]) == ("country", None)
    assert nowhere["is_severe"] is False  # a recorded zero is not missing


def test_build_again_changes_nothing_and_keeps_keys(loaded, db_events, divipola_path):
    build(loaded)
    keys = loaded.execute("select place_key, hazard_key from fact_event order by 1, 2").fetchall()
    again = build(loaded)
    assert (again.inserted, again.updated, again.unchanged, again.deleted) == (0, 0, 4, 0)
    assert (
        loaded.execute("select place_key, hazard_key from fact_event order by 1, 2").fetchall()
        == keys
    )

    changed = dataclasses.replace(db_events[0], people_affected=50)
    load_events(loaded, [changed, db_events[2]], divipola_path)
    third = build(loaded)
    assert (third.inserted, third.updated, third.unchanged, third.deleted) == (0, 1, 1, 2)
    assert fact(loaded, changed.event_id)["is_severe"] is False


def test_enso_reaches_the_date_dimension(loaded):
    oni = {(2022, m): -1.0 for m in range(1, 13)} | {(2013, m): 0.1 for m in range(1, 13)}
    report = build(loaded, oni)
    assert report.dimensions["enso_month"] == 24
    rows = dict(
        loaded.execute(
            "select full_date, enso_phase from dim_date where full_date in "
            "('2022-04-10', '2013-06-19', '2016-01-01')"
        ).fetchall()
    )
    assert rows == {
        date(2022, 4, 10): "la_nina",
        date(2013, 6, 19): "neutral",
        date(2016, 1, 1): None,
    }
    assert loaded.execute("select oni from dim_date where full_date = '2022-04-10'").fetchone() == (
        pytest.approx(-1.0),
    )


def test_build_needs_events(pg):
    with pytest.raises(ValueError, match="event table is empty"):
        build(pg)


def test_severe_threshold_matches_the_triage_model():
    from disasterai.ml.impact import SEVERE_PEOPLE as TRIAGE_SEVERE

    assert SEVERE_PEOPLE == TRIAGE_SEVERE


def test_reconcile_passes_after_a_build(loaded):
    from disasterai.warehouse.check import CHECKS, reconcile

    build(loaded)
    results = reconcile(loaded)
    assert len(results) == len(CHECKS)
    failed = [r for r in results if not r.passed]
    assert failed == []
    by_name = {r.name: r.summary for r in results}
    assert by_name["events"] == "4"
    assert by_name["total people affected"] == "120"
    assert by_name["recorded people affected counts"] == "2"  # Medellín and the zero
    assert by_name["events by hazard"] == "2 groups"


def test_reconcile_finds_a_tampered_fact(loaded):
    from disasterai.warehouse.check import reconcile

    build(loaded)
    loaded.execute("update fact_event set people_affected = 999 where event_id = 'CA-cdd-1'")
    loaded.execute(
        "update fact_event set hazard_key = (select hazard_key from dim_hazard "
        "where hazard = 'storm') where event_id = 'CO-wwkg-r6te-000002'"
    )
    failed = {r.name: r.summary for r in reconcile(loaded) if not r.passed}
    assert failed["total people affected"] == "source (120,) but warehouse (1119,)"
    assert failed["recorded people affected counts"].startswith("source (2,)")
    assert failed["events by hazard"] == "source ('wildfire', 2) but warehouse ('storm', 1)"
    assert "events" not in failed


def test_catalog_reads_columns_and_foreign_keys(loaded):
    from disasterai.warehouse.catalog import columns, foreign_keys

    build(loaded)
    fact_columns = {c.name: c for c in columns(loaded, "fact_event")}
    assert fact_columns["event_id"].primary_key and not fact_columns["event_id"].nullable
    assert (
        fact_columns["people_affected"].nullable
        and fact_columns["total_cost"].type == "numeric(16,2)"
    )
    keys = {(k.table, k.column): (k.references, k.referenced_column) for k in foreign_keys(loaded)}
    assert keys[("fact_event", "place_key")] == ("dim_place", "place_key")
    assert keys[("fact_event", "end_date_key")] == ("dim_date", "date_key")
    assert sum(1 for k in keys if k[0] == "fact_event") == 5


def test_export_writes_csv_for_power_bi(loaded, tmp_path):
    import csv

    from disasterai.warehouse.export import export

    build(loaded)
    written = export(loaded, tmp_path)
    assert written["fact_event"] == 4 and set(written) == {
        "fact_event",
        "dim_date",
        "dim_hazard",
        "dim_place",
        "dim_source",
    }
    with (tmp_path / "fact_event.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    medellin = next(r for r in rows if r["event_id"] == "CO-wwkg-r6te-000001")
    assert medellin["is_severe"] == "true" and medellin["deaths"] == ""  # null stays empty
    with (tmp_path / "dim_date.csv").open(encoding="utf-8") as handle:
        first = next(csv.DictReader(handle))
    assert first["date_key"] == "20130101"  # no blank date: Power BI's date-table rule
    assert written["dim_date"] == loaded.execute("select count(*) - 1 from dim_date").fetchone()[0]
    with (tmp_path / "relationships.csv").open(encoding="utf-8") as handle:
        relationships = list(csv.DictReader(handle))
    assert len(relationships) == 5
    inactive = [r["from_column"] for r in relationships if r["active"] == "false"]
    assert inactive == ["end_date_key"]
    assert {r["to_table"] for r in relationships} == {
        "dim_date",
        "dim_hazard",
        "dim_place",
        "dim_source",
    }


def test_cli_build_check_export_and_report(loaded, tmp_path, capsys, monkeypatch):
    import os

    from conftest import TEST_DSN_ENVIRONMENT

    from disasterai.cli import main

    schema = loaded.execute("select current_schema()").fetchone()[0]
    monkeypatch.setenv("DISASTERAI_DSN", os.environ[TEST_DSN_ENVIRONMENT])
    common = ["--schema", schema]
    oni = tmp_path / "oni.ascii.txt"
    oni.write_text(" SEAS  YR   TOTAL   ANOM\n  DJF 2022  25.00  -1.00\n", encoding="utf-8")

    assert main(["dw", "build", *common, "--oni", str(oni)]) == 0
    out = capsys.readouterr().out
    assert "4 facts: 4 inserted" in out and "reconciliation: 16 of 16 checks pass" in out
    assert main(["dw", "check", *common]) == 0

    assert main(["dw", "export", *common, "--out", str(tmp_path / "csv")]) == 0
    assert (tmp_path / "csv" / "fact_event.csv").exists()

    report = tmp_path / "warehouse"
    assert main(["dw", "report", *common, "--oni", str(oni), "--out", str(report)]) == 0
    readme = (report / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Module 4 (started early): a star schema for reporting")
    assert "```mermaid\nerDiagram\n    dim_date ||--o{ fact_event" in readme
    assert "## Reconciliation: 16 of 16 checks pass" in readme
    assert "| immediately again | 0 | 0 | 4 | 0 |" in readme
    assert "| Andean |" in readme  # the Medellín flood, in a rainy month

    loaded.execute("update fact_event set deaths = 1 where event_id = 'CO-wwkg-r6te-000001'")
    assert main(["dw", "check", *common]) == 1
    assert "FAILED total deaths" in capsys.readouterr().err
