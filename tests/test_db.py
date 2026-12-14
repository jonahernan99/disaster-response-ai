"""The PostgreSQL store. Needs DISASTERAI_TEST_DSN; skipped otherwise (CI provides it)."""

import dataclasses

import pytest

from disasterai.db.load import LOADER_ONLY_RULES, RULES, LoadError, load_events


def count(conn, table="event"):
    return conn.execute(f"select count(*) from {table}").fetchone()[0]


def test_load_inserts_then_leaves_identical_rows_alone(pg, db_events, divipola_path):
    first = load_events(pg, db_events, divipola_path)
    assert (first.staged, first.inserted, first.updated, first.unchanged) == (3, 3, 0, 0)
    assert first.reference["admin2"] == 7
    assert first.reference["hazard"] == 19

    second = load_events(pg, db_events, divipola_path)
    assert (second.inserted, second.updated, second.unchanged, second.deleted) == (0, 0, 3, 0)
    assert count(pg) == 3


def test_load_stores_geography_and_reference_names(pg, db_events, divipola_path):
    load_events(pg, db_events, divipola_path)
    row = pg.execute(
        "select st_y(e.geom::geometry), st_x(e.geom::geometry), m.name, h.hazard_group "
        "from event e join admin2 m using (country_code, admin1_code, admin2_code) "
        "join hazard h using (hazard) where e.event_id = 'CO-wwkg-r6te-000001'"
    ).fetchone()
    assert row == (pytest.approx(6.246631), pytest.approx(-75.581775), "MEDELLÍN", "natural")
    calgary = pg.execute(
        "select total_cost, cost_currency, end_date::text from event where event_id = 'CA-cdd-1'"
    ).fetchone()
    assert calgary == (5_000_000, "CAD", "2013-07-01")


def test_load_updates_changed_rows_and_deletes_missing_ones(pg, db_events, divipola_path):
    load_events(pg, db_events, divipola_path)
    changed = dataclasses.replace(db_events[0], people_affected=150)
    report = load_events(pg, [changed, db_events[2]], divipola_path)
    assert (report.inserted, report.updated, report.unchanged, report.deleted) == (0, 1, 1, 1)
    assert pg.execute(
        "select people_affected from event where event_id = %s", (changed.event_id,)
    ).fetchone() == (150,)
    assert count(pg) == 2


def test_bad_rows_are_all_reported_and_nothing_is_written(pg, db_events, divipola_path):
    load_events(pg, db_events, divipola_path)
    good = dataclasses.replace(db_events[0], event_id="CO-wwkg-r6te-000009")
    bad = [
        good,
        dataclasses.replace(good, event_id="b1", start_date="1941-06-01", end_date="1914-11-15"),
        dataclasses.replace(good, event_id="b2", admin2_code="27086"),  # not in DIVIPOLA
        dataclasses.replace(good, event_id="b3", deaths=-1),
        dataclasses.replace(good, event_id="b4", hazard_group="technological"),
        dataclasses.replace(good, event_id="b5", latitude=None, longitude=None),
        dataclasses.replace(good, event_id="b6", latitude=-95.0),
        dataclasses.replace(good, event_id="b7", raw_type=None),
        good,  # the same id twice
    ]
    with pytest.raises(LoadError) as error:
        load_events(pg, bad, divipola_path)

    broken = {v.rule: v.rows for v in error.value.violations}
    assert broken == {
        "event_pkey": 2,
        "event_dates_ordered": 1,
        "event_admin2_known": 1,
        "event_counts_not_negative": 1,
        "event_hazard_group_matches": 1,
        "event_geom_matches_method": 1,
        "event_coordinates_valid": 1,
        "event_required_columns": 1,
    }
    assert "event_dates_ordered: 1 rows, e.g. b1" in str(error.value)
    assert count(pg) == 3  # the transaction rolled back; the earlier load is intact


def test_rules_match_the_constraints_of_the_schema(pg):
    constraints = {
        name
        for (name,) in pg.execute(
            "select conname from pg_constraint "
            "where conrelid = 'event'::regclass and contype in ('c', 'f', 'p')"
        )
    }
    checked = set(RULES) - LOADER_ONLY_RULES
    assert checked == constraints


@pytest.mark.parametrize(
    ("column", "value", "constraint"),
    [
        ("end_date", "'1914-11-15'", "event_dates_ordered"),
        ("deaths", "-1", "event_counts_not_negative"),
        ("cost_currency", "'CAD'", "event_cost_has_currency"),
        ("location_method", "'code'", "event_geom_matches_method"),
        ("hazard", "'meteor'", "event_hazard_known"),
        ("admin1_code", "'XX'", "event_admin1_known"),
    ],
)
def test_the_database_enforces_each_rule_by_name(
    pg, db_events, divipola_path, column, value, constraint
):
    import psycopg

    load_events(pg, db_events, divipola_path)
    with pytest.raises(psycopg.errors.IntegrityError) as error, pg.transaction():
        pg.execute(f"update event set {column} = {value} where event_id = 'CO-wwkg-r6te-000002'")
    assert error.value.diag.constraint_name == constraint
