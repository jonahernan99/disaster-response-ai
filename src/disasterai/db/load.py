"""Load the reference tables and the events table into PostgreSQL in one transaction.

The events go through a temporary staging table filled with ``COPY`` (fast bulk load). Every
rule is checked on the staging table first, so a bad build is reported in full (how many rows
break each rule, with examples) and nothing is written. Valid rows are then upserted: new
events are inserted, changed events updated, identical ones left alone, and events of the
same datasets that are no longer in the file are deleted. Running the load twice changes
nothing the second time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import astuple, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from disasterai import canada, colombia
from disasterai.events import FIELDS, Event
from disasterai.hazards import HazardTable

if TYPE_CHECKING:
    import psycopg

COUNTRIES = {"CA": "Canada", "CO": "Colombia"}

STAGING = """
create temp table event_staging (
    event_id text, country char(2), source text, dataset text,
    start_date date, end_date date, raw_type text, hazard text, hazard_group text,
    admin1_code text, admin1_name text, admin2_code text, admin2_name text, place text,
    latitude double precision, longitude double precision, location_method text,
    deaths integer, injured integer, missing integer, people_affected integer,
    families_affected integer, evacuated integer, homes_destroyed integer,
    homes_damaged integer, total_cost numeric, cost_currency text, description text
) on commit drop
"""

_MAPPED = "('code', 'name', 'point', 'polygon_mean')"

# Rule name -> condition that is TRUE for a bad staging row ``s``. Names match the schema's
# constraints, except those marked "loader only" (the database enforces them another way).
RULES: dict[str, str] = {
    # Loader only: the database enforces these with NOT NULL.
    "event_required_columns": (
        "s.event_id is null or s.dataset is null or s.country is null or s.start_date is null "
        "or s.raw_type is null or s.hazard is null or s.location_method is null"
    ),
    "event_pkey": (
        "exists (select 1 from event_staging t where t.event_id = s.event_id and t.ctid <> s.ctid)"
    ),
    "event_dataset_known": (
        "not exists (select 1 from dataset d "
        "where d.dataset_id = s.dataset and d.country_code = s.country)"
    ),
    "event_hazard_known": "not exists (select 1 from hazard h where h.hazard = s.hazard)",
    # Loader only: hazard_group is not stored in event; it must agree with the hazard table.
    "event_hazard_group_matches": (
        "exists (select 1 from hazard h "
        "where h.hazard = s.hazard and h.hazard_group <> s.hazard_group)"
    ),
    "event_admin1_known": (
        "s.admin1_code is not null and not exists (select 1 from admin1 a "
        "where a.country_code = s.country and a.admin1_code = s.admin1_code)"
    ),
    "event_admin2_known": (
        "s.admin2_code is not null and s.admin1_code is not null and not exists ("
        "select 1 from admin2 m where m.country_code = s.country "
        "and m.admin1_code = s.admin1_code and m.admin2_code = s.admin2_code)"
    ),
    "event_dates_ordered": "s.end_date < s.start_date",
    "event_counts_not_negative": (
        "least(s.deaths, s.injured, s.missing, s.people_affected, s.families_affected, "
        "s.evacuated, s.homes_destroyed, s.homes_damaged, s.total_cost) < 0"
    ),
    "event_cost_has_currency": "(s.total_cost is null) <> (s.cost_currency is null)",
    "event_location_method_known": (
        "s.location_method not in "
        "('code', 'name', 'department', 'point', 'polygon_mean', 'outside_canada', 'none')"
    ),
    "event_geom_matches_method": (
        f"(s.latitude is not null and s.longitude is not null) <> (s.location_method in {_MAPPED})"
    ),
    # Loader only: the geography type itself rejects out-of-range coordinates.
    "event_coordinates_valid": (
        "s.latitude not between -90 and 90 or s.longitude not between -180 and 180"
    ),
    "event_municipality_needs_department": "s.admin2_code is not null and s.admin1_code is null",
}
LOADER_ONLY_RULES = {
    "event_required_columns",
    "event_hazard_group_matches",
    "event_coordinates_valid",
}

_EVENT_COLUMNS = (
    "event_id, dataset_id, country_code, start_date, end_date, raw_type, hazard, admin1_code, "
    "admin2_code, place, location_method, geom, deaths, injured, missing, people_affected, "
    "families_affected, evacuated, homes_destroyed, homes_damaged, total_cost, cost_currency, "
    "description"
)
_STAGED_VALUES = (
    "s.event_id, s.dataset, s.country, s.start_date, s.end_date, s.raw_type, s.hazard, "
    "s.admin1_code, s.admin2_code, s.place, s.location_method, "
    "case when s.latitude is null then null "
    "else st_setsrid(st_makepoint(s.longitude, s.latitude), 4326)::geography end, "
    "s.deaths, s.injured, s.missing, s.people_affected, s.families_affected, s.evacuated, "
    "s.homes_destroyed, s.homes_damaged, s.total_cost, s.cost_currency, s.description"
)
_UPDATABLE = [c.strip() for c in _EVENT_COLUMNS.split(",")][1:]
UPSERT = f"""
insert into event as e ({_EVENT_COLUMNS})
select {_STAGED_VALUES} from event_staging s
on conflict (event_id) do update set
    ({", ".join(_UPDATABLE)}) = ({", ".join("excluded." + c for c in _UPDATABLE)})
where ({", ".join("e." + c for c in _UPDATABLE)})
    is distinct from ({", ".join("excluded." + c for c in _UPDATABLE)})
returning (xmax = 0) as inserted
"""
# xmax is 0 for a freshly inserted row version and set for one written by the update branch.

DELETE_MISSING = """
delete from event e
where e.dataset_id in (select distinct dataset from event_staging)
  and not exists (select 1 from event_staging s where s.event_id = e.event_id)
"""


@dataclass
class Violation:
    rule: str
    rows: int
    examples: list[str]


class LoadError(Exception):
    """The staged events break at least one rule; nothing was written."""

    def __init__(self, violations: list[Violation]):
        self.violations = violations
        lines = [f"{v.rule}: {v.rows} rows, e.g. {', '.join(v.examples)}" for v in violations]
        super().__init__("events break the schema rules:\n  " + "\n  ".join(lines))


@dataclass
class LoadReport:
    staged: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    reference: dict[str, int] = field(default_factory=dict)


def dataset_rows() -> list[tuple[str, str, str, str, str]]:
    """``(dataset_id, country_code, source, licence, url)`` for every events source."""
    rows = [
        (d.id, "CO", "ungrd", d.licence, f"https://www.datos.gov.co/d/{d.id}")
        for d in colombia.UNGRD_DATASETS
    ]
    rows.append(
        (
            canada.CDD_DATASET,
            "CA",
            "cdd",
            "Open Government Licence - Canada",
            f"https://open.canada.ca/data/en/dataset/{canada.CDD_DATASET}",
        )
    )
    return rows


def _upsert(conn: psycopg.Connection, sql: str, rows: list[tuple]) -> int:
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    return len(rows)


def hazard_rows() -> list[tuple[str, str]]:
    """``(hazard, group)`` for every hazard of the taxonomy."""
    table = HazardTable.load()
    rows = {
        (h.hazard, h.group) for source in ("ungrd", "cdd") for h in table.labels(source).values()
    }
    rows.add(("other", "other"))  # what an unknown label becomes
    return sorted(rows)


def upsert_hazards(conn: psycopg.Connection) -> int:
    return _upsert(
        conn,
        "insert into hazard values (%s, %s) "
        "on conflict (hazard) do update set hazard_group = excluded.hazard_group",
        hazard_rows(),
    )


def load_reference(conn: psycopg.Connection, divipola: Path) -> dict[str, int]:
    """Upsert countries, datasets, hazards, departments/provinces and municipalities."""
    admin1 = [("CO", code, name) for code, name in colombia.DEPARTMENTS.items()]
    admin1 += [("CA", code, name) for code, name in canada.PROVINCES.items()]
    admin2 = [
        (
            "CO",
            m.code,
            m.department_code,
            m.name,
            m.longitude,
            m.latitude,
        )
        for m in colombia.read_divipola(divipola).values()
    ]
    return {
        "country": _upsert(
            conn,
            "insert into country values (%s, %s) "
            "on conflict (country_code) do update set name = excluded.name",
            sorted(COUNTRIES.items()),
        ),
        "dataset": _upsert(
            conn,
            "insert into dataset values (%s, %s, %s, %s, %s) on conflict (dataset_id) do update "
            "set (country_code, source, licence, url) = "
            "(excluded.country_code, excluded.source, excluded.licence, excluded.url)",
            dataset_rows(),
        ),
        "hazard": upsert_hazards(conn),
        "admin1": _upsert(
            conn,
            "insert into admin1 values (%s, %s, %s) "
            "on conflict (country_code, admin1_code) do update set name = excluded.name",
            admin1,
        ),
        "admin2": _upsert(
            conn,
            "insert into admin2 values (%s, %s, %s, %s, case when %s::float8 is null "
            "or %s::float8 is null then null else "
            "st_setsrid(st_makepoint(%s, %s), 4326)::geography end) "
            "on conflict (country_code, admin2_code) do update set "
            "(admin1_code, name, centre) = (excluded.admin1_code, excluded.name, excluded.centre)",
            [(c, code, dept, name, lon, lat, lon, lat) for c, code, dept, name, lon, lat in admin2],
        ),
    }


def stage(conn: psycopg.Connection, events: Iterable[Event]) -> int:
    conn.execute(STAGING)
    count = 0
    with (
        conn.cursor() as cur,
        cur.copy(f"copy event_staging ({', '.join(FIELDS)}) from stdin") as copy,
    ):
        for event in events:
            copy.write_row(astuple(event))
            count += 1
    return count


def check(conn: psycopg.Connection, examples: int = 3) -> list[Violation]:
    """Every rule broken by the staged rows, with up to ``examples`` event ids each."""
    violations = []
    for rule, condition in RULES.items():
        rows, ids = conn.execute(
            f"select count(*), (array_agg(event_id order by event_id))[1:%s] "
            f"from event_staging s where {condition}",
            (examples,),
        ).fetchone()
        if rows:
            violations.append(Violation(rule, rows, list(ids)))
    return violations


def load_events(conn: psycopg.Connection, events: Iterable[Event], divipola: Path) -> LoadReport:
    """Load everything in one transaction; on any rule violation nothing is written."""
    report = LoadReport()
    with conn.transaction():
        report.reference = load_reference(conn, divipola)
        report.staged = stage(conn, events)
        violations = check(conn)
        if violations:
            raise LoadError(violations)
        flags = [row[0] for row in conn.execute(UPSERT).fetchall()]
        report.inserted = sum(flags)
        report.updated = len(flags) - report.inserted
        report.unchanged = report.staged - len(flags)
        report.deleted = conn.execute(DELETE_MISSING).rowcount
    return report
