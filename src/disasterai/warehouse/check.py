"""Reconciliation: the warehouse must tell the same story as the normalized store.

Each check runs one query on the source tables and one on the star schema and compares the
results: totals, recorded (non-null) counts, and breakdowns by hazard, place and year. A
breakdown passes only if every group matches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from disasterai.warehouse.build import SEVERE_PEOPLE

if TYPE_CHECKING:
    import psycopg


@dataclass(frozen=True)
class Check:
    name: str
    source: str
    warehouse: str


def _total(column: str) -> Check:
    return Check(
        f"total {column.replace('_', ' ')}",
        f"select coalesce(sum({column}), 0) from event",
        f"select coalesce(sum({column}), 0) from fact_event",
    )


def _recorded(column: str) -> Check:
    return Check(
        f"recorded {column.replace('_', ' ')} counts",
        f"select count({column}) from event",
        f"select count({column}) from fact_event",
    )


_STAR = """
from fact_event f
join dim_date d on d.date_key = f.start_date_key
join dim_hazard h using (hazard_key)
join dim_place p using (place_key)
join dim_source s using (source_key)
"""

CHECKS = (
    Check("events", "select count(*) from event", "select sum(event_count) from fact_event"),
    _total("people_affected"),
    _total("deaths"),
    _total("homes_destroyed"),
    _total("homes_damaged"),
    _recorded("people_affected"),
    _recorded("deaths"),
    Check(
        "cost by currency",
        "select cost_currency, sum(total_cost) from event where total_cost is not null "
        "group by 1 order by 1",
        "select cost_currency, sum(total_cost) from fact_event where total_cost is not null "
        "group by 1 order by 1",
    ),
    Check(
        f"severe events ({SEVERE_PEOPLE}+ people affected)",
        f"select count(*) from event where people_affected >= {SEVERE_PEOPLE}",
        "select count(*) from fact_event where is_severe",
    ),
    Check(
        "events without an end date",
        "select count(*) from event where end_date is null",
        "select count(*) from fact_event where end_date_key = -1",
    ),
    Check(
        "events without a department or province",
        "select count(*) from event where admin1_code is null",
        f"select count(*) {_STAR} where p.level = 'country'",
    ),
    Check(
        "events by hazard",
        "select hazard, count(*) from event group by 1 order by 1",
        f"select h.hazard, sum(f.event_count) {_STAR} group by 1 order by 1",
    ),
    Check(
        "events by dataset",
        "select dataset_id, count(*) from event group by 1 order by 1",
        f"select s.dataset_id, sum(f.event_count) {_STAR} group by 1 order by 1",
    ),
    Check(
        "events by country and year",
        "select country_code, extract(year from start_date)::int, count(*) from event "
        "group by 1, 2 order by 1, 2",
        f"select p.country_code, d.year::int, sum(f.event_count) {_STAR} "
        "group by 1, 2 order by 1, 2",
    ),
    Check(
        "people affected by department or province",
        "select country_code, admin1_code, sum(people_affected) from event "
        "where admin1_code is not null group by 1, 2 order by 1, 2",
        f"select p.country_code, p.admin1_code, sum(f.people_affected) {_STAR} "
        "where p.admin1_code is not null group by 1, 2 order by 1, 2",
    ),
    Check(
        "events by municipality",
        "select admin2_code, count(*) from event where admin2_code is not null "
        "group by 1 order by 1",
        f"select p.admin2_code, sum(f.event_count) {_STAR} where p.admin2_code is not null "
        "group by 1 order by 1",
    ),
)


@dataclass
class Result:
    name: str
    passed: bool
    summary: str  # the value, or the number of groups, or the first difference


def _summary(rows: list[tuple]) -> str:
    if len(rows) == 1 and len(rows[0]) == 1:
        value = rows[0][0]
        return f"{value:,}" if isinstance(value, int) else str(value)
    return f"{len(rows):,} group" + ("" if len(rows) == 1 else "s")


def run_check(conn: psycopg.Connection, check: Check) -> Result:
    source = [tuple(r) for r in conn.execute(check.source).fetchall()]
    warehouse = [tuple(r) for r in conn.execute(check.warehouse).fetchall()]
    if source == warehouse:
        return Result(check.name, True, _summary(source))
    for a, b in zip(source, warehouse, strict=False):
        if a != b:
            return Result(check.name, False, f"source {a} but warehouse {b}")
    return Result(check.name, False, f"{len(source)} source groups, {len(warehouse)} in warehouse")


def reconcile(conn: psycopg.Connection, checks: tuple[Check, ...] = CHECKS) -> list[Result]:
    return [run_check(conn, check) for check in checks]
