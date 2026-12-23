"""Load the star schema from the normalized tables, in one transaction.

Every step is an upsert on the natural key, so running the load again changes nothing,
surrogate keys stay the same, and only changed facts are rewritten. Facts whose event is gone
from the source are deleted. Dimension attributes are overwritten when the source changes
(slowly changing dimension, type 1): the source keeps no history of names to preserve.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from disasterai.colombia import NATURAL_REGIONS, RAINY_MONTHS
from disasterai.enso import Month, phases
from disasterai.warehouse import WAREHOUSE_SCHEMA, sql_file

if TYPE_CHECKING:
    import psycopg

UNKNOWN_DATE = -1
SEVERE_PEOPLE = 100  # as in the triage model (kept here: the warehouse needs no numpy)

DATE_RANGE = """
select make_date(extract(year from min(start_date))::int, 1, 1),
       make_date(extract(year from max(coalesce(end_date, start_date)))::int, 12, 31)
from event
"""

DIM_DATE = """
insert into dim_date (date_key, full_date, year, quarter, month, month_name, day, iso_week,
                      day_of_week, day_name, is_weekend, colombia_season)
select to_char(d, 'YYYYMMDD')::int, d::date, extract(year from d), extract(quarter from d),
       extract(month from d), to_char(d, 'FMMonth'), extract(day from d), extract(week from d),
       extract(isodow from d), to_char(d, 'FMDay'), extract(isodow from d) >= 6,
       case when extract(month from d)::int = any(%(rainy)s) then 'rainy' else 'dry' end
from generate_series(%(first)s::date, %(last)s::date, interval '1 day') as g(d)
on conflict (date_key) do nothing
"""

UNKNOWN_DATE_ROW = """
insert into dim_date (date_key, full_date) values (-1, null) on conflict (date_key) do nothing
"""

ENSO_UPSERT = """
insert into enso_month (year, month, oni, phase) values (%s, %s, %s, %s)
on conflict (year, month) do update set oni = excluded.oni, phase = excluded.phase
where (enso_month.oni, enso_month.phase) is distinct from (excluded.oni, excluded.phase)
"""

ENSO_TO_DATES = """
update dim_date d set oni = e.oni, enso_phase = e.phase
from enso_month e
where d.year = e.year and d.month = e.month
  and (d.oni, d.enso_phase) is distinct from (e.oni, e.phase)
"""

DIM_HAZARD = """
insert into dim_hazard (hazard, hazard_group)
select hazard, hazard_group from hazard
on conflict (hazard) do update set hazard_group = excluded.hazard_group
where dim_hazard.hazard_group is distinct from excluded.hazard_group
"""

DIM_SOURCE = """
insert into dim_source (dataset_id, country_code, source, licence, url)
select dataset_id, country_code, source, licence, url from dataset
on conflict (dataset_id) do update
set country_code = excluded.country_code, source = excluded.source,
    licence = excluded.licence, url = excluded.url
where (dim_source.country_code, dim_source.source, dim_source.licence, dim_source.url)
      is distinct from (excluded.country_code, excluded.source, excluded.licence, excluded.url)
"""

_PLACE_COLUMNS = (
    "level, country_code, country_name, admin1_code, admin1_name, admin2_code, admin2_name, "
    "natural_region, latitude, longitude"
)
_PLACE_UPDATE = [c.strip() for c in _PLACE_COLUMNS.split(",") if c.strip() != "country_code"]

DIM_PLACE = f"""
insert into dim_place ({_PLACE_COLUMNS})
select 'country', c.country_code, c.name, null, null, null, null, null,
       null::double precision, null::double precision
from country c
union all
select 'admin1', a.country_code, c.name, a.admin1_code, a.name, null, null,
       case when a.country_code = 'CO' then %(regions)s::jsonb ->> a.admin1_code end,
       null::double precision, null::double precision
from admin1 a join country c using (country_code)
union all
select 'admin2', m.country_code, c.name, m.admin1_code, a.name, m.admin2_code, m.name,
       case when m.country_code = 'CO' then %(regions)s::jsonb ->> m.admin1_code end,
       st_y(m.centre::geometry), st_x(m.centre::geometry)
from admin2 m join admin1 a using (country_code, admin1_code) join country c using (country_code)
on conflict on constraint dim_place_natural_key do update
set {", ".join(f"{c} = excluded.{c}" for c in _PLACE_UPDATE)}
where ({", ".join(f"dim_place.{c}" for c in _PLACE_UPDATE)})
      is distinct from ({", ".join(f"excluded.{c}" for c in _PLACE_UPDATE)})
"""

_FACT_COLUMNS = [
    "start_date_key",
    "end_date_key",
    "hazard_key",
    "place_key",
    "source_key",
    "location_method",
    "duration_days",
    "deaths",
    "injured",
    "missing",
    "people_affected",
    "families_affected",
    "evacuated",
    "homes_destroyed",
    "homes_damaged",
    "total_cost",
    "cost_currency",
    "is_severe",
]

# The place join compares codes through coalesce so that PostgreSQL can hash it; "is not
# distinct from" would force a nested loop over every place for every event.
FACT_EVENT = f"""
insert into fact_event (event_id, {", ".join(_FACT_COLUMNS)})
select e.event_id,
       to_char(e.start_date, 'YYYYMMDD')::int,
       coalesce(to_char(e.end_date, 'YYYYMMDD')::int, {UNKNOWN_DATE}),
       h.hazard_key, p.place_key, s.source_key, e.location_method,
       e.end_date - e.start_date + 1,
       e.deaths, e.injured, e.missing, e.people_affected, e.families_affected, e.evacuated,
       e.homes_destroyed, e.homes_damaged, e.total_cost, e.cost_currency,
       e.people_affected >= %(severe)s
from event e
join dim_hazard h on h.hazard = e.hazard
join dim_source s on s.dataset_id = e.dataset_id
join dim_place p on p.country_code = e.country_code
    and coalesce(p.admin1_code, '') = coalesce(e.admin1_code, '')
    and coalesce(p.admin2_code, '') = coalesce(e.admin2_code, '')
on conflict (event_id) do update
set {", ".join(f"{c} = excluded.{c}" for c in _FACT_COLUMNS)}
where ({", ".join(f"fact_event.{c}" for c in _FACT_COLUMNS)})
      is distinct from ({", ".join(f"excluded.{c}" for c in _FACT_COLUMNS)})
returning (xmax = 0) as inserted
"""

DELETE_GONE = """
delete from fact_event f where not exists (select 1 from event e where e.event_id = f.event_id)
"""


@dataclass
class BuildReport:
    dimensions: dict[str, int] = field(default_factory=dict)  # rows after the load
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0

    @property
    def facts(self) -> int:
        return self.inserted + self.updated + self.unchanged


def use_warehouse_schema(conn: psycopg.Connection, schema: str = WAREHOUSE_SCHEMA) -> None:
    """Put the warehouse in its own schema, with the normalized tables still visible."""
    from psycopg import sql

    conn.execute(sql.SQL("create schema if not exists {}").format(sql.Identifier(schema)))
    conn.execute(sql.SQL("set search_path to {}, public").format(sql.Identifier(schema)))


def create_warehouse(conn: psycopg.Connection) -> None:
    with conn.transaction():
        conn.execute(sql_file("warehouse.sql"))


def _count(conn: psycopg.Connection, table: str) -> int:
    return conn.execute(f"select count(*) from {table}").fetchone()[0]


def build(conn: psycopg.Connection, oni: dict[Month, float] | None = None) -> BuildReport:
    """Create the tables if needed and load every dimension and the facts."""
    create_warehouse(conn)
    report = BuildReport()
    with conn.transaction():
        first, last = conn.execute(DATE_RANGE).fetchone()
        if first is None:
            raise ValueError("the event table is empty: run disasterai db load first")
        conn.execute(DIM_DATE, {"first": first, "last": last, "rainy": sorted(RAINY_MONTHS)})
        conn.execute(UNKNOWN_DATE_ROW)
        if oni:
            phase = phases(oni)
            with conn.cursor() as cursor:
                cursor.executemany(
                    ENSO_UPSERT,
                    [(y, m, round(v, 2), phase[(y, m)]) for (y, m), v in sorted(oni.items())],
                )
            conn.execute(ENSO_TO_DATES)
        conn.execute(DIM_HAZARD)
        conn.execute(DIM_SOURCE)
        conn.execute(DIM_PLACE, {"regions": json.dumps(NATURAL_REGIONS)})
        flags = [row[0] for row in conn.execute(FACT_EVENT, {"severe": SEVERE_PEOPLE})]
        report.inserted = sum(flags)
        report.updated = len(flags) - report.inserted
        report.deleted = conn.execute(DELETE_GONE).rowcount
        total = _count(conn, "fact_event")
        report.unchanged = total - report.inserted - report.updated
        for table in ("dim_date", "dim_hazard", "dim_place", "dim_source", "enso_month"):
            report.dimensions[table] = _count(conn, table)
        events = _count(conn, "event")
        if report.facts != events:  # an event matched no dimension row: a bug, not bad data
            raise RuntimeError(f"{report.facts} facts for {events} events; nothing written")
    return report
