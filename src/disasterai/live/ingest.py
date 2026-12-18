"""Store a batch of live alerts: newest version wins, safe to run in parallel.

One batch is one transaction:

1. The batch goes into a temporary staging table; if it holds the same alert twice, only
   its newest version is kept.
2. ``INSERT ... ON CONFLICT DO UPDATE ... WHERE excluded.modified > live_alert.modified``
   inserts new alerts and replaces an alert only with a strictly newer version, so a feed
   that re-sends old data, or two pollers racing each other, can never move an alert back
   in time. The trigger of ``live.sql`` keeps every replaced version.
3. Rows are written in key order. Two batches that share alerts then take their row locks
   in the same order, so one waits for the other instead of deadlocking.
4. USGS events merged under a new preferred id: the rows stored under the old ids (listed
   in the new alert's ``aliases``) are deleted.
5. The run is logged in ``ingest_run``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from disasterai.db import sql_file
from disasterai.db.load import upsert_hazards
from disasterai.live import Alert

if TYPE_CHECKING:
    import psycopg

_COLUMNS = (
    "source, source_id, hazard, title, event_time, end_time, modified, severity, "
    "severity_unit, alert_level, country, latitude, longitude, url, aliases"
)
STAGING = """
create temp table alert_staging (
    source text, source_id text, hazard text, title text, event_time timestamptz,
    end_time timestamptz, modified timestamptz, severity numeric, severity_unit text,
    alert_level text, country text, latitude double precision, longitude double precision,
    url text, aliases text[]
) on commit drop
"""
_WRITTEN = (
    "hazard, title, event_time, end_time, modified, severity, severity_unit, alert_level, "
    "country, geom, url, aliases"
)
UPSERT = f"""
insert into live_alert as a (source, source_id, {_WRITTEN})
select source, source_id, hazard, title, event_time, end_time, modified, severity,
       severity_unit, alert_level, country,
       st_setsrid(st_makepoint(longitude, latitude), 4326)::geography, url, aliases
from (
    select distinct on (source, source_id) *
    from alert_staging
    order by source, source_id, modified desc
) newest
order by source, source_id
on conflict (source, source_id) do update set
    ({_WRITTEN}) = ({", ".join("excluded." + c.strip() for c in _WRITTEN.split(","))}),
    revisions = a.revisions + 1
where excluded.modified > a.modified
returning (xmax = 0) as inserted
"""
# Staged alerts that lost to a newer stored version (counted after the upsert, so versions
# committed meanwhile by a parallel run are seen too).
STALE = """
select count(distinct (s.source, s.source_id)) from alert_staging s
join live_alert a using (source, source_id)
where a.modified > (select max(t.modified) from alert_staging t
                    where t.source = s.source and t.source_id = s.source_id)
"""
MERGED = """
delete from live_alert a
using alert_staging s
where a.source = s.source and a.source_id = any(s.aliases) and a.source_id <> s.source_id
"""


@dataclass
class IngestReport:
    source: str
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    stale: int = 0
    merged: int = 0
    run_id: int | None = None


def create_live_schema(conn: psycopg.Connection) -> None:
    """Tables, trigger and indexes of ``live.sql``; needs ``schema.sql`` first."""
    with conn.transaction():
        upsert_hazards(conn)
        conn.execute(sql_file("live.sql"))


def _row(alert: Alert) -> tuple:
    return (
        alert.source,
        alert.source_id,
        alert.hazard,
        alert.title,
        alert.event_time,
        alert.end_time,
        alert.modified,
        alert.severity,
        alert.severity_unit,
        alert.alert_level,
        alert.country,
        alert.latitude,
        alert.longitude,
        alert.url,
        list(alert.aliases),
    )


def ingest(conn: psycopg.Connection, source: str, alerts: Iterable[Alert]) -> IngestReport:
    """Store one batch of alerts from ``source`` in one transaction."""
    alerts = list(alerts)
    wrong = {a.source for a in alerts} - {source}
    if wrong:
        raise ValueError(f"batch for {source!r} holds alerts from {sorted(wrong)}")
    started = datetime.now(timezone.utc)
    report = IngestReport(source, fetched=len({a.key for a in alerts}))
    with conn.transaction():
        conn.execute(STAGING)
        with conn.cursor() as cur:
            placeholders = ", ".join(["%s"] * len(_COLUMNS.split(",")))
            cur.executemany(
                f"insert into alert_staging ({_COLUMNS}) values ({placeholders})",
                [_row(a) for a in alerts],
            )
        flags = [row[0] for row in conn.execute(UPSERT).fetchall()]
        report.inserted = sum(flags)
        report.updated = len(flags) - report.inserted
        report.stale = conn.execute(STALE).fetchone()[0]
        report.unchanged = report.fetched - report.inserted - report.updated - report.stale
        report.merged = conn.execute(MERGED).rowcount
        report.run_id = conn.execute(
            "insert into ingest_run (source, started_at, fetched, inserted, updated, "
            "unchanged, stale, merged) values (%s, %s, %s, %s, %s, %s, %s, %s) "
            "returning run_id",
            (
                source,
                started,
                report.fetched,
                report.inserted,
                report.updated,
                report.unchanged,
                report.stale,
                report.merged,
            ),
        ).fetchone()[0]
    return report
