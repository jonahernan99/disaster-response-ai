"""What do the secondary indexes buy? ``EXPLAIN (ANALYZE, BUFFERS)`` with and without them.

Five questions an analyst or a response team would ask are each run ``repeat`` times without
the secondary indexes of ``indexes.sql`` and again with them, after ``ANALYZE`` and two
warm-up runs (so the table is in memory both times: this measures the work the plan does,
not the disk). Reported per query: median and quartiles of PostgreSQL's own execution time,
the scan types of the plan, and the buffers it touched. Index build time and size are
reported too, because every index slows down writes and takes space.
"""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from disasterai.db import sql_file

if TYPE_CHECKING:
    import psycopg

SCAN_NODES = {
    "Seq Scan",
    "Index Scan",
    "Index Only Scan",
    "Bitmap Index Scan",
    "Bitmap Heap Scan",
}


_ON_EVENT = re.compile(r"\bon event\b")


@dataclass(frozen=True)
class Query:
    name: str
    question: str
    sql: str
    index: str | None  # the index meant to serve it (None: no index can help)


QUERIES = [
    Query(
        "hazard_period",
        "Floods in Colombia in April-June 2022 (La Niña peak): events and people affected",
        "select count(*), sum(people_affected) from event "
        "where hazard = 'flood' and start_date between '2022-04-01' and '2022-06-30'",
        "event_hazard_start_idx",
    ),
    Query(
        "near_town",
        "Events within 30 km of Mocoa, Putumayo, by hazard",
        "select hazard, count(*) from event "
        "where st_dwithin(geom, st_setsrid(st_makepoint(-76.654238, 1.151172), 4326)::geography, "
        "30000) group by hazard",
        "event_geom_idx",
    ),
    Query(
        "municipality_history",
        "The 20 most recent events in Medellín",
        "select event_id, start_date, hazard from event "
        "where country_code = 'CO' and admin2_code = '05001' "
        "order by start_date desc limit 20",
        "event_admin2_start_idx",
    ),
    Query(
        "text_search",
        "Spanish situation notes that mention an 'avenida torrencial' (debris flow)",
        "select event_id, start_date from event where country_code = 'CO' "
        "and to_tsvector('spanish', coalesce(description, '')) "
        "@@ phraseto_tsquery('spanish', 'avenida torrencial')",
        "event_description_es_idx",
    ),
    Query(
        "monthly_counts",
        "Events per month and hazard, whole table (control: must read every row)",
        "select date_trunc('month', start_date) as month, hazard, count(*) from event "
        "group by 1, 2",
        None,
    ),
]


def index_statements() -> dict[str, str]:
    """Index name -> its ``create index`` statement, in file order."""
    found = re.findall(r"(create index if not exists (\w+).*?;)", sql_file("indexes.sql"), re.S)
    return {name: statement for statement, name in found}


def create_indexes(conn: psycopg.Connection) -> None:
    with conn.transaction():
        conn.execute(sql_file("indexes.sql"))
        conn.execute("analyze event")


def drop_indexes(conn: psycopg.Connection) -> None:
    with conn.transaction():
        for name in index_statements():
            conn.execute(f"drop index if exists {name}")
        conn.execute("analyze event")


def build_indexes(conn: psycopg.Connection) -> dict[str, dict[str, float]]:
    """Create each index on its own and return its build time and size."""
    built = {}
    for name, statement in index_statements().items():
        with conn.transaction():
            started = time.perf_counter()
            conn.execute(statement)
            seconds = time.perf_counter() - started
        size = conn.execute("select pg_relation_size(%s::regclass)", (name,)).fetchone()[0]
        built[name] = {"build_ms": round(seconds * 1000, 1), "bytes": size}
    with conn.transaction():
        conn.execute("analyze event")
    return built


def plan_summary(plan: dict) -> dict:
    """Scan nodes (with their index) and buffer counts of one EXPLAIN JSON plan."""
    scans: list[str] = []

    def walk(node: dict) -> None:
        if node["Node Type"] in SCAN_NODES:
            index = node.get("Index Name")
            scans.append(f"{node['Node Type']} ({index})" if index else node["Node Type"])
        for child in node.get("Plans", []):
            walk(child)

    root = plan["Plan"]
    walk(root)
    return {
        "scans": scans,
        "shared_hit": root.get("Shared Hit Blocks", 0),
        "shared_read": root.get("Shared Read Blocks", 0),
        "rows": root.get("Actual Rows"),
    }


def explain(conn: psycopg.Connection, sql: str) -> tuple[float, dict]:
    (document,) = conn.execute(f"explain (analyze, buffers, format json) {sql}").fetchone()
    plan = document[0]
    return plan["Execution Time"], plan_summary(plan)


def measure(conn: psycopg.Connection, query: Query, repeat: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        explain(conn, query.sql)
    times = []
    summary: dict = {}
    for _ in range(repeat):
        ms, summary = explain(conn, query.sql)
        times.append(ms)
    q1, median, q3 = statistics.quantiles(times, n=4) if len(times) > 1 else (times * 3)
    return {
        "median_ms": round(statistics.median(times), 3),
        "q1_ms": round(q1, 3),
        "q3_ms": round(q3, 3),
        **summary,
    }


def write_cost(conn: psycopg.Connection, repeat: int = 3) -> dict[str, float]:
    """Median time to insert every event into an empty copy of the table, without and with
    the secondary indexes. Both copies keep the primary key and the CHECK constraints (not the
    foreign keys, which ``LIKE`` does not copy). Rolled back each time."""
    timings: dict[str, list[float]] = {"without": [], "with": []}
    for _ in range(repeat):
        for label, values in timings.items():
            with conn.transaction(force_rollback=True):
                conn.execute(
                    "create temp table event_copy (like event including defaults "
                    "including constraints); alter table event_copy add primary key (event_id)"
                )
                if label == "with":
                    for statement in index_statements().values():
                        conn.execute(_ON_EVENT.sub("on event_copy", statement))
                started = time.perf_counter()
                conn.execute("insert into event_copy select * from event")
                values.append((time.perf_counter() - started) * 1000)
    return {label: round(statistics.median(values), 1) for label, values in timings.items()}


def run(conn: psycopg.Connection, repeat: int = 15) -> dict:
    """Measure every query without, then with, the secondary indexes (left in place)."""
    version = conn.execute("show server_version").fetchone()[0]
    rows = conn.execute("select count(*) from event").fetchone()[0]
    table_bytes = conn.execute("select pg_table_size('event')").fetchone()[0]
    results = {name: {} for name in (q.name for q in QUERIES)}

    drop_indexes(conn)
    for query in QUERIES:
        results[query.name]["without"] = measure(conn, query, repeat)
    indexes = build_indexes(conn)
    for query in QUERIES:
        results[query.name]["with"] = measure(conn, query, repeat)

    queries = []
    for query in QUERIES:
        without, with_ = results[query.name]["without"], results[query.name]["with"]
        queries.append(
            {
                "name": query.name,
                "question": query.question,
                "sql": query.sql,
                "without": without,
                "with": with_,
                "speedup": round(without["median_ms"] / with_["median_ms"], 1),
            }
        )
    return {
        "write_ms": write_cost(conn),
        "server_version": version,
        "events": rows,
        "table_bytes": table_bytes,
        "repeat": repeat,
        "indexes": indexes,
        "queries": queries,
    }
