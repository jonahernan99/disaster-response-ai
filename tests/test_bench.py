"""Index benchmark and its report. Tests marked with ``pg`` need DISASTERAI_TEST_DSN."""

import json

import pytest

from disasterai.db import bench
from disasterai.db.load import load_events
from disasterai.db.report import markdown, write_report


def test_index_statements_are_read_from_the_sql_file():
    statements = bench.index_statements()
    assert list(statements) == [
        "event_hazard_start_idx",
        "event_geom_idx",
        "event_admin2_start_idx",
        "event_description_es_idx",
    ]
    assert all(s.startswith("create index if not exists") for s in statements.values())
    assert {q.index for q in bench.QUERIES} - {None} == set(statements)


def test_plan_summary_walks_nested_nodes():
    plan = {
        "Plan": {
            "Node Type": "Aggregate",
            "Shared Hit Blocks": 83,
            "Actual Rows": 1,
            "Plans": [
                {
                    "Node Type": "Bitmap Heap Scan",
                    "Plans": [{"Node Type": "Bitmap Index Scan", "Index Name": "event_x_idx"}],
                }
            ],
        }
    }
    assert bench.plan_summary(plan) == {
        "scans": ["Bitmap Heap Scan", "Bitmap Index Scan (event_x_idx)"],
        "shared_hit": 83,
        "shared_read": 0,
        "rows": 1,
    }


@pytest.mark.parametrize("query", [q for q in bench.QUERIES if q.index], ids=lambda q: q.name)
def test_each_query_can_use_its_index(pg, db_events, divipola_path, query):
    # Only this query's index exists, and a tiny table is always read sequentially, so
    # sequential scans are forbidden: the plan then shows whether the index *can* serve the
    # query (an expression or condition that differs from the index's could not).
    load_events(pg, db_events, divipola_path)
    with pg.transaction():
        pg.execute(bench.index_statements()[query.index])
    with pg.transaction(force_rollback=True):
        pg.execute("set local enable_seqscan = off")
        (document,) = pg.execute(f"explain (format json) {query.sql}").fetchone()
    scans = bench.plan_summary(document[0])["scans"]
    assert any(query.index in scan for scan in scans), scans


def test_run_measures_both_states_and_leaves_the_indexes(pg, db_events, divipola_path):
    load_events(pg, db_events, divipola_path)
    results = bench.run(pg, repeat=2)

    assert results["events"] == 3
    assert [q["name"] for q in results["queries"]] == [q.name for q in bench.QUERIES]
    for query in results["queries"]:
        assert query["without"]["median_ms"] > 0 and query["with"]["median_ms"] > 0
        assert all("idx" not in scan for scan in query["without"]["scans"])
    assert set(results["indexes"]) == set(bench.index_statements())
    assert set(results["write_ms"]) == {"without", "with"}
    present = {
        name
        for (name,) in pg.execute(
            "select indexname from pg_indexes where tablename = 'event' "
            "and schemaname = current_schema()"
        )
    }
    assert set(bench.index_statements()) <= present


def fake_results():
    def state(ms, scans):
        return {
            "median_ms": ms,
            "q1_ms": ms,
            "q3_ms": ms,
            "scans": scans,
            "shared_hit": 10,
            "shared_read": 0,
            "rows": 1,
        }

    return {
        "write_ms": {"without": 150.0, "with": 3000.0},
        "server_version": "18.7",
        "events": 49888,
        "table_bytes": 20 * 1024 * 1024,
        "repeat": 15,
        "indexes": {
            name: {"build_ms": 100.0, "bytes": 1024 * 1024} for name in bench.index_statements()
        },
        "queries": [
            {
                "name": q.name,
                "question": q.question,
                "sql": q.sql,
                "without": state(100.0, ["Seq Scan"]),
                "with": state(1.0, [f"Index Scan ({q.index})"] if q.index else ["Seq Scan"]),
                "speedup": 100.0,
            }
            for q in bench.QUERIES
        ],
    }


def test_markdown_reports_every_query_and_index():
    text = markdown(fake_results())
    assert "PostgreSQL 18.7 with PostGIS, 49,888 events" in text
    for query in bench.QUERIES:
        assert query.question in text
    assert "| `event_geom_idx` | GiST (PostGIS) | 100 | 1.0 MB |" in text
    assert "takes 150 ms with only the primary key and 3,000 ms with the 4 indexes" in text
    assert "| Seq Scan | 100 | Index Scan (event_geom_idx) | 1.00 | ×100 |" in text


@pytest.mark.parametrize(("value", "text"), [(227.8, "×228"), (14.6, "×15"), (1.06, "×1.1")])
def test_ratio(value, text):
    from disasterai.db.report import ratio

    assert ratio(value) == text


def test_write_report(tmp_path):
    path = write_report(fake_results(), tmp_path)
    assert path.read_text(encoding="utf-8").startswith("# Module 2")
    assert (tmp_path / "figures" / "indexes.png").stat().st_size > 10_000
    assert json.loads((tmp_path / "results.json").read_text())["events"] == 49888
