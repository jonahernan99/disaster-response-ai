"""``disasterai db ...`` commands. The load test needs DISASTERAI_TEST_DSN."""

import pytest

from disasterai.cli import main


def test_cli_builds_then_loads_the_raw_fixtures(pg, raw_dir, tmp_path, capsys, monkeypatch):
    import os

    from conftest import TEST_DSN_ENVIRONMENT

    schema = pg.execute("select current_schema()").fetchone()[0]
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema},public")  # read by libpq
    processed = tmp_path / "processed"
    assert main(["build", "--raw", str(raw_dir), "--out", str(processed)]) == 0

    monkeypatch.setenv("DISASTERAI_DSN", os.environ[TEST_DSN_ENVIRONMENT])
    assert (
        main(["db", "load", "--events", str(processed / "events.csv"), "--raw", str(raw_dir)]) == 0
    )
    first = capsys.readouterr().out
    assert (
        main(["db", "load", "--events", str(processed / "events.csv"), "--raw", str(raw_dir)]) == 0
    )
    second = capsys.readouterr().out

    staged = pg.execute("select count(*) from event").fetchone()[0]
    assert staged > 0
    assert f"{staged} events: {staged} inserted, 0 updated, 0 unchanged" in first
    assert f"{staged} events: 0 inserted, 0 updated, {staged} unchanged, 0 deleted" in second


def test_cli_needs_a_connection_string(monkeypatch):
    monkeypatch.delenv("DISASTERAI_DSN", raising=False)
    with pytest.raises(SystemExit, match="DISASTERAI_DSN"):
        main(["db", "load"])


def test_cli_bench_writes_the_report(pg, db_events, divipola_path, tmp_path, capsys, monkeypatch):
    import os

    from conftest import TEST_DSN_ENVIRONMENT

    from disasterai.db.load import load_events

    load_events(pg, db_events, divipola_path)
    schema = pg.execute("select current_schema()").fetchone()[0]
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema},public")
    out = tmp_path / "databases"
    dsn = os.environ[TEST_DSN_ENVIRONMENT]
    assert main(["db", "bench", "--dsn", dsn, "--repeat", "2", "--out", str(out)]) == 0
    assert "near_town:" in capsys.readouterr().out
    assert (out / "README.md").exists() and (out / "figures" / "indexes.png").exists()


def test_cli_live_fetch_polls_and_stores(pg, monkeypatch, capsys):
    import os

    from conftest import TEST_DSN_ENVIRONMENT
    from test_live_ingest import quake

    from disasterai.live import gdacs, usgs

    schema = pg.execute("select current_schema()").fetchone()[0]
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema},public")
    versions = iter([[quake("us1")], [quake("us1", minutes=5, severity=5.6)]])
    monkeypatch.setattr(usgs, "fetch", lambda feed, skipped: next(versions))
    monkeypatch.setattr(gdacs, "fetch", lambda *a, **k: pytest.fail("gdacs not requested"))

    dsn = os.environ[TEST_DSN_ENVIRONMENT]
    args = ["live", "fetch", "--dsn", dsn, "--source", "usgs", "--times", "2", "--every", "0"]
    assert main(args) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("usgs: 1 alerts: 1 new, 0 updated")
    assert out[1].startswith("usgs: 1 alerts: 0 new, 1 updated")
    assert pg.execute("select count(*) from ingest_run").fetchone() == (2,)


def test_cli_live_fetch_survives_a_network_failure(pg, monkeypatch, capsys):
    import os

    from conftest import TEST_DSN_ENVIRONMENT

    from disasterai.live import gdacs, usgs

    schema = pg.execute("select current_schema()").fetchone()[0]
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema},public")

    def down(*args, **kwargs):
        raise OSError("network is unreachable")

    monkeypatch.setattr(usgs, "fetch", down)
    monkeypatch.setattr(gdacs, "fetch", lambda *a, **k: [])
    dsn = os.environ[TEST_DSN_ENVIRONMENT]
    assert main(["live", "fetch", "--dsn", dsn]) == 0  # GDACS still worked
    captured = capsys.readouterr()
    assert "usgs: fetch failed: network is unreachable" in captured.err
    assert captured.out.startswith("gdacs: 0 alerts")
    assert main(["live", "fetch", "--dsn", dsn, "--source", "usgs"]) == 1  # nothing worked
