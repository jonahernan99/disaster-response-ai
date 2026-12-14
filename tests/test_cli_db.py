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
