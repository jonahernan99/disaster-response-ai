"""PostgreSQL + PostGIS store for the events table (module 2, Advanced Databases).

Needs the ``db`` extra (``psycopg``) and a PostgreSQL server with PostGIS. The connection
string follows libpq: ``postgresql://user@host:port/dbname`` or ``"host=... dbname=..."``.
"""

from __future__ import annotations

from importlib.resources import files
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import psycopg

DSN_ENVIRONMENT = "DISASTERAI_DSN"


def sql_file(name: str) -> str:
    return files("disasterai.db").joinpath(name).read_text(encoding="utf-8")


def connect(dsn: str) -> psycopg.Connection:
    try:
        import psycopg
    except ImportError as error:  # pragma: no cover - depends on the installed extras
        raise RuntimeError(
            'the database commands need psycopg: pip install "disaster-response-ai[db]"'
        ) from error
    return psycopg.connect(dsn)


def create_schema(conn: psycopg.Connection) -> None:
    """Create the tables if they do not exist (safe to run again)."""
    with conn.transaction():
        conn.execute(sql_file("schema.sql"))
