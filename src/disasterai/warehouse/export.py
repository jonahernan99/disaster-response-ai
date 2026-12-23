"""Export the star schema as CSV files that Power BI (or any tool) can import.

One file per table, with a header, written by COPY. Booleans are written as true/false, which
Power BI reads as logical values (PostgreSQL's CSV default is t/f). ``relationships.csv``
lists each many-to-one relationship to create in the model, read from the foreign keys.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from psycopg import sql

from disasterai.warehouse.catalog import TABLES, columns, foreign_keys

if TYPE_CHECKING:
    import psycopg


def _select(conn: psycopg.Connection, table: str) -> sql.Composed:
    items = []
    for column in columns(conn, table):
        name = sql.Identifier(column.name)
        if column.type == "boolean":
            items.append(sql.SQL("{}::text as {}").format(name, name))
        else:
            items.append(name)
    first = sql.Identifier(columns(conn, table)[0].name)
    return sql.SQL("select {} from {} order by {}").format(
        sql.SQL(", ").join(items), sql.Identifier(table), first
    )


def export(conn: psycopg.Connection, out_dir: Path) -> dict[str, int]:
    """Write every table and relationships.csv; return the rows written per table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for table in TABLES:
        path = out_dir / f"{table}.csv"
        query = sql.SQL("copy ({}) to stdout with (format csv, header)").format(
            _select(conn, table)
        )
        with path.open("wb") as handle, conn.cursor() as cursor, cursor.copy(query) as copy:
            for chunk in copy:
                handle.write(chunk)
        written[table] = conn.execute(
            sql.SQL("select count(*) from {}").format(sql.Identifier(table))
        ).fetchone()[0]
    with (out_dir / "relationships.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["from_table", "from_column", "to_table", "to_column", "cardinality"])
        for key in foreign_keys(conn):
            if key.table in TABLES and key.references in TABLES:
                writer.writerow(
                    [key.table, key.column, key.references, key.referenced_column, "many-to-one"]
                )
    return written
