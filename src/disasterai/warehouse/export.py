"""Export the star schema as CSV files that Power BI (or any tool) can import.

One file per table, with a header, written by COPY. Booleans are written as true/false, which
Power BI reads as logical values (PostgreSQL's CSV default is t/f). ``relationships.csv``
lists each many-to-one relationship to create in the model, read from the foreign keys.

Two Power BI rules shape the export:

* A table marked as the date table may hold no blank date, so dim_date is written without its
  "not recorded" row (key -1). Facts without an end date then fall under (Blank) on the
  end-date relationship.
* Only one relationship between two tables can be active, so the end-date relationship is
  listed as inactive; a measure turns it on with USERELATIONSHIP.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from psycopg import sql

from disasterai.warehouse.catalog import TABLES, columns, foreign_keys

if TYPE_CHECKING:
    import psycopg


WHERE = {"dim_date": "date_key <> -1"}


def _select(conn: psycopg.Connection, table: str) -> sql.Composed:
    items = []
    for column in columns(conn, table):
        name = sql.Identifier(column.name)
        if column.type == "boolean":
            items.append(sql.SQL("{}::text as {}").format(name, name))
        else:
            items.append(name)
    first = sql.Identifier(columns(conn, table)[0].name)
    where = sql.SQL(f"where {WHERE[table]} " if table in WHERE else "")
    return sql.SQL("select {} from {} {}order by {}").format(
        sql.SQL(", ").join(items), sql.Identifier(table), where, first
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
        with path.open(encoding="utf-8") as handle:
            written[table] = sum(1 for _ in handle) - 1  # data rows, after the header
    with (out_dir / "relationships.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["from_table", "from_column", "to_table", "to_column", "cardinality", "active"]
        )
        for key in foreign_keys(conn):
            if key.table in TABLES and key.references in TABLES:
                active = key.column != "end_date_key"
                writer.writerow(
                    [key.table, key.column, key.references, key.referenced_column]
                    + ["many-to-one", str(active).lower()]
                )
    return written
