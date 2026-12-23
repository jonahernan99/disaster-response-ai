"""What the database says about the warehouse tables: columns and foreign keys.

Read from the system catalogs, so the exported relationships and the schema diagram can never
drift from the tables that exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import psycopg

TABLES = ("fact_event", "dim_date", "dim_hazard", "dim_place", "dim_source")


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool
    primary_key: bool


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str
    references: str
    referenced_column: str


def columns(conn: psycopg.Connection, table: str) -> list[Column]:
    rows = conn.execute(
        """
        select a.attname, format_type(a.atttypid, a.atttypmod), not a.attnotnull,
               coalesce(a.attnum = any(i.indkey), false)
        from pg_attribute a
        left join pg_index i on i.indrelid = a.attrelid and i.indisprimary
        where a.attrelid = (quote_ident(current_schema()) || '.' || %s)::regclass
          and a.attnum > 0 and not a.attisdropped
        order by a.attnum
        """,
        (table,),
    ).fetchall()
    return [Column(*row) for row in rows]


def foreign_keys(conn: psycopg.Connection) -> list[ForeignKey]:
    """Single-column foreign keys between tables of the current schema."""
    rows = conn.execute(
        """
        select c.conrelid::regclass::text, a.attname, c.confrelid::regclass::text, r.attname
        from pg_constraint c
        join pg_attribute a on a.attrelid = c.conrelid and a.attnum = c.conkey[1]
        join pg_attribute r on r.attrelid = c.confrelid and r.attnum = c.confkey[1]
        where c.contype = 'f' and cardinality(c.conkey) = 1
          and c.connamespace = current_schema()::regnamespace
        order by 1, 2
        """
    ).fetchall()
    return [ForeignKey(*(name.split(".")[-1] for name in row)) for row in rows]
