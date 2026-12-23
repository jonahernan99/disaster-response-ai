"""A star schema for reporting, built from the PostgreSQL store (module 4, Data Warehousing).

Needs the ``db`` extra and a database loaded with ``disasterai db load``. The tables can be
exported to CSV for Power BI or any other reporting tool.
"""

from __future__ import annotations

from importlib.resources import files

WAREHOUSE_SCHEMA = "warehouse"


def sql_file(name: str) -> str:
    return files("disasterai.warehouse").joinpath(name).read_text(encoding="utf-8")
