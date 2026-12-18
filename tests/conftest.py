"""Small stand-ins for the raw downloads, in the same formats as the real files."""

import csv
from datetime import datetime

import numpy as np
import pytest
from openpyxl import Workbook

from disasterai import colombia
from disasterai.canada import CDD_DATASET
from disasterai.events import Event

DIVIPOLA_CSV = """\
"cod_dpto","dpto","cod_mpio","nom_mpio","tipo_municipio","longitud","latitud"
"05","ANTIOQUIA","05001","MEDELLÍN","Municipio","-75,581775","6,246631"
"11","BOGOTÁ, D.C.","11001","BOGOTÁ, D.C.","Municipio","-74,107807","4,64829"
"19","CAUCA","19760","SOTARÁ - PAISPAMBA","Municipio","-76,612",""
"20","CESAR","20443","MANAURE BALCÓN DEL CESAR","Municipio","-73,0","10,3"
"44","LA GUAJIRA","44560","MANAURE","Municipio","-72,4","11,7"
"52","NARIÑO","52001","PASTO","Municipio","-77,28","1,21"
"76","VALLE DEL CAUCA","76001","SANTIAGO DE CALI","Municipio","-76,52","3,43"
"""

_COUNTS_2025 = {
    "muertos": "0",
    "heridos": "0",
    "desapa": "0",
    "personas": "4",
    "familias": "1",
    "viv_destru": "0",
    "viv_aver": "1",
}


@pytest.fixture
def divipola_path(tmp_path):
    path = tmp_path / "divipola.csv"
    path.write_text(DIVIPOLA_CSV, encoding="utf-8")
    return path


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _ungrd_row(code_column, code, department, municipality, event, date, counts, comment=None):
    row = {"fecha": f"{date}T00:00:00.000", "departamento": department}
    row.update({"municipio": municipality, "evento": event, code_column: code})
    row.update(counts)
    if comment is not None:
        row["comentarios"] = comment
    return row


@pytest.fixture
def raw_dir(tmp_path, divipola_path):
    """A raw folder with every file that ``disasterai build`` reads."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / f"divipola-{colombia.DIVIPOLA_DATASET}.csv").write_text(DIVIPOLA_CSV, encoding="utf-8")
    old, mid, new = colombia.UNGRD_DATASETS
    counts_old = {column: "1" for column in old.columns.values()}
    _write_csv(
        raw / f"ungrd-{old.id}.csv",
        [
            _ungrd_row(
                old.code_column,
                "76001",
                "VALLE DEL CAUCA",
                "CALI",
                "INUNDACION",
                "2019-05-02",
                counts_old,
            ),
            _ungrd_row(
                old.code_column,
                "5001",
                "ANTIOQUIA",
                "MEDELLIN",
                "INCENDIO DE COBERTURA VEGETAL",
                "2020-02-10",
                counts_old,
            ),
        ],
    )
    _write_csv(
        raw / f"ungrd-{mid.id}.csv",
        [
            _ungrd_row(
                mid.code_column,
                "11001",
                "CUNDINAMARCA",
                "BOGOTA",
                "INCENDIO FORESTAL",
                "2024-01-20",
                counts_old,
                comment="CDGRD INFORMA: incendio forestal en los cerros orientales.",
            )
        ],
    )
    _write_csv(
        raw / f"ungrd-{new.id}.csv",
        [
            # A running number where the DIVIPOLA code should be, as in the real file.
            _ungrd_row(
                new.code_column,
                "20045",
                "VALLE DEL CAUCA",
                "CALI",
                "VENDAVAL",
                "2025-03-01",
                _COUNTS_2025,
                comment="",
            ),
            _ungrd_row(
                new.code_column,
                "20046",
                "BOLIVAR",
                "DEPARTAMENTO",
                "SEQUIA",
                "2025-03-02",
                _COUNTS_2025,
                comment="Sequía en todo el departamento.",
            ),
        ],
    )

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(
        [
            "EVENT_ID",
            "EVENT_TYPE",
            "EVENT_TYPE_DESCRIPTION",
            "EVENT_START_DATE",
            "EVENT_END_DATE",
            "DEAD",
            "PLACE",
            "COMMENT",
            "TOTAL_COST",
            "GEOG_OBJ",
            "PROVINCES_AFFECTED / PROVINCES AFFECTÉES",
        ]
    )
    sheet.append(
        [7, "FL", "Flood", datetime(2013, 6, 19), None, 5, "Calgary AB", "Flood."]
        + [6e9, "POINT (-114.07 51.05)", "AB"]
    )
    workbook.save(raw / "cdd-extract-en.xlsx")
    return raw


@pytest.fixture
def synthetic_events():
    """Seven years of random Colombian events: enough months for every analytics test."""
    rng = np.random.default_rng(5)
    hazards = ["flood", "mass_movement", "storm", "wildfire", "structural_fire"]
    departments = ["05", "08", "19", "50", "18", "88"]
    return [
        Event(
            event_id=f"{year}-{month}-{i}",
            country="CO",
            source="test",
            dataset="test",
            start_date=f"{year}-{month:02d}-01",
            end_date=None,
            raw_type="x",
            hazard=hazards[rng.integers(5)],
            hazard_group="natural",
            admin1_code=departments[rng.integers(6)],
            people_affected=int(rng.poisson(10)),
        )
        for year in range(2019, 2026)
        for month in range(1, 13)
        for i in range(10)
    ]


@pytest.fixture
def synthetic_oni():
    months = [(y, m) for y in range(2019, 2026) for m in range(1, 13)]
    return {month: float(np.sin(i / 7)) for i, month in enumerate(months)}


TEST_DSN_ENVIRONMENT = "DISASTERAI_TEST_DSN"


@pytest.fixture
def pg():
    """A connection to a throw-away schema of the test database, with the tables created.

    Skipped unless DISASTERAI_TEST_DSN points to a PostgreSQL server with PostGIS (CI runs
    one as a service container).
    """
    import os
    import uuid

    dsn = os.environ.get(TEST_DSN_ENVIRONMENT)
    if not dsn:
        pytest.skip(f"{TEST_DSN_ENVIRONMENT} is not set")
    psycopg = pytest.importorskip("psycopg")
    from disasterai.db import create_schema

    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(dsn) as conn:
        conn.execute("create extension if not exists postgis")
        conn.execute(f"create schema {schema}")
        conn.execute(f"set search_path to {schema}, public")
        conn.commit()
        # Autocommit: a plain statement commits at once and conn.transaction() opens a real
        # transaction, never a savepoint inside one left open by an earlier SELECT, so other
        # connections (parallel writers, the CLI) see what the test wrote.
        conn.autocommit = True
        try:
            create_schema(conn)
            yield conn
        finally:
            conn.rollback()
            conn.execute(f"drop schema {schema} cascade")
            conn.commit()


@pytest.fixture
def db_events():
    """Three events that satisfy every schema rule (municipalities from DIVIPOLA_CSV)."""
    return [
        Event(
            event_id="CO-wwkg-r6te-000001",
            country="CO",
            source="ungrd",
            dataset="wwkg-r6te",
            start_date="2022-04-10",
            end_date=None,
            raw_type="INUNDACION",
            hazard="flood",
            hazard_group="natural",
            admin1_code="05",
            admin2_code="05001",
            latitude=6.246631,
            longitude=-75.581775,
            location_method="code",
            people_affected=120,
        ),
        Event(
            event_id="CO-wwkg-r6te-000002",
            country="CO",
            source="ungrd",
            dataset="wwkg-r6te",
            start_date="2022-02-01",
            end_date=None,
            raw_type="INCENDIO DE COBERTURA VEGETAL",
            hazard="wildfire",
            hazard_group="natural",
            admin1_code="52",
            location_method="department",
        ),
        Event(
            event_id="CA-cdd-1",
            country="CA",
            source="cdd",
            dataset=CDD_DATASET,
            start_date="2013-06-19",
            end_date="2013-07-01",
            raw_type="FL Flood",
            hazard="flood",
            hazard_group="natural",
            admin1_code="AB",
            latitude=51.05,
            longitude=-114.07,
            location_method="point",
            deaths=5,
            total_cost=5_000_000.0,
            cost_currency="CAD",
            description="Calgary AB, June 2013. Heavy rain.",
        ),
    ]


@pytest.fixture
def pg_connect(pg):
    """Opens more connections to the schema of ``pg`` (for tests with parallel writers)."""
    import os

    import psycopg

    schema = pg.execute("select current_schema()").fetchone()[0]
    opened = []

    def connect():
        conn = psycopg.connect(
            os.environ[TEST_DSN_ENVIRONMENT], options=f"-c search_path={schema},public"
        )
        opened.append(conn)
        return conn

    yield connect
    for conn in opened:
        conn.close()


@pytest.fixture
def live_pg(pg):
    """``pg`` with the live-alert tables of live.sql."""
    from disasterai.live.ingest import create_live_schema

    create_live_schema(pg)
    return pg
