from collections import Counter
from datetime import datetime

import pytest
from openpyxl import Workbook

from disasterai import canada as ca
from disasterai.hazards import HazardTable

HEADER = [
    "EVENT_ID",
    "EVENT_TYPE",
    "EVENT_TYPE_DESCRIPTION",
    "EVENT_START_DATE",
    "EVENT_END_DATE",
    "INJURED",
    "DEAD",
    "EVACUATED",
    "PLACE",
    "COMMENT",
    "TOTAL_COST",
    "GEOG_OBJ",
    "PROVINCES_AFFECTED / PROVINCES AFFECTÉES",
]


@pytest.fixture
def sheet(tmp_path):
    workbook = Workbook()
    ws = workbook.active
    ws.append(HEADER)
    ws.append(
        [
            1,
            "FL",
            "Flood",
            datetime(2013, 6, 19),
            datetime(2013, 7, 1),
            "NULL",
            5,
            100000,
            "Calgary AB",
            "Calgary AB,\xa0June 2013. Heavy rain.",
            "5,000,000",
            "POINT (-114.07 51.05)",
            "AB",
        ]
    )
    ws.append(
        [
            2,
            "WF",
            "Wildfire",
            datetime(2016, 5, 1),
            None,
            0,
            0,
            "about 90000",
            "Fort McMurray",
            None,
            3.6e9,
            "POLYGON ((-111 56, -111 57, -110 57, -111 56))",
            "AB SK",
        ]
    )
    ws.append(
        [3, "TS", "Tsunami", datetime(2004, 12, 26), None, 0, 2, 0, "Indian Ocean"]
        + [None, "NULL", "POINT (95.9 3.3)", "IN"]
    )
    ws.append([None] * len(HEADER))  # trailing empty row, as in the real extract
    path = tmp_path / "cdd.xlsx"
    workbook.save(path)
    return path


def test_read_sheet_drops_empty_rows(sheet):
    rows = ca.read_sheet(sheet)
    assert len(rows) == 3
    assert rows[0]["PLACE"] == "Calgary AB"


def test_cdd_events(sheet):
    quality = Counter()
    flood, fire, tsunami = ca.cdd_events(ca.read_sheet(sheet), HazardTable.load(), quality)

    assert flood.event_id == "CA-cdd-1"
    assert (flood.start_date, flood.end_date) == ("2013-06-19", "2013-07-01")
    assert (flood.hazard, flood.raw_type) == ("flood", "FL Flood")
    assert (flood.admin1_code, flood.admin1_name) == ("AB", "Alberta")
    assert (flood.latitude, flood.longitude, flood.location_method) == (51.05, -114.07, "point")
    assert (flood.deaths, flood.injured, flood.evacuated) == (5, None, 100000)
    assert (flood.total_cost, flood.cost_currency) == (5_000_000, "CAD")
    assert flood.description == "Calgary AB, June 2013. Heavy rain."

    assert fire.hazard == "wildfire"
    assert fire.admin1_code is None  # two provinces
    assert fire.location_method == "polygon_mean"
    assert fire.latitude == pytest.approx(56.6667, abs=1e-3)
    assert fire.evacuated is None  # "about 90000" is not a number

    assert tsunami.location_method == "outside_canada"
    assert tsunami.latitude is None and tsunami.longitude is None
    assert tsunami.total_cost is None and tsunami.cost_currency is None

    assert quality["rows"] == 3
    assert quality["several_provinces"] == 1
    assert quality["outside_canada"] == 1
    assert quality["bad_number:EVACUATED"] == 1


@pytest.mark.parametrize(
    ("wkt", "expected"),
    [
        ("POINT (-75.5 45.3)", (45.3, -75.5, "point")),
        ("POLYGON ((0 0, 0 2, 2 2, 2 0, 0 0))", (1.0, 1.0, "polygon_mean")),
        ("NULL", None),
        (None, None),
        ("POINT EMPTY", None),
    ],
)
def test_parse_geometry(wkt, expected):
    assert ca.parse_geometry(wkt) == expected


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((-66.28, 50.16), (50.16, -66.28, True)),  # Sept-Iles written as "lat lon"
        ((45.3, -75.5), (45.3, -75.5, False)),  # Ottawa, correct
        ((41.73, -49.95), (41.73, -49.95, False)),  # offshore, Newfoundland Ridge
        ((3.3, 95.9), (3.3, 95.9, False)),  # outside Canada either way: left alone
    ],
)
def test_fix_swapped(point, expected):
    assert ca.fix_swapped(*point) == expected


def test_cdd_events_repairs_swapped_points_and_end_dates(tmp_path):
    workbook = Workbook()
    ws = workbook.active
    ws.append(HEADER)
    ws.append(
        [1601, "FL", "Flood", datetime(1900, 11, 21), datetime(1900, 11, 22), 0, 0, 0]
        + ["Sept-Iles, QC", None, "NULL", "POINT (50.16 -66.28)", "QC"]
    )
    ws.append(
        [1384, "EP", "Epidemic", datetime(1941, 6, 1), datetime(1914, 11, 15), 0, 0, 0]
        + ["Manitoba", None, "NULL", "POINT (-104.6 50.4)", "MB SK AB"]
    )
    path = tmp_path / "cdd.xlsx"
    workbook.save(path)

    quality = Counter()
    flood, epidemic = ca.cdd_events(ca.read_sheet(path), HazardTable.load(), quality)

    assert (flood.latitude, flood.longitude) == (50.16, -66.28)
    assert flood.end_date == "1900-11-22"
    assert (epidemic.start_date, epidemic.end_date) == ("1941-06-01", None)
    assert (epidemic.latitude, epidemic.longitude) == (50.4, -104.6)
    assert quality["swapped_coordinates"] == 1
    assert quality["end_before_start"] == 1
