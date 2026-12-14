"""Canada: the Canadian Disaster Database (Public Safety Canada).

The open-data extract is one XLSX sheet, one row per event since 1900, with the event type as
a two-letter code (``FL`` flood, ``WF`` wildfire, ...). Missing values are the text ``NULL``.
Costs are in Canadian dollars of the year of the event (not adjusted for inflation).

Provinces are given as space-separated codes (``"AB MB SK"``); ``IN`` marks events outside
Canada that affected Canadians (for example the 2004 Indian Ocean tsunami).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path

from openpyxl import load_workbook

from disasterai.events import Event
from disasterai.hazards import HazardTable

CDD_DATASET = "1c3d15f9-9cfa-4010-8462-0d67e493d9b9"
CDD_URL = (
    "https://open.canada.ca/data/dataset/1c3d15f9-9cfa-4010-8462-0d67e493d9b9/resource/"
    "c701e05e-4554-4c96-b7c9-0ec4a845fe91/download/cdd-extract-1.xlsx"
)

PROVINCES = {
    "AB": "Alberta",
    "BC": "British Columbia",
    "MB": "Manitoba",
    "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador",
    "NS": "Nova Scotia",
    "NT": "Northwest Territories",
    "NU": "Nunavut",
    "ON": "Ontario",
    "PE": "Prince Edward Island",
    "QC": "Quebec",
    "SK": "Saskatchewan",
    "YT": "Yukon",
}
OUTSIDE_CANADA = "IN"

# A generous box around Canada and its coastal waters (offshore events such as ship losses
# off Newfoundland sit east of -52), used only to spot coordinates written in the wrong order.
CANADA_LATITUDES = (40.0, 85.0)
CANADA_LONGITUDES = (-145.0, -45.0)

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def read_sheet(path: Path) -> list[dict[str, object]]:
    """Rows of the first sheet as dictionaries; fully empty rows are dropped."""
    workbook = load_workbook(path, read_only=True)
    try:
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        header = [str(name).strip() for name in next(rows)]
        # Read-only sheets may return short rows; missing trailing cells are simply absent.
        return [
            dict(zip(header, row, strict=False))
            for row in rows
            if any(value is not None for value in row)
        ]
    finally:
        workbook.close()


def _value(raw: object) -> object | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.replace("\xa0", " ").strip()
        return None if text in ("", "NULL") else text
    return raw


def _number(raw: object, column: str, quality: Counter) -> float | None:
    value = _value(raw)
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if _NUMBER.fullmatch(str(value).replace(",", "")):
        return float(str(value).replace(",", ""))
    quality[f"bad_number:{column}"] += 1
    return None


def _integer(raw: object, column: str, quality: Counter) -> int | None:
    number = _number(raw, column, quality)
    return None if number is None else int(round(number))


def _date(raw: object) -> str | None:
    value = _value(raw)
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        return value[:10]
    return None


def parse_geometry(text: object) -> tuple[float, float, str] | None:
    """``(latitude, longitude, method)`` from a WKT ``POINT`` or ``POLYGON``.

    A polygon is reduced to the mean of its vertices: good enough to place an event on a
    national map, not to measure areas.
    """
    value = _value(text)
    if not isinstance(value, str):
        return None
    pairs = re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", value)
    if not pairs:
        return None
    longitudes = [float(lon) for lon, _ in pairs]
    latitudes = [float(lat) for _, lat in pairs]
    if value.upper().startswith("POINT"):
        return latitudes[0], longitudes[0], "point"
    if len(pairs) > 1 and pairs[0] == pairs[-1]:  # closed ring: last vertex repeats the first
        longitudes, latitudes = longitudes[:-1], latitudes[:-1]
    return sum(latitudes) / len(latitudes), sum(longitudes) / len(longitudes), "polygon_mean"


def in_canada_box(latitude: float, longitude: float) -> bool:
    return (
        CANADA_LATITUDES[0] <= latitude <= CANADA_LATITUDES[1]
        and CANADA_LONGITUDES[0] <= longitude <= CANADA_LONGITUDES[1]
    )


def fix_swapped(latitude: float, longitude: float) -> tuple[float, float, bool]:
    """Swap a point written as ``latitude longitude`` instead of WKT's ``longitude latitude``.

    A few CDD points read as, for example, latitude -66.3 and longitude 50.2 for Sept-Îles,
    Quebec. A point is swapped only when it falls outside Canada's box and the swapped
    point falls inside, so correct offshore points are never touched.
    """
    if not in_canada_box(latitude, longitude) and in_canada_box(longitude, latitude):
        return longitude, latitude, True
    return latitude, longitude, False


def cdd_events(
    rows: list[dict[str, object]], hazards: HazardTable, quality: Counter
) -> Iterator[Event]:
    province_column = next((c for c in rows[0] if c.startswith("PROVINCES_AFFECTED")), None)
    for row in rows:
        quality["rows"] += 1
        code = str(_value(row["EVENT_TYPE"]) or "")
        hazard = hazards.lookup("cdd", code)
        if hazard is None:
            quality[f"unmapped_hazard:{code}"] += 1
            hazard_name, group = "other", "other"
        else:
            hazard_name, group = hazard.hazard, hazard.group

        provinces = str(_value(row.get(province_column)) or "").split() if province_column else []
        admin1 = provinces[0] if len(provinces) == 1 and provinces[0] in PROVINCES else None
        if len(provinces) > 1:
            quality["several_provinces"] += 1

        geometry = parse_geometry(row.get("GEOG_OBJ"))
        latitude, longitude, method = geometry if geometry else (None, None, "none")
        if latitude is not None and longitude is not None and OUTSIDE_CANADA not in provinces:
            latitude, longitude, swapped = fix_swapped(latitude, longitude)
            quality["swapped_coordinates"] += swapped
        if OUTSIDE_CANADA in provinces:
            # Keep these events (they affected Canadians) but off the map of Canada.
            latitude, longitude, method = None, None, "outside_canada"
            quality["outside_canada"] += 1

        cost = _number(row.get("TOTAL_COST"), "TOTAL_COST", quality)
        start = _date(row.get("EVENT_START_DATE"))
        if start is None:
            quality["missing_start_date"] += 1
            continue
        end = _date(row.get("EVENT_END_DATE"))
        if end is not None and end < start:
            # One record ends in 1914 but starts in 1941; its comment confirms 1941. The start
            # date is kept and the impossible end date dropped.
            quality["end_before_start"] += 1
            end = None
        description = _value(row.get("EVENT_TYPE_DESCRIPTION"))
        yield Event(
            event_id=f"CA-cdd-{_integer(row['EVENT_ID'], 'EVENT_ID', quality)}",
            country="CA",
            source="cdd",
            dataset=CDD_DATASET,
            start_date=start,
            end_date=end,
            raw_type=f"{code} {description}" if description else code,
            hazard=hazard_name,
            hazard_group=group,
            admin1_code=admin1,
            admin1_name=PROVINCES.get(admin1 or ""),
            place=_value(row.get("PLACE")),
            latitude=latitude,
            longitude=longitude,
            location_method=method,
            deaths=_integer(row.get("DEAD"), "DEAD", quality),
            injured=_integer(row.get("INJURED"), "INJURED", quality),
            evacuated=_integer(row.get("EVACUATED"), "EVACUATED", quality),
            total_cost=cost,
            cost_currency="CAD" if cost is not None else None,
            description=_value(row.get("COMMENT")),
        )
