"""The shared event record that every source is converted to."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Event:
    """One disaster or emergency, in the same shape for every country.

    Counts are ``None`` when the source does not report them. A zero means the source
    reported zero, which for UNGRD may also mean "not recorded": the source does not
    distinguish the two.
    """

    event_id: str
    country: str  # ISO 3166-1 alpha-2
    source: str
    dataset: str
    start_date: str  # ISO date
    end_date: str | None
    raw_type: str
    hazard: str
    hazard_group: str
    admin1_code: str | None = None
    admin1_name: str | None = None
    admin2_code: str | None = None
    admin2_name: str | None = None
    place: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    location_method: str | None = None
    deaths: int | None = None
    injured: int | None = None
    missing: int | None = None
    people_affected: int | None = None
    families_affected: int | None = None
    evacuated: int | None = None
    homes_destroyed: int | None = None
    homes_damaged: int | None = None
    total_cost: float | None = None
    cost_currency: str | None = None
    description: str | None = None


FIELDS = tuple(field.name for field in fields(Event))
_INT_FIELDS = {
    "deaths",
    "injured",
    "missing",
    "people_affected",
    "families_affected",
    "evacuated",
    "homes_destroyed",
    "homes_damaged",
}
_FLOAT_FIELDS = {"latitude", "longitude", "total_cost"}


def write_events(events: Iterable[Event], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for event in events:
            row = {key: "" if value is None else value for key, value in asdict(event).items()}
            writer.writerow(row)
            count += 1
    return count


def read_events(path: Path) -> list[Event]:
    events = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            values: dict[str, object] = {}
            for key, text in row.items():
                if text == "" and key not in ("event_id", "raw_type"):
                    values[key] = None
                elif key in _INT_FIELDS:
                    values[key] = int(text)
                elif key in _FLOAT_FIELDS:
                    values[key] = float(text)
                else:
                    values[key] = text
            events.append(Event(**values))
    return events
