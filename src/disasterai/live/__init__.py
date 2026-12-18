"""Live alerts from global feeds that need no key: USGS earthquakes and GDACS.

Each feed is read into the same :class:`Alert` record, then stored by
:mod:`disasterai.live.ingest`. Times are timezone-aware UTC.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class Alert:
    source: str  # "usgs" or "gdacs"
    source_id: str
    hazard: str  # one of disasterai.hazards.HAZARDS
    title: str
    event_time: datetime
    modified: datetime  # the source's last-update time: the alert's version
    latitude: float
    longitude: float
    end_time: datetime | None = None
    severity: float | None = None
    severity_unit: str | None = None
    alert_level: str | None = None  # green, yellow, orange, red
    country: str | None = None
    url: str | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)  # other ids of a merged event

    @property
    def key(self) -> tuple[str, str]:
        return self.source, self.source_id


def from_epoch_ms(value: int | float) -> datetime:
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc)


def fetch_json(url: str, timeout: float = 60) -> dict:
    from disasterai.sources import read_url

    return json.loads(read_url(url, timeout=timeout))
