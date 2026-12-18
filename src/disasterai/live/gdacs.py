"""GDACS, the Global Disaster Alert and Coordination System (UN and European Commission).

The event-list API returns GeoJSON pages of 100 events, newest first. An event (``eventid``)
has episodes; ``datemodified`` changes when an episode updates it. Dates are UTC without an
offset. Long events (droughts) stay in the list while they last.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
from urllib.parse import urlencode

from disasterai import live
from disasterai.live import Alert

API_URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
PAGE_SIZE = 100
HAZARDS = {
    "EQ": "earthquake",
    "TC": "storm",
    "FL": "flood",
    "VO": "volcanic",
    "DR": "drought",
    "WF": "wildfire",
    "TS": "tsunami",
}
LEVELS = {"green", "orange", "red"}
# Types asked for. "TS" is NOT accepted by the API: added to the list, it silently returns
# earthquakes only (checked 2026-12-17), so tsunamis are only mapped if they ever appear.
REQUESTED = ("EQ", "TC", "FL", "VO", "DR", "WF")


def page_url(start: date, end: date, page: int = 1) -> str:
    query = {
        "eventlist": ";".join(REQUESTED),
        "fromdate": start.isoformat(),
        "todate": end.isoformat(),
        "alertlevel": "green;orange;red",
        "pagenumber": page,
    }
    return f"{API_URL}?{urlencode(query, safe=';')}"


def _time(text: str | None) -> datetime | None:
    if not text:
        return None
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def parse(document: dict, skipped: Counter | None = None) -> list[Alert]:
    skipped = skipped if skipped is not None else Counter()
    alerts = []
    for feature in document.get("features", []):
        props = feature.get("properties") or {}
        coordinates = (feature.get("geometry") or {}).get("coordinates") or []
        hazard = HAZARDS.get(props.get("eventtype"))
        if hazard is None:
            skipped[f"eventtype:{props.get('eventtype')}"] += 1
            continue
        start, modified = _time(props.get("fromdate")), _time(props.get("datemodified"))
        if len(coordinates) < 2 or start is None or modified is None:
            skipped["incomplete"] += 1
            continue
        end = _time(props.get("todate"))
        if end is not None and end < start:
            skipped["end_before_start"] += 1
            end = None
        severity = props.get("severitydata") or {}
        level = (props.get("alertlevel") or "").lower()
        urls = props.get("url") or {}
        alerts.append(
            Alert(
                source="gdacs",
                source_id=f"{props['eventtype']}{props['eventid']}",
                hazard=hazard,
                title=props.get("name") or props.get("description") or "",
                event_time=start,
                end_time=end,
                modified=modified,
                latitude=float(coordinates[1]),
                longitude=float(coordinates[0]),
                severity=severity.get("severity"),
                severity_unit=severity.get("severityunit") or None,
                alert_level=level if level in LEVELS else None,
                country=props.get("iso3") or None,
                url=urls.get("report") if isinstance(urls, dict) else None,
            )
        )
    return alerts


def fetch(
    start: date, end: date, max_pages: int = 20, skipped: Counter | None = None
) -> list[Alert]:
    """Every page of events active between ``start`` and ``end`` (at most ``max_pages``)."""
    alerts: list[Alert] = []
    for page in range(1, max_pages + 1):
        document = live.fetch_json(page_url(start, end, page))
        alerts += parse(document, skipped)
        if len(document.get("features", [])) < PAGE_SIZE:
            break
    return alerts
