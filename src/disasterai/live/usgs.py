"""USGS earthquake summary feeds (GeoJSON, public domain, no key).

https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php. A feature's ``id`` is the
preferred id of the event; ``ids`` lists every network id merged into it, so an event first
published under one id can later arrive under another. ``updated`` changes with every
revision.
"""

from __future__ import annotations

from collections import Counter

from disasterai import live
from disasterai.live import Alert, from_epoch_ms

FEED_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/{feed}.geojson"
FEEDS = ("significant_week", "4.5_day", "4.5_week", "2.5_day", "2.5_week", "all_day")
DEFAULT_FEED = "4.5_week"
PAGER_LEVELS = {"green", "yellow", "orange", "red"}


def feed_url(feed: str = DEFAULT_FEED) -> str:
    if feed not in FEEDS:
        raise ValueError(f"unknown USGS feed {feed!r}; choose from {', '.join(FEEDS)}")
    return FEED_URL.format(feed=feed)


def parse(document: dict, skipped: Counter | None = None) -> list[Alert]:
    """Earthquakes of one feed document. Other event types (quarry blasts, explosions) and
    features without a point are skipped and counted."""
    skipped = skipped if skipped is not None else Counter()
    alerts = []
    for feature in document.get("features", []):
        props = feature.get("properties") or {}
        coordinates = (feature.get("geometry") or {}).get("coordinates") or []
        if props.get("type") != "earthquake":
            skipped[f"type:{props.get('type')}"] += 1
            continue
        if len(coordinates) < 2 or props.get("time") is None or props.get("updated") is None:
            skipped["incomplete"] += 1
            continue
        source_id = feature["id"]
        aliases = tuple(
            sorted({i for i in (props.get("ids") or "").split(",") if i and i != source_id})
        )
        level = props.get("alert")
        alerts.append(
            Alert(
                source="usgs",
                source_id=source_id,
                hazard="earthquake",
                title=props.get("title") or f"M {props.get('mag')} earthquake",
                event_time=from_epoch_ms(props["time"]),
                modified=from_epoch_ms(props["updated"]),
                latitude=float(coordinates[1]),
                longitude=float(coordinates[0]),
                severity=props.get("mag"),
                severity_unit=props.get("magType"),
                alert_level=level if level in PAGER_LEVELS else None,
                url=props.get("url"),
                aliases=aliases,
            )
        )
    return alerts


def fetch(feed: str = DEFAULT_FEED, skipped: Counter | None = None) -> list[Alert]:
    return parse(live.fetch_json(feed_url(feed)), skipped)
