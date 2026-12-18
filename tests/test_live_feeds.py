from collections import Counter
from datetime import date, datetime, timezone

import pytest

from disasterai.live import gdacs, usgs

USGS_FEED = {
    "features": [
        {
            "id": "us7000abcd",
            "properties": {
                "type": "earthquake",
                "mag": 6.1,
                "magType": "mww",
                "title": "M 6.1 - 20 km S of Mocoa, Colombia",
                "time": 1797533840125,
                "updated": 1797535678040,
                "alert": "yellow",
                "ids": ",at00abcd,us7000abcd,pt00abcd,",
                "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us7000abcd",
            },
            "geometry": {"type": "Point", "coordinates": [-76.65, 0.97, 10.0]},
        },
        {
            "id": "uu123",
            "properties": {"type": "quarry blast", "time": 1, "updated": 2},
            "geometry": {"coordinates": [-112.0, 40.5, 0]},
        },
        {
            "id": "nc456",
            "properties": {"type": "earthquake", "time": 1, "updated": None},
            "geometry": {"coordinates": [-122.0, 38.0, 5]},
        },
    ]
}

GDACS_PAGE = {
    "features": [
        {
            "geometry": {"type": "Point", "coordinates": [-74.1, 4.6]},
            "properties": {
                "eventtype": "FL",
                "eventid": 1102345,
                "name": "Flood in Colombia",
                "alertlevel": "Orange",
                "fromdate": "2026-11-28T00:00:00",
                "todate": "2026-12-10T00:00:00",
                "datemodified": "2026-12-11T06:15:00",
                "iso3": "COL",
                "severitydata": {"severity": 1.5, "severityunit": ""},
                "url": {"report": "https://www.gdacs.org/report.aspx?eventid=1102345"},
            },
        },
        {
            "geometry": {"coordinates": [10.0, 10.0]},
            "properties": {
                "eventtype": "WF",
                "eventid": 77,
                "alertlevel": "Green",
                "fromdate": "2026-12-05T00:00:00",
                "todate": "2026-12-01T00:00:00",
                "datemodified": "2026-12-06T00:00:00",
                "iso3": "",
                "severitydata": {"severity": 1200, "severityunit": "ha"},
            },
        },
        {"geometry": {"coordinates": [0, 0]}, "properties": {"eventtype": "XX", "eventid": 1}},
    ]
}


def test_usgs_parse_keeps_earthquakes_and_their_merged_ids():
    skipped = Counter()
    (quake,) = usgs.parse(USGS_FEED, skipped)
    assert quake.key == ("usgs", "us7000abcd")
    assert quake.hazard == "earthquake"
    assert (quake.latitude, quake.longitude) == (0.97, -76.65)
    assert (quake.severity, quake.severity_unit, quake.alert_level) == (6.1, "mww", "yellow")
    assert quake.aliases == ("at00abcd", "pt00abcd")
    assert quake.event_time == datetime(2026, 12, 17, 18, 57, 20, 125000, tzinfo=timezone.utc)
    assert quake.modified > quake.event_time
    assert skipped == Counter({"type:quarry blast": 1, "incomplete": 1})


def test_usgs_feed_url():
    assert usgs.feed_url().endswith("/summary/4.5_week.geojson")
    with pytest.raises(ValueError, match="unknown USGS feed"):
        usgs.feed_url("5.0_year")


def test_gdacs_parse_maps_hazards_levels_and_dates():
    skipped = Counter()
    flood, fire = gdacs.parse(GDACS_PAGE, skipped)
    assert flood.key == ("gdacs", "FL1102345")
    assert (flood.hazard, flood.alert_level, flood.country) == ("flood", "orange", "COL")
    assert flood.event_time == datetime(2026, 11, 28, tzinfo=timezone.utc)
    assert flood.end_time == datetime(2026, 12, 10, tzinfo=timezone.utc)
    assert flood.severity_unit is None
    assert flood.url.startswith("https://www.gdacs.org/report.aspx")
    assert (fire.hazard, fire.alert_level, fire.country) == ("wildfire", "green", None)
    assert fire.end_time is None  # ended before it started: dropped and counted
    assert skipped == Counter({"end_before_start": 1, "eventtype:XX": 1})


def test_gdacs_page_url():
    url = gdacs.page_url(date(2026, 12, 1), date(2026, 12, 17), page=2)
    assert "eventlist=EQ;TC;FL;VO;DR;WF&" in url  # no TS: it breaks the whole list
    assert "fromdate=2026-12-01&todate=2026-12-17" in url
    assert url.endswith("pagenumber=2")


def test_gdacs_fetch_follows_pages_until_a_short_one(monkeypatch):
    full = {"features": [GDACS_PAGE["features"][0]] * gdacs.PAGE_SIZE}
    short = {"features": GDACS_PAGE["features"][1:2]}
    pages = []

    def fake_fetch(url):
        pages.append(url)
        return full if len(pages) == 1 else short

    monkeypatch.setattr(gdacs.live, "fetch_json", fake_fetch)
    alerts = gdacs.fetch(date(2026, 12, 1), date(2026, 12, 17))
    assert len(alerts) == gdacs.PAGE_SIZE + 1
    assert [url[-1] for url in pages] == ["1", "2"]


def test_usgs_fetch_reads_the_chosen_feed(monkeypatch):
    seen = []
    monkeypatch.setattr(usgs.live, "fetch_json", lambda url: seen.append(url) or USGS_FEED)
    assert len(usgs.fetch("2.5_day")) == 1
    assert seen == ["https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson"]
