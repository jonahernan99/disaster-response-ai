"""Turn the raw downloads into one events table plus a data-quality report."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from disasterai import canada, colombia
from disasterai.events import Event, write_events
from disasterai.hazards import HazardTable


def colombian_events(raw_dir: Path, hazards: HazardTable, quality: Counter) -> list[Event]:
    divipola = raw_dir / f"divipola-{colombia.DIVIPOLA_DATASET}.csv"
    gazetteer = colombia.Gazetteer(colombia.read_divipola(divipola))
    rows = {
        dataset.id: colombia.read_rows(raw_dir / f"ungrd-{dataset.id}.csv")
        for dataset in colombia.UNGRD_DATASETS
    }
    # Learn short municipality names from every release with trustworthy codes first, so
    # that the release without codes (2025) can use them.
    for dataset in colombia.UNGRD_DATASETS:
        if dataset.codes_reliable:
            quality["aliases_learned"] += colombia.learn_aliases(
                gazetteer, rows[dataset.id], dataset.code_column
            )
    events: list[Event] = []
    for dataset in colombia.UNGRD_DATASETS:
        events.extend(colombia.ungrd_events(rows[dataset.id], dataset, gazetteer, hazards, quality))
    return events


def canadian_events(raw_dir: Path, hazards: HazardTable, quality: Counter) -> list[Event]:
    rows = canada.read_sheet(raw_dir / "cdd-extract-en.xlsx")
    return list(canada.cdd_events(rows, hazards, quality))


def summarize(events: list[Event]) -> dict:
    by_country: dict[str, dict] = {}
    for country in sorted({event.country for event in events}):
        subset = [event for event in events if event.country == country]
        by_country[country] = {
            "events": len(subset),
            "first_date": min(event.start_date for event in subset),
            "last_date": max(event.start_date for event in subset),
            "hazards": dict(Counter(event.hazard for event in subset).most_common()),
            "location_methods": dict(Counter(event.location_method for event in subset)),
            "with_coordinates": sum(event.latitude is not None for event in subset),
        }
    return by_country


def build(raw_dir: Path, out_dir: Path) -> dict:
    hazards = HazardTable.load()
    quality = {"CO": Counter(), "CA": Counter()}
    events = colombian_events(raw_dir, hazards, quality["CO"])
    events += canadian_events(raw_dir, hazards, quality["CA"])
    events.sort(key=lambda event: (event.start_date, event.event_id))

    written = write_events(events, out_dir / "events.csv")
    report = {
        "events": written,
        "countries": summarize(events),
        "quality": {country: dict(sorted(counts.items())) for country, counts in quality.items()},
    }
    (out_dir / "quality.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
