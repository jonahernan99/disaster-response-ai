"""Where the raw files come from, and how they are downloaded."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from disasterai import __version__, canada, colombia, enso
from disasterai.nlp import humaid

USER_AGENT = f"disaster-response-ai/{__version__}"


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    licence: str
    description: str


def raw_sources() -> list[Source]:
    sources = [
        Source(
            filename=f"ungrd-{dataset.id}.csv",
            url=colombia.dataset_url(dataset.id),
            licence=dataset.licence,
            description=f"UNGRD emergencies, Colombia, {dataset.period}",
        )
        for dataset in colombia.UNGRD_DATASETS
    ]
    sources.append(
        Source(
            filename=colombia.DIVIPOLA_FILE,
            url=colombia.dataset_url(colombia.DIVIPOLA_DATASET, limit=5000),
            licence="CC BY-SA 4.0",
            description="DIVIPOLA municipality codes and coordinates, Colombia (DANE)",
        )
    )
    sources.append(
        Source(
            filename="cdd-extract-en.xlsx",
            url=canada.CDD_URL,
            licence="Open Government Licence - Canada",
            description="Canadian Disaster Database, English extract (Public Safety Canada)",
        )
    )
    sources.append(
        Source(
            filename="oni.ascii.txt",
            url=enso.ONI_URL,
            licence="Public domain (NOAA, U.S. Government work)",
            description="Oceanic Niño Index, monthly El Niño / La Niña indicator (NOAA CPC)",
        )
    )
    sources += [
        Source(
            filename=humaid.filename(split),
            url=humaid.HUMAID_URL.format(split=split),
            licence=f"{humaid.HUMAID_LICENCE} (non-commercial, attribution)",
            description=f"HumAID disaster tweets with humanitarian labels, {split} split (QCRI)",
        )
        for split in humaid.SPLITS
    ]
    return sources


def read_url(url: str, retries: int = 3, timeout: float = 120) -> bytes:
    """The body of ``url``, retrying network errors with a growing pause."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except OSError:
            if attempt == retries:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")  # pragma: no cover


def fetch(url: str, destination: Path, retries: int = 3, timeout: float = 120) -> int:
    """Download ``url`` to ``destination`` (written atomically); return the size in bytes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    data = read_url(url, retries, timeout)
    partial.write_bytes(data)
    partial.replace(destination)
    return len(data)


def download(raw_dir: Path, force: bool = False, log=print) -> list[Path]:
    paths = []
    for source in raw_sources():
        path = raw_dir / source.filename
        if path.exists() and not force:
            log(f"skip {source.filename} (already downloaded; use --force to refresh)")
        else:
            size = fetch(source.url, path)
            log(f"got  {source.filename} ({size / 1e6:.1f} MB) - {source.description}")
        paths.append(path)
    return paths
