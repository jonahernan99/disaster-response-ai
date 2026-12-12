"""El Niño-Southern Oscillation: NOAA's Oceanic Niño Index (ONI).

The ONI is the 3-month running mean of sea-surface temperature anomalies in the Niño 3.4
region of the Pacific. Each value belongs to an overlapping season (``DJF``, ``JFM``, ...) and
is assigned here to the season's middle month, so ``DJF 2024`` becomes January 2024 and
``NDJ 2025`` becomes December 2025.

NOAA's Climate Prediction Center calls a period El Niño (La Niña) when the ONI is at or above
+0.5 (at or below -0.5) for at least five consecutive overlapping seasons; :func:`phases`
applies that rule to the two-decimal values of the file. NOAA's published table rounds to one
decimal first, so a borderline month (an anomaly of 0.46, say) can be labelled differently.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
SEASONS = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")
THRESHOLD = 0.5
MIN_RUN = 5

Month = tuple[int, int]  # (year, month)


def parse_oni(lines: Iterable[str]) -> dict[Month, float]:
    """Read ``oni.ascii.txt`` into ``{(year, centre month): anomaly}``."""
    values: dict[Month, float] = {}
    for line in lines:
        parts = line.split()
        if len(parts) != 4 or parts[0] not in SEASONS:
            continue  # header or blank line
        season, year, _total, anomaly = parts
        values[(int(year), SEASONS.index(season) + 1)] = float(anomaly)
    return values


def read_oni(path: Path) -> dict[Month, float]:
    with path.open(encoding="utf-8") as handle:
        return parse_oni(handle)


def phases(oni: dict[Month, float]) -> dict[Month, str]:
    """``"el_nino"``, ``"la_nina"`` or ``"neutral"`` for every month, by NOAA's 5-season rule.

    A run is broken by a missing month as well as by a value inside the threshold.
    """
    months = sorted(oni)
    result = {month: "neutral" for month in months}
    for phase, inside in (
        ("el_nino", lambda v: v >= THRESHOLD),
        ("la_nina", lambda v: v <= -THRESHOLD),
    ):
        run: list[Month] = []
        previous: Month | None = None
        for month in [*months, None]:
            consecutive = (
                month is not None
                and previous is not None
                and _next_month(previous) == month
                and bool(run)
            )
            if month is not None and inside(oni[month]) and (consecutive or not run):
                run.append(month)
            else:
                if len(run) >= MIN_RUN:
                    for member in run:
                        result[member] = phase
                run = [month] if month is not None and inside(oni[month]) else []
            previous = month
    return result


def _next_month(month: Month) -> Month:
    year, number = month
    return (year + 1, 1) if number == 12 else (year, number + 1)
