"""One hazard taxonomy for every source.

Colombia (UNGRD) and Canada (Canadian Disaster Database) name events differently. Each raw
label is mapped to a shared ``hazard`` (flood, wildfire, ...) and a ``group`` (natural,
technological, conflict, other) through ``data/hazards.csv``, so that the two countries can be
compared. Labels missing from the table map to ``other`` and are reported, never guessed.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from importlib import resources

REPLACEMENT_CHARACTER = "\ufffd"

HAZARDS = (
    "flood",
    "mass_movement",
    "wildfire",
    "storm",
    "extreme_temperature",
    "drought",
    "earthquake",
    "volcanic",
    "tsunami",
    "erosion",
    "epidemic",
    "infestation",
    "space_weather",
    "water_shortage",
    "structural_fire",
    "transport_accident",
    "technological_accident",
    "conflict",
    "other",
)
GROUPS = ("natural", "technological", "conflict", "other")


@dataclass(frozen=True)
class Hazard:
    hazard: str
    group: str


UNKNOWN = Hazard("other", "other")


def normalize_label(label: str) -> str:
    """Upper-case, accent-free label with single spaces.

    The replacement character (U+FFFD), which some source files contain where an accented
    letter was lost, is kept so that :class:`HazardTable` can match it as a wildcard.
    """
    decomposed = unicodedata.normalize("NFKD", label)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.upper().split())


class HazardTable:
    """Maps ``(source, raw label)`` to a :class:`Hazard`."""

    def __init__(self, rows: list[dict[str, str]]):
        self._table: dict[str, dict[str, Hazard]] = {}
        groups: dict[str, str] = {}  # each hazard belongs to one group (the database relies on it)
        for row in rows:
            if row["hazard"] not in HAZARDS:
                raise ValueError(f"unknown hazard {row['hazard']!r} for {row['label']!r}")
            if row["group"] not in GROUPS:
                raise ValueError(f"unknown group {row['group']!r} for {row['label']!r}")
            if groups.setdefault(row["hazard"], row["group"]) != row["group"]:
                raise ValueError(
                    f"hazard {row['hazard']!r} is in two groups: "
                    f"{groups[row['hazard']]!r} and {row['group']!r} ({row['label']!r})"
                )
            labels = self._table.setdefault(row["source"], {})
            key = normalize_label(row["label"])
            if key in labels:
                raise ValueError(f"duplicate label {key!r} for source {row['source']!r}")
            labels[key] = Hazard(row["hazard"], row["group"])

    @classmethod
    def load(cls) -> HazardTable:
        text = resources.files("disasterai").joinpath("data/hazards.csv").read_text("utf-8")
        return cls(list(csv.DictReader(text.splitlines())))

    def labels(self, source: str) -> dict[str, Hazard]:
        return dict(self._table.get(source, {}))

    def lookup(self, source: str, label: str) -> Hazard | None:
        """Return the hazard for ``label``, or ``None`` if the table does not know it.

        A replacement character matches exactly one letter, so ``"INUNDACI\\ufffdN"``
        resolves to ``INUNDACION``. A wildcard match must be unique.
        """
        labels = self._table.get(source, {})
        key = normalize_label(label)
        if key in labels:
            return labels[key]
        if REPLACEMENT_CHARACTER not in key:
            return None
        pattern = re.compile(
            "".join("." if ch == REPLACEMENT_CHARACTER else re.escape(ch) for ch in key)
        )
        matches = [known for known in labels if pattern.fullmatch(known)]
        return labels[matches[0]] if len(matches) == 1 else None
