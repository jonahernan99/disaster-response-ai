"""A Spanish test set: UNGRD incident reports labelled by hand with HumAID's categories.

HumAID is English. The 2023 and later UNGRD releases carry a free-text comment for each
report (22,541 of them, CC BY-SA 4.0 and CC BY 4.0), written by the departmental and
municipal risk offices and the fire service. They are official incident reports, not
tweets: a model trained on HumAID and scored here faces a change of language *and* of
genre, and every result must say so.

Privacy: the comments name property owners and firefighters and carry identity card and
phone numbers. Their text never enters this repository. The labelling sheet is written
outside it (``data/`` is ignored by git) with long numbers masked, and only event ids and
labels are committed (``annotations/``).

One label per report, as in HumAID. A report often mentions several things (a landslide
that destroyed two houses and injured one person), so the first category in ``PRIORITY``
that applies is chosen, the most urgent for a responder first. ``GUIDE`` says when each
category applies, with the Spanish words that usually signal it.
"""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass

from disasterai.events import Event
from disasterai.nlp.text import duplicate_key

SPANISH_DATASETS = ("rgre-6ak4", "2343-nuqp")


MIN_CHARS, MAX_CHARS = 80, 1200  # shorter says nothing; longer is slow to read and rare


@dataclass
class Report:
    event_id: str
    hazard: str
    year: int
    text: str


def reports(events: list[Event]) -> list[Report]:
    """The Spanish UNGRD reports that have a comment, in table order."""
    return [
        Report(e.event_id, e.hazard, int(e.start_date[:4]), e.description)
        for e in events
        if e.country == "CO" and e.dataset in SPANISH_DATASETS and e.description
    ]


LONG_NUMBER = re.compile(r"\d(?:[ .-]?\d)+")  # digits, at most one separator apart


EMAIL = re.compile(r"\S+@\S+\.\w+")


def mask(text: str) -> str:
    """Identity card, phone and other numbers of seven digits or more become "[número]";
    e-mail addresses become "[correo]". Dates, times and small counts stay.

    A count next to a year ("557 2024") looks like a seven-digit landline and is masked
    too: losing a number now and then is better than leaving a phone in the sheet."""
    text = EMAIL.sub("[correo]", text)

    def number(match: re.Match) -> str:
        digits = sum(c.isdigit() for c in match.group())
        return "[número]" if digits >= 7 else match.group()

    return LONG_NUMBER.sub(number, text)


def allocate(counts: dict[str, int], size: int) -> dict[str, int]:
    """Items per hazard proportional to the square root of its reports (largest remainder),
    so wildfires (more than half the reports) do not crowd out the rest, but stay the
    largest stratum. No hazard gets more items than it has reports."""
    weights = {h: math.sqrt(n) for h, n in counts.items() if n}
    share = {h: size * w / sum(weights.values()) for h, w in weights.items()}
    result = {h: min(int(s), counts[h]) for h, s in share.items()}
    order = sorted(share, key=lambda h: share[h] - int(share[h]), reverse=True)
    while sum(result.values()) < min(size, sum(counts.values())):
        for h in order:
            if result[h] < counts[h] and sum(result.values()) < size:
                result[h] += 1
    return result


def sample(
    candidates: list[Report], size: int = 300, repeats: int = 30, seed: int = 0
) -> list[Report]:
    """``size`` reports stratified by hazard, then ``repeats`` of them again, so one
    annotator's consistency can be measured.

    Reports outside ``MIN_CHARS``-``MAX_CHARS`` and near-copies (same words once links,
    numbers aside, are dropped: offices paste templates) are left out. The repeats are
    drawn from the first half and placed at random in the second half, where they are
    least likely to be remembered.
    """
    rng = random.Random(seed)
    seen, pool = set(), defaultdict(list)
    for report in candidates:
        key = duplicate_key(re.sub(r"\d+", " ", report.text))
        if MIN_CHARS <= len(report.text) <= MAX_CHARS and key not in seen:
            seen.add(key)
            pool[report.hazard].append(report)
    chosen = []
    for hazard, count in sorted(allocate({h: len(r) for h, r in pool.items()}, size).items()):
        chosen.extend(rng.sample(pool[hazard], count))
    rng.shuffle(chosen)
    half = len(chosen) // 2
    second = chosen[half:]
    for report in rng.sample(chosen[:half], min(repeats, half)):
        second.insert(rng.randrange(len(second) + 1), report)
    return chosen[:half] + second
