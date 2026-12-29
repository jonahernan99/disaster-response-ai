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

import csv
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from disasterai.events import Event
from disasterai.nlp.humaid import LABELS
from disasterai.nlp.text import duplicate_key

SPANISH_DATASETS = ("rgre-6ak4", "2343-nuqp")
MIN_CHARS, MAX_CHARS = 80, 1200  # shorter says nothing; longer is slow to read and rare
SKIP = "skip: cannot tell"

PRIORITY = (
    "missing_or_found_people",
    "injured_or_dead_people",
    "displaced_people_and_evacuations",
    "requests_or_urgent_needs",
    "infrastructure_and_utility_damage",
    "rescue_volunteering_or_donation_effort",
    "caution_and_advice",
    "sympathy_and_support",
    "other_relevant_information",
    "not_humanitarian",
)

GUIDE = {
    "missing_or_found_people": (
        "Someone is missing, trapped or buried, or a missing person was found (alive or dead).",
        "desaparecido, sepultado, atrapado, búsqueda de persona, hallado",
    ),
    "injured_or_dead_people": (
        "People were injured or died (not animals).",
        "herido, lesionado, muerto, fallecido, víctima mortal, deceso",
    ),
    "displaced_people_and_evacuations": (
        "People left or were moved from their homes: evacuation, shelter, relocation.",
        "evacuación, evacuadas, albergue, damnificados sin vivienda, reubicación",
    ),
    "requests_or_urgent_needs": (
        "The report asks for help or names an unmet need: food, water, shelter, machinery, "
        "money, a declaration of public calamity to get resources.",
        "se requiere, se solicita, necesidad, apoyo urgente, calamidad pública",
    ),
    "infrastructure_and_utility_damage": (
        "Damage to homes, buildings, roads, bridges, schools, power, water or gas networks "
        "(also blocked roads). Burned vegetation or crops alone is not infrastructure.",
        "vivienda averiada/destruida, destechamiento, vía bloqueada, puente, acueducto",
    ),
    "rescue_volunteering_or_donation_effort": (
        "A rescue, or help delivered: aid kits, food, water tankers, donations, volunteers. "
        "Routine attendance alone ('atendido por bomberos') is not enough.",
        "rescate, entrega de ayudas humanitarias, kits, mercados, carrotanque, donación",
    ),
    "caution_and_advice": (
        "A warning, alert or safety advice: risk of more slides, river levels, recommendations.",
        "alerta, recomendación, monitoreo, riesgo de, se recomienda",
    ),
    "sympathy_and_support": (
        "Condolences, prayers or messages of support.",
        "condolencias, solidaridad, acompañamiento",
    ),
    "other_relevant_information": (
        "About the event but none of the above: it happened, an area burned, it was attended, "
        "it is under control, cause or status.",
        "hectáreas afectadas, liquidado, controlado, atendido, sin afectación",
    ),
    "not_humanitarian": (
        "Not about an emergency: a test entry, an administrative note, an unrelated text.",
        "",
    ),
}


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


@dataclass
class Item:
    number: int
    event_id: str
    hazard: str
    label: str | None  # a HumAID code, SKIP, or None while unlabelled


def choices() -> list[str]:
    """The labels offered in the sheet, in ``PRIORITY`` order, then ``SKIP``."""
    return [LABELS[code] for code in PRIORITY] + [SKIP]


def write_sheet(items: list[Report], path: Path) -> None:
    """An Excel workbook to label: one row per item with a drop-down of the categories,
    the guide on a second sheet, the event ids on a hidden third one (so repeats are not
    recognisable by their id)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    book = Workbook()
    sheet = book.active
    sheet.title = "label"
    sheet.append(["item", "hazard", "report (numbers masked)", "label", "note"])
    for number, report in enumerate(items, start=1):
        sheet.append([number, report.hazard.replace("_", " "), mask(report.text), None, None])
    for column, width in zip("ABCDE", (6, 16, 100, 34, 30), strict=True):
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2):
        row[2].alignment = Alignment(wrap_text=True, vertical="top")
        for cell in (row[0], row[1], row[3], row[4]):
            cell.alignment = Alignment(vertical="top")
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.freeze_panes = "A2"

    lists = book.create_sheet("choices")
    for value in choices():
        lists.append([value])
    lists.sheet_state = "hidden"
    menu = DataValidation(
        type="list",
        formula1=f"=choices!$A$1:$A${len(choices())}",
        showErrorMessage=True,
        errorTitle="Unknown label",
        error="Pick a label from the list.",
    )
    sheet.add_data_validation(menu)
    menu.add(f"D2:D{len(items) + 1}")

    guide = book.create_sheet("guide")
    for line in guide_rows():
        guide.append(line)
    guide.column_dimensions["A"].width = 34
    guide.column_dimensions["B"].width = 90
    guide.column_dimensions["C"].width = 60
    for row in guide.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    guide["A1"].font = Font(bold=True)

    key = book.create_sheet("key")
    key.append(["item", "event_id"])
    for number, report in enumerate(items, start=1):
        key.append([number, report.event_id])
    key.sheet_state = "hidden"

    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def guide_rows() -> list[list[str]]:
    rows = [
        [
            "How to label",
            "Pick the FIRST category, top to bottom, that the report supports. "
            "Use only what the text says (not the hazard column alone). If the text is "
            "unreadable or you cannot decide, pick 'skip: cannot tell' and add a note.",
        ],
        [],
        ["category", "when", "Spanish words that often signal it"],
    ]
    rows += [[LABELS[code], *GUIDE[code]] for code in PRIORITY]
    return rows


def guide_markdown() -> str:
    """The labelling guide as Markdown, committed as annotations/README.md."""
    lines = [
        "# Spanish test set: labelling guide",
        "",
        "Labels for UNGRD incident reports (Colombia, 2023 onwards), with HumAID's ten "
        "humanitarian categories, so models trained on English tweets can be scored on "
        "Spanish reports. The report texts are not in this repository (they name people and "
        "carry identity card and phone numbers): `ungrd-spanish.csv` holds only event ids "
        "and labels; `disasterai spanish sheet` rebuilds the texts from the UNGRD data.",
        "",
        "Pick the **first** category, top to bottom, that the report supports. Use only what "
        "the text says (not the hazard column alone); when the text is unreadable or "
        f"undecidable, use *{SKIP}* and leave a note.",
        "",
        "| # | Category | When | Spanish words that often signal it |",
        "|---:|---|---|---|",
    ]
    for rank, code in enumerate(PRIORITY, start=1):
        when, cues = GUIDE[code]
        lines.append(f"| {rank} | {LABELS[code]} | {when} | {cues or '-'} |")
    lines += [
        "",
        "## How the reports were chosen",
        "",
        "- From the 22,541 UNGRD reports of 2023 onwards that carry a comment (datasets "
        "`rgre-6ak4`, CC BY-SA 4.0, and `2343-nuqp`, CC BY 4.0, on datos.gov.co).",
        f"- Comments of {MIN_CHARS}-{MAX_CHARS} characters; near-copies (the same words once "
        "numbers and links are set aside: offices paste templates) kept once.",
        "- 300 reports stratified by hazard, each hazard's share proportional to the square "
        "root of its reports: wildfires, over half of all reports, are about 30% of the "
        "sample. Category shares in the sample are therefore not those of all reports.",
        "- 30 of the first 150 reports appear again among the last 180, so the annotator's "
        "consistency is measured (Cohen's kappa). The first label of a repeated report is "
        "the one kept.",
        "- In the sheet, numbers of seven digits or more (identity cards, phones) and e-mail "
        "addresses are masked.",
        "",
        "## What this set can and cannot show",
        "",
        "These are official incident reports, not tweets: a model trained on HumAID and "
        "scored here faces a change of language and of genre at once, and a low score does "
        "not say which of the two caused it. Some categories will be rare or absent (UNGRD "
        "reports seldom carry condolences or requests in the comment); per-category scores "
        "are reported with their support. `disasterai spanish check` lists labelled reports "
        "whose recorded counts (deaths, injured, missing, evacuated, homes) point to a more "
        "urgent category than their label, for a second look.",
        "",
        "The labels in `ungrd-spanish.csv` are released under CC BY-SA 4.0, like the "
        "reports they describe.",
        "",
    ]
    return "\n".join(lines)


def read_sheet(path: Path) -> list[Item]:
    """Every item of a labelling sheet, with its label code (None while unlabelled).
    Raises ``ValueError`` naming the items whose label is not one of ``choices``."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    ids = {n: e for n, e in book["key"].iter_rows(min_row=2, values_only=True)}
    codes = {name: code for code, name in LABELS.items()} | {SKIP: SKIP}
    items, unknown = [], []
    for number, hazard, _text, label, *_ in book["label"].iter_rows(min_row=2, values_only=True):
        if number is None:  # rows Excel keeps after the last item
            continue
        label = (label or "").strip() or None
        if label is not None and label not in codes:
            unknown.append(f"item {number}: {label!r}")
        items.append(Item(number, ids[number], hazard, codes.get(label)))
    book.close()
    if unknown:
        raise ValueError("labels not in the list: " + "; ".join(unknown))
    return items


def cohen_kappa(first: list[str], second: list[str]) -> float:
    """Agreement beyond chance between two labellings of the same items."""
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    a, b = Counter(first), Counter(second)
    expected = sum(a[k] * b[k] for k in a) / n**2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def repeats(items: list[Item]) -> dict:
    """How often the two labels of a repeated report agree (both labelled, neither skipped)."""
    by_event = defaultdict(list)
    for item in items:
        by_event[item.event_id].append(item.label)
    pairs = [
        (labels[0], labels[1])
        for labels in by_event.values()
        if len(labels) == 2 and all(x not in (None, SKIP) for x in labels)
    ]
    if not pairs:
        return {"pairs": 0, "agreement": None, "kappa": None}
    first, second = zip(*pairs, strict=True)
    return {
        "pairs": len(pairs),
        "agreement": sum(a == b for a, b in pairs) / len(pairs),
        "kappa": cohen_kappa(list(first), list(second)),
    }


# A count the source reports that the label should outrank, if the text agrees with it.
SIGNALS = {
    "missing_or_found_people": ("missing",),
    "injured_or_dead_people": ("deaths", "injured"),
    "displaced_people_and_evacuations": ("evacuated",),
    "infrastructure_and_utility_damage": ("homes_destroyed", "homes_damaged"),
}


def disagreements(items: list[Item], events: dict[str, Event]) -> list[dict]:
    """Labelled reports whose structured counts point to a more urgent category than their
    label: e.g. two deaths recorded but labelled infrastructure damage.

    Not errors: the comment may not mention what the counts record, and a UNGRD zero may
    mean "not recorded". They are the reports worth a second look.
    """
    rank = {code: i for i, code in enumerate(PRIORITY)}
    found, done = [], set()
    for item in items:
        if item.label in (None, SKIP) or item.event_id in done:
            continue
        done.add(item.event_id)
        event = events[item.event_id]
        for code, fields in SIGNALS.items():
            counts = {f: getattr(event, f) for f in fields if (getattr(event, f) or 0) > 0}
            if counts and rank[code] < rank[item.label]:
                found.append({"item": item.number, "label": item.label, "counts": counts})
                break
    return found


def first_labels(items: list[Item]) -> dict[str, str]:
    """Event id to label, keeping the first label of a repeated report; unlabelled and
    skipped items left out."""
    labels: dict[str, str] = {}
    for item in items:
        if item.label not in (None, SKIP):
            labels.setdefault(item.event_id, item.label)
    return labels


def write_labels(labels: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["event_id", "label"])
        writer.writerows(sorted(labels.items()))


def read_labels(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        labels = {row["event_id"]: row["label"] for row in csv.DictReader(handle)}
    unknown = sorted(set(labels.values()) - set(LABELS))
    if unknown:
        raise ValueError(f"unknown labels in {path}: {', '.join(unknown)}")
    return labels
