"""The Spanish test set: sampling UNGRD reports, the labelling sheet and its checks.

Report texts here are made up; real ones never enter the repository.
"""

from pathlib import Path

import pytest

from disasterai.events import Event
from disasterai.nlp import spanish
from disasterai.nlp.humaid import LABELS

ROOT = Path(__file__).resolve().parents[1]
FILLER = "en la vereda se presentó el evento y fue atendido por el consejo municipal de gestión"


def event(number, hazard="flood", text=None, dataset="rgre-6ak4", country="CO", **counts):
    return Event(
        event_id=f"CO-{dataset}-{number:06d}",
        country=country,
        source="UNGRD",
        dataset=dataset,
        start_date="2024-05-01",
        end_date=None,
        raw_type=hazard,
        hazard=hazard,
        hazard_group="hydrological",
        description=f"{text or FILLER} informe {spanish_words(number)}",
        **counts,
    )


def spanish_words(number):  # distinct words per report, so none is a near-copy
    names = ["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "cero"]
    return " ".join(names[int(d)] for d in str(number))


def test_reports_keep_spanish_ungrd_comments_only():
    events = [
        event(1),
        event(2, dataset="2343-nuqp"),
        event(3, dataset="wwkg-r6te"),  # 2019-2022: no comments
        event(4, country="CA"),
    ]
    events.append(Event(**{**events[0].__dict__, "event_id": "CO-x", "description": None}))
    assert [r.event_id for r in spanish.reports(events)] == [events[0].event_id, events[1].event_id]


def test_mask_hides_identity_and_phone_numbers_but_keeps_dates_and_counts():
    text = (
        "PROPIETARIO: C.C. NO. 4.925.846 CELULAR: 310 786 3717 CORREO pepe@correo.com "
        "FECHA 31/07/2023 HORA 17:54 AFECTACIÓN: 12 HECTÁREAS, 1507 PALOS - 557"
    )
    assert spanish.mask(text) == (
        "PROPIETARIO: C.C. NO. [número] CELULAR: [número] CORREO [correo] "
        "FECHA 31/07/2023 HORA 17:54 AFECTACIÓN: 12 HECTÁREAS, 1507 PALOS - 557"
    )
    # a count next to a year reads like a seven-digit landline: privacy wins
    assert spanish.mask("CASA 557 2024 - 617") == "CASA [número] - 617"


def test_allocate_by_square_root_and_never_beyond_the_reports():
    assert spanish.allocate({"wildfire": 900, "flood": 100, "storm": 0}, 40) == {
        "wildfire": 30,
        "flood": 10,
    }
    # flood's remainder is the largest, but it has only one report
    assert spanish.allocate({"wildfire": 100, "flood": 1}, 20) == {"wildfire": 19, "flood": 1}
    assert spanish.allocate({"wildfire": 3, "flood": 2}, 40) == {"wildfire": 3, "flood": 2}


def test_sample_stratifies_skips_copies_and_hides_repeats_in_the_second_half():
    events = [event(n, "wildfire") for n in range(400)] + [
        event(n, "flood") for n in range(400, 500)
    ]
    events.append(event(999, text="corto"))  # under MIN_CHARS once the filler is gone
    events[-1].description = "corto"
    copy = event(1, "wildfire")  # the same words as report 1 with other numbers
    copy.event_id, copy.description = "CO-copy", events[1].description + " 12 hectáreas 2024"
    events[1].description += " 3 hectáreas 2023"
    reports = spanish.reports(events + [copy])

    items = spanish.sample(reports, size=60, repeats=10, seed=1)
    ids = [r.event_id for r in items]
    assert len(items) == 70 and len(set(ids)) == 60
    assert "CO-rgre-6ak4-000999" not in ids
    assert not {"CO-copy", "CO-rgre-6ak4-000001"} <= set(ids)
    first, second = ids[:30], ids[30:]
    repeated = {i for i in ids if ids.count(i) == 2}
    assert len(repeated) == 10 and repeated <= set(first) and repeated <= set(second)
    hazards = [r.hazard for r in {r.event_id: r for r in items}.values()]
    assert hazards.count("wildfire") == 40 and hazards.count("flood") == 20  # sqrt(400):sqrt(100)
    assert spanish.sample(reports, size=60, repeats=10, seed=1) == items


def label_sheet(path, labels):
    """Fill the label column as Excel would, from item number to the shown name."""
    from openpyxl import load_workbook

    book = load_workbook(path)
    for number, label in labels.items():
        book["label"].cell(row=number + 1, column=4, value=label)
    book.save(path)


def test_sheet_round_trip(tmp_path):
    from openpyxl import load_workbook

    reports = [
        spanish.Report(f"CO-{n}", "flood", 2024, f"inundación en el barrio {n}, celular 3107863717")
        for n in range(1, 5)
    ] + [spanish.Report("CO-1", "flood", 2024, "inundación en el barrio 1, celular 3107863717")]
    path = tmp_path / "sheet.xlsx"
    spanish.write_sheet(reports, path)

    book = load_workbook(path)
    assert book["label"]["C2"].value == "inundación en el barrio 1, celular [número]"
    assert book["key"].sheet_state == "hidden" and book["choices"].sheet_state == "hidden"
    assert [c.value for c in book["choices"]["A"]] == spanish.choices()
    assert str(book["label"].data_validations.dataValidation[0].sqref) == "D2:D6"
    assert [row[0] for row in book["guide"].iter_rows(min_row=4, values_only=True)] == [
        LABELS[code] for code in spanish.PRIORITY
    ]

    label_sheet(path, {1: LABELS["injured_or_dead_people"], 2: spanish.SKIP, 5: "not humanitarian"})
    items = spanish.read_sheet(path)
    assert [(i.number, i.event_id, i.label) for i in items] == [
        (1, "CO-1", "injured_or_dead_people"),
        (2, "CO-2", spanish.SKIP),
        (3, "CO-3", None),
        (4, "CO-4", None),
        (5, "CO-1", "not_humanitarian"),
    ]
    assert spanish.first_labels(items) == {"CO-1": "injured_or_dead_people"}

    label_sheet(path, {3: "flooding"})
    with pytest.raises(ValueError, match="item 3: 'flooding'"):
        spanish.read_sheet(path)


def test_kappa_and_repeats():
    from sklearn.metrics import cohen_kappa_score

    first = ["a", "a", "b", "b", "c", "a", "b", "c"]
    second = ["a", "b", "b", "b", "c", "a", "a", "c"]
    assert spanish.cohen_kappa(first, second) == pytest.approx(cohen_kappa_score(first, second))
    assert spanish.cohen_kappa(["a", "a"], ["a", "a"]) == 1.0

    item = spanish.Item
    items = [
        item(1, "e1", "flood", "caution_and_advice"),
        item(2, "e2", "flood", "not_humanitarian"),
        item(3, "e3", "flood", spanish.SKIP),
        item(4, "e1", "flood", "caution_and_advice"),
        item(5, "e2", "flood", "other_relevant_information"),
        item(6, "e3", "flood", "not_humanitarian"),  # first was skipped: not a pair
    ]
    result = spanish.repeats(items)
    assert result["pairs"] == 2 and result["agreement"] == 0.5
    assert spanish.repeats(items[:3]) == {"pairs": 0, "agreement": None, "kappa": None}


def test_disagreements_point_to_more_urgent_recorded_counts():
    events = {
        "e1": event(1, deaths=2, homes_damaged=3),
        "e2": event(2, homes_damaged=0, injured=0),  # zeros say nothing
        "e3": event(3, injured=1),
        "e4": event(4, homes_destroyed=1),
    }
    for key, value in events.items():
        value.event_id = key
    item = spanish.Item
    items = [
        item(1, "e1", "flood", "infrastructure_and_utility_damage"),  # deaths outrank it
        item(2, "e2", "flood", "other_relevant_information"),
        item(3, "e3", "flood", "injured_or_dead_people"),
        item(4, "e4", "flood", "missing_or_found_people"),  # more urgent than the counts
        item(5, "e1", "flood", "other_relevant_information"),  # repeat: judged once
    ]
    assert spanish.disagreements(items, events) == [
        {"item": 1, "label": "infrastructure_and_utility_damage", "counts": {"deaths": 2}}
    ]


def test_labels_file_round_trip(tmp_path):
    path = tmp_path / "labels.csv"
    spanish.write_labels({"CO-2": "caution_and_advice", "CO-1": "not_humanitarian"}, path)
    assert path.read_text(encoding="utf-8").splitlines() == [
        "event_id,label",
        "CO-1,not_humanitarian",
        "CO-2,caution_and_advice",
    ]
    assert spanish.read_labels(path) == {"CO-1": "not_humanitarian", "CO-2": "caution_and_advice"}
    path.write_text("event_id,label\nCO-1,flooding\n", encoding="utf-8")
    with pytest.raises(ValueError, match="flooding"):
        spanish.read_labels(path)


def test_committed_guide_is_the_generated_one():
    committed = (ROOT / "annotations" / "README.md").read_text(encoding="utf-8")
    assert committed == spanish.guide_markdown()
    assert tuple(spanish.GUIDE) == spanish.PRIORITY and set(spanish.GUIDE) == set(LABELS)


def test_cli_sheet_and_check(tmp_path, capsys):
    from disasterai.cli import main
    from disasterai.events import write_events

    events_csv = tmp_path / "events.csv"
    write_events([event(n, deaths=1 if n == 7 else None) for n in range(40)], events_csv)
    sheet = tmp_path / "sheet.xlsx"
    common = ["--events", str(events_csv)]
    command = ["spanish", "sheet", *common, "--out", str(sheet), "--size", "20", "--repeats", "4"]
    assert main(command) == 0
    assert "24 items (4 repeats) from 40 Spanish reports" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--force"):
        main(command)

    items = spanish.read_sheet(sheet)
    label_sheet(sheet, {i.number: "other relevant information" for i in items})
    labels = tmp_path / "labels.csv"
    assert main(["spanish", "check", *common, "--sheet", str(sheet), "--labels", str(labels)]) == 0
    out = capsys.readouterr().out
    assert "labelled 24 of 24 items (0 skipped)" in out
    assert "repeats: 4 pairs, 100% the same, Cohen's kappa 1.00" in out
    if "CO-rgre-6ak4-000007" in {i.event_id for i in items}:
        assert "but the source records deaths 1" in out
    assert len(spanish.read_labels(labels)) == 20
