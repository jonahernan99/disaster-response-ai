import pytest

from disasterai.hazards import GROUPS, HAZARDS, Hazard, HazardTable, normalize_label


@pytest.fixture(scope="module")
def table():
    return HazardTable.load()


def test_normalize_label_removes_accents_and_extra_spaces():
    assert normalize_label("  Inundación \n") == "INUNDACION"
    assert normalize_label("ACCIDENTE  TRANSPORTE   AÉREO") == "ACCIDENTE TRANSPORTE AEREO"


def test_both_wildfire_labels_map_to_the_same_hazard(table):
    # UNGRD renamed wildfires in 2023; both names must count as the same hazard.
    old = table.lookup("ungrd", "INCENDIO DE COBERTURA VEGETAL")
    new = table.lookup("ungrd", "INCENDIO FORESTAL")
    assert old == new == Hazard("wildfire", "natural")


def test_accented_label_matches(table):
    assert table.lookup("ungrd", "Inundación") == Hazard("flood", "natural")


def test_replacement_character_matches_one_letter(table):
    assert table.lookup("ungrd", "INUNDACI\ufffdN") == Hazard("flood", "natural")
    assert table.lookup("ungrd", "ACCIDENTE A\ufffdREO") == Hazard(
        "transport_accident", "technological"
    )
    assert table.lookup("ungrd", "AGLOMERACI\ufffdN DE P\ufffdBLICO") == Hazard("other", "other")


def test_replacement_character_does_not_match_a_different_length(table):
    assert table.lookup("ungrd", "INUNDAC\ufffdN") is None


def test_unknown_label_returns_none(table):
    assert table.lookup("ungrd", "METEORITO") is None
    assert table.lookup("cdd", "FL") == Hazard("flood", "natural")
    assert table.lookup("unknown-source", "FL") is None


def test_every_row_uses_known_values(table):
    for source in ("ungrd", "cdd"):
        for hazard in table.labels(source).values():
            assert hazard.hazard in HAZARDS
            assert hazard.group in GROUPS


def test_rejects_unknown_hazard_and_duplicates():
    with pytest.raises(ValueError, match="unknown hazard"):
        HazardTable([{"source": "s", "label": "x", "hazard": "meteor", "group": "natural"}])
    with pytest.raises(ValueError, match="unknown group"):
        HazardTable([{"source": "s", "label": "x", "hazard": "flood", "group": "weather"}])
    row = {"source": "s", "label": "Inundación", "hazard": "flood", "group": "natural"}
    with pytest.raises(ValueError, match="duplicate"):
        HazardTable([row, {**row, "label": "INUNDACION"}])


def test_rejects_a_hazard_in_two_groups():
    rows = [
        {"source": "s", "label": "a", "hazard": "other", "group": "other"},
        {"source": "s", "label": "b", "hazard": "other", "group": "natural"},
    ]
    with pytest.raises(ValueError, match="two groups"):
        HazardTable(rows)
