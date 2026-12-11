from collections import Counter

import pytest

from disasterai import colombia as co
from disasterai.hazards import HazardTable

LOST = chr(0xFFFD)  # what the source files contain where an accented letter was lost

DIVIPOLA_CSV = """\
"cod_dpto","dpto","cod_mpio","nom_mpio","tipo_municipio","longitud","latitud"
"05","ANTIOQUIA","05001","MEDELLÍN","Municipio","-75,581775","6,246631"
"11","BOGOTÁ, D.C.","11001","BOGOTÁ, D.C.","Municipio","-74,107807","4,64829"
"19","CAUCA","19760","SOTARÁ - PAISPAMBA","Municipio","-76,612",""
"20","CESAR","20443","MANAURE BALCÓN DEL CESAR","Municipio","-73,0","10,3"
"44","LA GUAJIRA","44560","MANAURE","Municipio","-72,4","11,7"
"52","NARIÑO","52001","PASTO","Municipio","-77,28","1,21"
"76","VALLE DEL CAUCA","76001","SANTIAGO DE CALI","Municipio","-76,52","3,43"
"""


@pytest.fixture
def gazetteer(tmp_path):
    path = tmp_path / "divipola.csv"
    path.write_text(DIVIPOLA_CSV, encoding="utf-8")
    return co.Gazetteer(co.read_divipola(path))


def row(code, department, municipality, event="INUNDACION", **extra):
    base = {
        "fecha": "2025-03-01T00:00:00.000",
        "departamento": department,
        "municipio": municipality,
        "evento": event,
        "divipola": code,
        "fallecidos": "0",
        "heridos": "1",
        "desaparecidos": "0",
        "personas": "12",
        "familias": "3",
        "viviendas_destruidas": "0",
        "viviendas_averiadas": "2",
    }
    base.update(extra)
    return base


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("5001", ("05", "05001")),
        ("05001", ("05", "05001")),
        ("94,001.00", ("94", "94001")),
        ("68.00", ("68", None)),
        ("5", ("05", None)),
        ("0", (None, None)),
        ("", (None, None)),
        ("No registra", (None, None)),
        ("123456", (None, None)),
    ],
)
def test_parse_code(raw, expected):
    assert co.parse_code(raw) == expected


def test_read_divipola_uses_comma_decimals(gazetteer):
    medellin = gazetteer.municipalities["05001"]
    assert medellin.latitude == pytest.approx(6.246631)
    assert medellin.longitude == pytest.approx(-75.581775)
    assert gazetteer.municipalities["19760"].latitude is None


def test_department_names_with_and_without_accents(gazetteer):
    assert gazetteer.department("NARIÑO") == "52"
    assert gazetteer.department(f"NARI{LOST}O") == "52"
    assert gazetteer.department("SAN ANDRES") == "88"
    assert gazetteer.department("PERU") is None


def test_municipality_part_before_dash(gazetteer):
    assert gazetteer.municipality("19", "SOTARA") == "19760"


def test_bogota_filed_under_cundinamarca_is_found_nationally(gazetteer):
    assert gazetteer.municipality("25", "BOGOTA D.C.") == "11001"


def test_aliases_are_learned_from_rows_whose_code_and_department_agree(gazetteer):
    assert gazetteer.municipality("76", "CALI") is None
    rows = [row("76001", "VALLE DEL CAUCA", "CALI"), row("76001", "VALLE DEL CAUCA", "CALI")]
    assert co.learn_aliases(gazetteer, rows, "divipola") == 1
    assert gazetteer.municipality("76", "CALI") == "76001"


def test_alias_is_not_learned_when_rows_disagree(gazetteer):
    rows = [row("76001", "VALLE DEL CAUCA", "CALI"), row("05001", "ANTIOQUIA", "CALI")]
    rows.append(row("05001", "VALLE DEL CAUCA", "CALI"))  # department disagrees with code
    co.learn_aliases(gazetteer, rows, "divipola")
    assert ("05", "CALI") in gazetteer.aliases  # learned for Antioquia only
    assert gazetteer.aliases[("76", "CALI")] == "76001"


def test_namesake_in_another_department_does_not_block_learning(gazetteer):
    # "MANAURE" alone is a La Guajira municipality; in Cesar it is the short name of
    # MANAURE BALCÓN DEL CESAR. Learning must look inside the department only.
    co.learn_aliases(gazetteer, [row("20443", "CESAR", "MANAURE")], "divipola")
    assert gazetteer.municipality("20", "MANAURE") == "20443"
    assert gazetteer.municipality("44", "MANAURE") == "44560"


def test_locate_prefers_a_valid_code(gazetteer):
    quality = Counter()
    location = co.locate(gazetteer, "11001", "CUNDINAMARCA", "BOGOTA", True, quality)
    assert (location.department, location.municipality, location.method) == (
        "11",
        "11001",
        "code",
    )
    assert quality["department_name_disagrees_with_code"] == 1


def test_locate_falls_back_to_names(gazetteer):
    quality = Counter()
    location = co.locate(gazetteer, "99999", "NARIÑO", "PASTO", True, quality)
    assert (location.municipality, location.method) == ("52001", "name")
    assert quality["code_not_in_divipola"] == 1


def test_locate_ignores_unreliable_codes(gazetteer):
    # The 2025 release has a running sequence where the codes should be.
    location = co.locate(gazetteer, "05001", "NARIÑO", "PASTO", False, Counter())
    assert (location.municipality, location.method) == ("52001", "name")


def test_locate_department_only_and_not_located(gazetteer):
    quality = Counter()
    location = co.locate(gazetteer, "54", "NORTE DE SANTANDER", "DEPARTAMENTO", True, quality)
    assert (location.department, location.municipality, location.method) == (
        "54",
        None,
        "department",
    )
    missing = co.locate(gazetteer, "", "PERU", "LIMA", True, quality)
    assert missing.method == "none"
    assert quality["department_only"] == 1
    assert quality["not_located"] == 1


def test_ungrd_events(gazetteer):
    dataset = co.UNGRD_DATASETS[0]
    rows = [
        row("5001", "ANTIOQUIA", "MEDELLIN", event="INCENDIO DE COBERTURA VEGETAL"),
        row("52001", "NARIÑO", "PASTO", event="METEORITO", personas="n/a"),
    ]
    quality = Counter()
    events = list(co.ungrd_events(rows, dataset, gazetteer, HazardTable.load(), quality))

    first, second = events
    assert first.event_id == "CO-wwkg-r6te-000001"
    assert (first.country, first.start_date) == ("CO", "2025-03-01")
    assert (first.hazard, first.hazard_group) == ("wildfire", "natural")
    assert (first.admin1_name, first.admin2_name) == ("Antioquia", "MEDELLÍN")
    assert first.latitude == pytest.approx(6.246631)
    assert (first.injured, first.people_affected, first.homes_damaged) == (1, 12, 2)

    assert (second.hazard, second.hazard_group) == ("other", "other")
    assert second.people_affected is None
    assert quality["unmapped_hazard:METEORITO"] == 1
    assert quality["bad_count:personas"] == 1
    assert quality["rows"] == 2


def test_dataset_settings():
    ids = [dataset.id for dataset in co.UNGRD_DATASETS]
    assert ids == ["wwkg-r6te", "rgre-6ak4", "2343-nuqp"]
    assert [dataset.codes_reliable for dataset in co.UNGRD_DATASETS] == [True, True, False]
    assert co.dataset_url("abcd-1234", limit=10) == (
        "https://www.datos.gov.co/resource/abcd-1234.csv?$limit=10&$order=:id"
    )
