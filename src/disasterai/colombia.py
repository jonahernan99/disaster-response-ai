"""Colombia: UNGRD emergency records and DANE municipality codes (DIVIPOLA).

The UNGRD (Unidad Nacional para la Gestión del Riesgo de Desastres) publishes the
emergencies reported to it on datos.gov.co, one dataset per period, each with its own
columns. This module turns them into :class:`~disasterai.events.Event` records.

Problems found in the published files (checked 2026-12-11) and how they are handled:

* Municipality codes lose their leading zero (``5656`` for ``05656``) or are written as
  numbers (``94,001.00``): they are normalized.
* Some rows carry only a department code (``54``): the event is kept at department level.
* In the 2025 dataset the code column is a running sequence (``20045``, ``20046``, ...), not
  DIVIPOLA codes: municipalities are resolved by name instead.
* Municipality names are often short forms (``CALI`` for ``SANTIAGO DE CALI``): aliases are
  learned from rows of earlier datasets whose code and department agree.
* Bogotá events are sometimes filed under Cundinamarca: the municipality code wins.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from disasterai.events import Event
from disasterai.hazards import REPLACEMENT_CHARACTER, HazardTable, normalize_label

SOCRATA = "https://www.datos.gov.co/resource/{dataset}.csv?$limit={limit}&$order=:id"
DIVIPOLA_DATASET = "gdxc-w37w"
DIVIPOLA_FILE = f"divipola-{DIVIPOLA_DATASET}.csv"

# DANE department codes. Names as published by DANE, accents restored.
DEPARTMENTS = {
    "05": "Antioquia",
    "08": "Atlántico",
    "11": "Bogotá, D.C.",
    "13": "Bolívar",
    "15": "Boyacá",
    "17": "Caldas",
    "18": "Caquetá",
    "19": "Cauca",
    "20": "Cesar",
    "23": "Córdoba",
    "25": "Cundinamarca",
    "27": "Chocó",
    "41": "Huila",
    "44": "La Guajira",
    "47": "Magdalena",
    "50": "Meta",
    "52": "Nariño",
    "54": "Norte de Santander",
    "63": "Quindío",
    "66": "Risaralda",
    "68": "Santander",
    "70": "Sucre",
    "73": "Tolima",
    "76": "Valle del Cauca",
    "81": "Arauca",
    "85": "Casanare",
    "86": "Putumayo",
    "88": "Archipiélago de San Andrés, Providencia y Santa Catalina",
    "91": "Amazonas",
    "94": "Guainía",
    "95": "Guaviare",
    "97": "Vaupés",
    "99": "Vichada",
}
DEPARTMENT_ALIASES = {"SAN ANDRES": "88", "BOGOTA": "11", "BOGOTA D C": "11"}

# Natural regions at department level. This is an approximation: several departments span two
# regions (Cauca, Nariño and Valle del Cauca are both Andean and Pacific; Meta and Caquetá
# reach the Andes), and each is placed in the region where most of its territory lies.
REGION_ORDER = ("Andean", "Caribbean", "Pacific", "Orinoquía", "Amazon", "Insular")
_REGION_MEMBERS = {
    "Andean": ("05", "11", "15", "17", "25", "41", "54", "63", "66", "68", "73"),
    "Caribbean": ("08", "13", "20", "23", "44", "47", "70"),
    "Pacific": ("19", "27", "52", "76"),
    "Orinoquía": ("50", "81", "85", "99"),
    "Amazon": ("18", "86", "91", "94", "95", "97"),
    "Insular": ("88",),
}
NATURAL_REGIONS = {code: region for region, codes in _REGION_MEMBERS.items() for code in codes}

# Colombia's two rainy seasons (April-June and October-November); the other months are the
# drier ones. A national simplification: the Caribbean and the Amazon follow other calendars.
RAINY_MONTHS = frozenset({4, 5, 6, 10, 11})


@dataclass(frozen=True)
class UngrdDataset:
    """One UNGRD release on datos.gov.co and where its columns are."""

    id: str
    period: str
    licence: str
    code_column: str
    columns: dict[str, str]
    description_column: str | None = None
    codes_reliable: bool = True


_COUNTS_2019 = {
    "deaths": "fallecidos",
    "injured": "heridos",
    "missing": "desaparecidos",
    "people_affected": "personas",
    "families_affected": "familias",
    "homes_destroyed": "viviendas_destruidas",
    "homes_damaged": "viviendas_averiadas",
}

UNGRD_DATASETS = (
    UngrdDataset(
        id="wwkg-r6te",
        period="2019-2022",
        licence="CC BY-SA 4.0",
        code_column="divipola",
        columns=_COUNTS_2019,
    ),
    UngrdDataset(
        id="rgre-6ak4",
        period="2023-2024",
        licence="CC BY-SA 4.0",
        code_column="codificaci_n_segun_divipola",
        columns=_COUNTS_2019,
        description_column="comentarios",
    ),
    UngrdDataset(
        id="2343-nuqp",
        period="2025",
        licence="CC BY 4.0",
        code_column="codificaci_n_segun_divipola",
        columns={
            "deaths": "muertos",
            "injured": "heridos",
            "missing": "desapa",
            "people_affected": "personas",
            "families_affected": "familias",
            "homes_destroyed": "viv_destru",
            "homes_damaged": "viv_aver",
        },
        description_column="comentarios",
        codes_reliable=False,
    ),
)


def dataset_url(dataset: str, limit: int = 200_000) -> str:
    return SOCRATA.format(dataset=dataset, limit=limit)


def compact(name: str) -> str:
    """Accent-free, upper-case name with only letters and digits (keeps U+FFFD)."""
    return re.sub(r"[^A-Z0-9" + REPLACEMENT_CHARACTER + "]", "", normalize_label(name))


def parse_code(raw: str) -> tuple[str | None, str | None]:
    """Return ``(department_code, municipality_code)`` from a raw DIVIPOLA value.

    >>> parse_code("5656")
    ('05', '05656')
    >>> parse_code("94,001.00")
    ('94', '94001')
    >>> parse_code("54")
    ('54', None)
    """
    text = (raw or "").replace(",", "").strip()
    try:
        number = int(float(text))
    except ValueError:
        return None, None
    if number <= 0:
        return None, None
    digits = str(number)
    if len(digits) <= 2:
        return digits.zfill(2), None
    if len(digits) <= 5:
        code = digits.zfill(5)
        return code[:2], code
    return None, None


@dataclass(frozen=True)
class Municipality:
    code: str
    name: str
    department_code: str
    latitude: float | None
    longitude: float | None


def _decimal(text: str) -> float | None:
    text = (text or "").strip().replace(",", ".")
    return float(text) if text else None


def read_divipola(path: Path) -> dict[str, Municipality]:
    """Read the DANE municipality table (datos.gov.co ``gdxc-w37w``, comma decimals)."""
    with path.open(encoding="utf-8", newline="") as handle:
        return {
            row["cod_mpio"]: Municipality(
                code=row["cod_mpio"],
                name=row["nom_mpio"],
                department_code=row["cod_dpto"],
                latitude=_decimal(row["latitud"]),
                longitude=_decimal(row["longitud"]),
            )
            for row in csv.DictReader(handle)
        }


def _wildcard_get(table: dict[str, str], key: str) -> str | None:
    if key in table:
        return table[key]
    if REPLACEMENT_CHARACTER not in key:
        return None
    pattern = re.compile(
        "".join("." if ch == REPLACEMENT_CHARACTER else re.escape(ch) for ch in key)
    )
    matches = {value for known, value in table.items() if pattern.fullmatch(known)}
    return matches.pop() if len(matches) == 1 else None


@dataclass
class Gazetteer:
    """Finds DIVIPOLA codes from department and municipality names."""

    municipalities: dict[str, Municipality]
    aliases: dict[tuple[str, str], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._departments = {compact(name): code for code, name in DEPARTMENTS.items()}
        self._departments.update({compact(k): v for k, v in DEPARTMENT_ALIASES.items()})
        self._by_department: dict[str, dict[str, str]] = {}
        national: dict[str, set[str]] = {}
        for code, municipality in self.municipalities.items():
            names = {compact(municipality.name)}
            # "SOTARÁ - PAISPAMBA" is also written "SOTARA".
            names.add(compact(municipality.name.split(" - ")[0]))
            names.add(compact(re.sub(r"\(.*?\)", "", municipality.name)))
            table = self._by_department.setdefault(municipality.department_code, {})
            for name in names:
                table[name] = code
                national.setdefault(name, set()).add(code)
        self._national = {name: codes.pop() for name, codes in national.items() if len(codes) == 1}

    def department(self, name: str) -> str | None:
        return _wildcard_get(self._departments, compact(name))

    def learn(self, department: str, name: str, code: str) -> None:
        self.aliases[(department, compact(name))] = code

    def municipality(self, department: str | None, name: str, national: bool = True) -> str | None:
        key = compact(name)
        if department is not None:
            found = _wildcard_get(self._by_department.get(department, {}), key)
            if found is None:
                found = self.aliases.get((department, key))
            if found is not None:
                return found
        if not national:
            return None
        # Last resort: a name that exists only once in the whole country (e.g. Bogotá
        # filed under Cundinamarca).
        return _wildcard_get(self._national, key)


@dataclass
class Location:
    department: str | None
    municipality: str | None
    method: str


def locate(
    gazetteer: Gazetteer,
    raw_code: str,
    department_name: str,
    municipality_name: str,
    codes_reliable: bool,
    quality: Counter,
) -> Location:
    """Decide the department and municipality of one UNGRD row."""
    department_code, municipality_code = parse_code(raw_code) if codes_reliable else (None, None)
    named_department = gazetteer.department(department_name)
    by_name = gazetteer.municipality(named_department, municipality_name)
    known = gazetteer.municipalities

    if municipality_code in known:
        if named_department not in (None, municipality_code[:2]):
            quality["department_name_disagrees_with_code"] += 1
        return Location(municipality_code[:2], municipality_code, "code")
    if municipality_code is not None:
        quality["code_not_in_divipola"] += 1
    if by_name is not None:
        quality["located_by_name"] += 1
        return Location(by_name[:2], by_name, "name")
    department = department_code or named_department
    if department is not None and department in DEPARTMENTS:
        quality["department_only"] += 1
        # A code that is not a DIVIPOLA municipality (Belén de Bajirá, "000") is not kept.
        return Location(department, None, "department")
    quality["not_located"] += 1
    return Location(None, None, "none")


def _count(text: str | None, column: str, quality: Counter) -> int | None:
    text = (text or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d+", text):
        return int(text)
    quality[f"bad_count:{column}"] += 1
    return None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def learn_aliases(gazetteer: Gazetteer, rows: Iterable[dict[str, str]], code_column: str) -> int:
    """Learn short municipality names from rows whose code and department name agree.

    A name is learned only if every such row gives it the same code.
    """
    seen: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        _, code = parse_code(row.get(code_column, ""))
        department = gazetteer.department(row["departamento"])
        if code in gazetteer.municipalities and department == code[:2]:
            seen.setdefault((department, compact(row["municipio"])), set()).add(code)
    learned = 0
    for (department, name), codes in seen.items():
        # Check the department only: a national match may be a namesake elsewhere
        # (MANAURE in Cesar is not MANAURE in La Guajira).
        if len(codes) == 1 and gazetteer.municipality(department, name, national=False) is None:
            gazetteer.aliases[(department, name)] = codes.pop()
            learned += 1
    return learned


def ungrd_events(
    rows: Iterable[dict[str, str]],
    dataset: UngrdDataset,
    gazetteer: Gazetteer,
    hazards: HazardTable,
    quality: Counter,
) -> Iterator[Event]:
    for index, row in enumerate(rows, start=1):
        quality["rows"] += 1
        location = locate(
            gazetteer,
            row.get(dataset.code_column, ""),
            row["departamento"],
            row["municipio"],
            dataset.codes_reliable,
            quality,
        )
        hazard = hazards.lookup("ungrd", row["evento"])
        if hazard is None:
            quality[f"unmapped_hazard:{normalize_label(row['evento'])}"] += 1
            hazard_name, group = "other", "other"
        else:
            hazard_name, group = hazard.hazard, hazard.group
        municipality = gazetteer.municipalities.get(location.municipality or "")
        description = None
        if dataset.description_column:
            description = (row.get(dataset.description_column) or "").strip() or None
        counts = {
            name: _count(row.get(column), column, quality)
            for name, column in dataset.columns.items()
        }
        yield Event(
            event_id=f"CO-{dataset.id}-{index:06d}",
            country="CO",
            source="ungrd",
            dataset=dataset.id,
            start_date=row["fecha"][:10],
            end_date=None,
            raw_type=" ".join(row["evento"].split()),
            hazard=hazard_name,
            hazard_group=group,
            admin1_code=location.department,
            admin1_name=DEPARTMENTS.get(location.department or ""),
            admin2_code=location.municipality,
            admin2_name=municipality.name if municipality else None,
            place=" ".join(row["municipio"].split()) or None,
            latitude=municipality.latitude if municipality else None,
            longitude=municipality.longitude if municipality else None,
            location_method=location.method,
            description=description,
            **counts,
        )
