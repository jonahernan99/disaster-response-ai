"""HumAID: human-annotated disaster tweets (Alam et al., ICWSM 2021), as published on
Hugging Face by QCRI.

The release keeps the authors' train / validation / test split, without the event of each
tweet, so models can be compared with the paper but not tested on an unseen disaster. The
licence (CC BY-NC-SA 4.0) allows non-commercial use with attribution; the tweets are never
copied into this repository, and reports show only aggregate results.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HUMAID_URL = "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/{split}-00000-of-00001.parquet"
HUMAID_LICENCE = "CC BY-NC-SA 4.0"
SPLITS = ("train", "validation", "test")

LABELS = {
    "caution_and_advice": "caution and advice",
    "displaced_people_and_evacuations": "displaced people and evacuations",
    "infrastructure_and_utility_damage": "infrastructure and utility damage",
    "injured_or_dead_people": "injured or dead people",
    "missing_or_found_people": "missing or found people",
    "not_humanitarian": "not humanitarian",
    "other_relevant_information": "other relevant information",
    "requests_or_urgent_needs": "requests or urgent needs",
    "rescue_volunteering_or_donation_effort": "rescue, volunteering or donations",
    "sympathy_and_support": "sympathy and support",
}


def filename(split: str) -> str:
    return f"humaid-{split}.parquet"


@dataclass
class Split:
    texts: list[str]
    labels: list[str]

    def __len__(self) -> int:
        return len(self.texts)


def read_split(path: Path) -> Split:
    """Tweets and labels of one Parquet file, in file order. Rows without a text or a label
    are dropped (there are none in the published release)."""
    try:
        import duckdb
    except ImportError as error:  # pragma: no cover - depends on the installed extras
        raise RuntimeError(
            'reading HumAID needs DuckDB: pip install "disaster-response-ai[nlp]"'
        ) from error
    with duckdb.connect() as conn:
        rows = conn.execute(
            "select tweet_text, class_label from read_parquet(?) "
            "where tweet_text is not null and class_label is not null",
            [str(path)],
        ).fetchall()
    unknown = sorted({label for _, label in rows} - set(LABELS))
    if unknown:
        raise ValueError(f"{path.name}: labels not in HumAID's ten categories: {unknown}")
    return Split([text for text, _ in rows], [label for _, label in rows])


def read_humaid(raw_dir: Path) -> dict[str, Split]:
    return {split: read_split(raw_dir / filename(split)) for split in SPLITS}
