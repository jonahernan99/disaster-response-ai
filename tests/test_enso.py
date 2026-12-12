from disasterai import enso

SAMPLE = """\
 SEAS  YR   TOTAL   ANOM
  NDJ 2022  25.80  -0.80
  DJF 2023  25.90  -0.70
  JFM 2023  26.40  -0.40
  ASO 2025  26.33  -0.43
  NDJ 2025  25.96  -0.60
"""


def test_parse_oni_uses_the_centre_month():
    oni = enso.parse_oni(SAMPLE.splitlines())
    assert oni == {
        (2022, 12): -0.80,
        (2023, 1): -0.70,
        (2023, 2): -0.40,
        (2025, 9): -0.43,
        (2025, 12): -0.60,
    }


def series(start_year, values):
    months = {}
    year, month = start_year, 1
    for value in values:
        months[(year, month)] = value
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def test_five_season_rule():
    # 5 seasons at or above +0.5 make an El Niño; 4 at or below -0.5 are not a La Niña.
    oni = series(2020, [0.0, 0.5, 0.9, 1.2, 0.8, 0.5, 0.3, -0.6, -0.9, -1.0, -0.7, 0.0])
    labels = [enso.phases(oni)[month] for month in sorted(oni)]
    assert labels == (["neutral"] + ["el_nino"] * 5 + ["neutral"] + ["neutral"] * 4 + ["neutral"])


def test_run_across_the_new_year():
    oni = series(2020, [0.0] * 9 + [-0.5, -0.8, -1.0]) | series(2021, [-1.1, -0.9, 0.2])
    result = enso.phases(oni)
    assert [result[(2020, m)] for m in (10, 11, 12)] == ["la_nina"] * 3
    assert [result[(2021, m)] for m in (1, 2, 3)] == ["la_nina", "la_nina", "neutral"]


def test_a_gap_breaks_a_run():
    oni = series(2020, [1.0, 1.0, 1.0]) | {(2020, 5): 1.0, (2020, 6): 1.0}
    assert set(enso.phases(oni).values()) == {"neutral"}


def test_a_run_at_the_end_of_the_series_counts():
    oni = series(2020, [0.0, 0.0, 0.7, 0.8, 0.9, 1.0, 1.1])
    assert enso.phases(oni)[(2020, 7)] == "el_nino"
