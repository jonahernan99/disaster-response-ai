import json
import os
import time

import pytest

from disasterai.analytics import report
from disasterai.cli import main


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [
        ([2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2], "Dec-Feb"),
        ([2, 2, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1], "Jan-Mar, Sep"),
        ([1, 1, 1, 1.2, 1, 1, 1, 1, 1, 1, 1, 1], "Apr"),
        ([1] * 12, "none"),
        ([3] * 12, "all year"),
    ],
)
def test_busy_spells(ratio, expected):
    assert report.busy_spells(ratio) == expected


@pytest.mark.parametrize(
    ("p", "expected"), [(0.0, "< 1e-300"), (3.4e-146, "3.4e-146"), (0.0161, "0.016")]
)
def test_fmt_p(p, expected):
    assert report.fmt_p(p) == expected


def test_write_report(tmp_path, synthetic_events, synthetic_oni):
    out = tmp_path / "analytics"
    results = report.write_report(synthetic_events, synthetic_oni, out, "test note")
    text = (out / "README.md").read_text(encoding="utf-8")
    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))

    assert saved["events"] == results["events"] == len(synthetic_events)
    assert "test note" in text
    for heading in ("## 1. Seasonality", "## 2. Regions", "## 3. People", "## 4. El Niño"):
        assert heading in text
    # Numbers in the text come from the results.
    assert f"Cramér's V = {saved['regions']['cramers_v']:.2f}" in text
    assert f"{saved['impacts']['kruskal_h']:,.0f}" in text
    for figure in ("seasonality", "regions", "impacts", "enso"):
        assert f"figures/{figure}.png" in text
        assert (out / "figures" / f"{figure}.png").exists()


def test_cli_analyze(tmp_path, synthetic_events, synthetic_oni, capsys):
    from disasterai.events import write_events

    events = tmp_path / "events.csv"
    write_events(synthetic_events, events)
    oni = tmp_path / "oni.ascii.txt"
    seasons = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")
    lines = [" SEAS  YR   TOTAL   ANOM"]
    lines += [
        f"  {seasons[month - 1]} {year}  26.00  {value:5.2f}"
        for (year, month), value in sorted(synthetic_oni.items())
    ]
    oni.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stamp = time.mktime((2026, 12, 12, 12, 0, 0, 0, 0, -1))
    os.utime(oni, (stamp, stamp))

    out = tmp_path / "report"
    assert main(["analyze", "--events", str(events), "--oni", str(oni), "--out", str(out)]) == 0
    assert f"analysed {len(synthetic_events)} Colombian events" in capsys.readouterr().out
    assert "file downloaded 2026-12-12" in (out / "README.md").read_text(encoding="utf-8")
