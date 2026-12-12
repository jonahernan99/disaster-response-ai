from disasterai.analytics import figures
from disasterai.analytics import questions as q


def test_all_figures_are_written(tmp_path, synthetic_events, synthetic_oni):
    results = q.run_all(synthetic_events, synthetic_oni)
    paths = figures.all_figures(results, tmp_path / "figures")
    assert set(paths) == {"seasonality", "regions", "impacts", "enso"}
    for path in paths.values():
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
