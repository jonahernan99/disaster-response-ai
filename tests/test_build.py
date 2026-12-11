import json

import pytest

from disasterai import sources
from disasterai.build import build
from disasterai.cli import main
from disasterai.events import read_events


def test_build_combines_both_countries(raw_dir, tmp_path):
    out = tmp_path / "processed"
    report = build(raw_dir, out)

    events = read_events(out / "events.csv")
    assert report["events"] == len(events) == 6
    assert [event.start_date for event in events] == sorted(event.start_date for event in events)

    by_id = {event.event_id: event for event in events}
    # Learned from the 2019 row (code 76001 + "CALI"), used for the 2025 row without codes.
    assert by_id["CO-2343-nuqp-000001"].admin2_code == "76001"
    assert by_id["CO-2343-nuqp-000001"].location_method == "name"
    assert by_id["CO-2343-nuqp-000002"].location_method == "department"
    assert by_id["CO-2343-nuqp-000002"].description == "Sequía en todo el departamento."
    # Bogotá filed under Cundinamarca: the code wins.
    assert by_id["CO-rgre-6ak4-000001"].admin1_code == "11"
    assert by_id["CA-cdd-7"].hazard == "flood"

    countries = report["countries"]
    assert countries["CO"]["events"] == 5
    assert countries["CO"]["hazards"]["wildfire"] == 2
    assert countries["CA"]["first_date"] == "2013-06-19"
    assert report["quality"]["CO"]["aliases_learned"] == 1
    assert report["quality"]["CO"]["department_name_disagrees_with_code"] == 1

    saved = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    assert saved == report


def test_cli_build(raw_dir, tmp_path, capsys):
    out = tmp_path / "processed"
    assert main(["build", "--raw", str(raw_dir), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "wrote 6 events" in printed
    assert "CO: 5 events, 2019-05-02 to 2025-03-02" in printed


def test_cli_sources_lists_every_file_with_its_licence(capsys):
    assert main(["sources"]) == 0
    printed = capsys.readouterr().out
    for source in sources.raw_sources():
        assert source.filename in printed
        assert source.licence in printed


def test_download_skips_existing_files_unless_forced(tmp_path, monkeypatch):
    fetched = []

    def fake_fetch(url, destination):
        fetched.append(destination.name)
        destination.write_bytes(b"data")
        return 4

    monkeypatch.setattr(sources, "fetch", fake_fetch)
    names = [source.filename for source in sources.raw_sources()]

    sources.download(tmp_path, log=lambda message: None)
    assert fetched == names
    sources.download(tmp_path, log=lambda message: None)
    assert fetched == names  # nothing new
    sources.download(tmp_path, force=True, log=lambda message: None)
    assert fetched == names * 2


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_retries_then_writes_atomically(tmp_path, monkeypatch):
    calls = []

    def flaky_urlopen(request, timeout):
        calls.append(request.get_header("User-agent"))
        if len(calls) < 2:
            raise OSError("connection reset")
        return FakeResponse(b"hello")

    monkeypatch.setattr(sources.urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    destination = tmp_path / "file.csv"
    assert sources.fetch("https://example.org/file.csv", destination) == 5
    assert destination.read_bytes() == b"hello"
    assert not (tmp_path / "file.csv.part").exists()
    assert calls == [sources.USER_AGENT] * 2


def test_fetch_gives_up_after_the_last_retry(tmp_path, monkeypatch):
    def broken_urlopen(request, timeout):
        raise OSError("offline")

    monkeypatch.setattr(sources.urllib.request, "urlopen", broken_urlopen)
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    with pytest.raises(OSError, match="offline"):
        sources.fetch("https://example.org/x", tmp_path / "x", retries=2)
    assert not (tmp_path / "x").exists()
