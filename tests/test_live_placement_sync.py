from datetime import datetime
import re

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QInputDialog

from mktracker import state_machine as live
from mktracker.detection.match_settings import MatchSettings
from mktracker.live_score_evidence import corroborate_live_boards
from mktracker.match_record import MatchRecord, RaceDisconnect
from mktracker.player_placements import Placement, PlacementRace
from mktracker.team_scoring import local_race_teams
from mktracker.ui.main_window import MainWindow


def wait_for_update(check):
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: loop.quit() if check() else None)
    poll.start(10)
    limit = QTimer()
    limit.setSingleShot(True)
    limit.timeout.connect(loop.quit)
    limit.start(5000)
    if not check():
        loop.exec()
    poll.stop()
    limit.stop()
    assert check()


def test_live_identity_matching_preserves_similar_players_and_substitutes():
    labels = ("pT★", "ptK★", *(f"Racer {rank}" for rank in range(3, 13)))
    colors = tuple((rank, "red" if rank <= 6 else "blue") for rank in range(1, 13))

    def board(number, names):
        return PlacementRace(number, "Course", tuple(Placement(rank, name) for rank, name in enumerate(names, 1)),
                             (), 12, colors)

    reordered = (labels[1], labels[0], *labels[2:])
    substituted = (*labels[:6], "Replacement", *labels[7:])
    races = [board(1, labels), board(2, reordered), board(3, substituted)]
    resolved = corroborate_live_boards(races, {1, 2, 3})
    assert [row.name for row in resolved[1].placements[:2]] == list(reordered[:2])
    assert resolved[2].placements[6].name == "Replacement"


def test_live_identity_matching_revisits_earlier_spelling_with_later_evidence():
    colors = tuple((rank, "red" if rank <= 6 else "blue") for rank in range(1, 13))
    teammates = tuple(Placement(rank, f"Racer {rank}") for rank in range(2, 13))

    def board(number, name, alternatives=()):
        return PlacementRace(number, "Course", (Placement(1, name, alternatives=alternatives), *teammates),
                             (), 12, colors)

    races = [board(1, "p★"), board(2, "aptuK★"), board(3, "opTuK★", ("p★",))]
    assert corroborate_live_boards(races[:2], {1, 2})[1].placements[0].name == "aptuK★"

    merged = corroborate_live_boards(races, {1, 2, 3})[1].placements[0]
    assert (merged.name, merged.original) == ("p★", "aptuK★")


def test_open_live_placements_follow_webhook_scores_and_late_reads(monkeypatch, tmp_path):
    monkeypatch.setattr(live.NameModelReader, "available", lambda: False)
    monkeypatch.setattr(live.NameModelReader, "color_available", lambda: False)
    monkeypatch.setattr(live, "load_api_key", lambda: "")
    monkeypatch.setattr(live, "load_webhook_url", lambda: "capture-only")
    monkeypatch.setattr(live, "load_event_enabled", lambda event: event == live.EVENT_RACE_RESULTS)
    monkeypatch.setattr(live, "_load_track_icon_bytes", lambda _: None)
    monkeypatch.setattr(MainWindow, "_refresh_sources", lambda _: None)
    sent = []
    monkeypatch.setattr(live, "send_message", lambda _url, **payload: (sent.append(payload["embeds"][0]), (True, ""))[1])
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    machine = window._state_machine
    dialog = window._live_placements
    table = dialog.table
    labels = [f"Racer {rank}" for rank in range(1, 13)]
    colors = {rank: "red" if rank <= 6 else "blue" for rank in range(1, 13)}
    directory = tmp_path / "first"

    def prepare(path, tracks):
        machine._match_dir = path
        machine._match_started_at = datetime.now()
        machine._match_settings = MatchSettings("150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")
        machine._races = [live.RaceInfo(track, tuple(labels), expected_players=12) for track in tracks]
        machine._save_match_record()

    def accept(index, *, short=False, seq=None, path=directory, draft=False):
        count = 11 if short else 10 if draft else 12
        rows = list(enumerate(labels[:count], 1))
        evidence = {str(rank): {"team_color": colors[rank]} for rank, _ in rows}
        machine._store_local_keyed_race_results(
            index, machine._match_seq if seq is None else seq, path,
            None if short or draft else local_race_teams(rows, colors, "Two Teams"),
            rows, evidence=evidence, disconnect=RaceDisconnect(labels[-1], "blue") if short else None,
        )

    def names_and_totals():
        return {table.item(row, 0).text(): table.item(row, 1).text() for row in range(table.rowCount())}

    review = window._review_placements
    review.set_session(tmp_path / "review_names.json", "Video Review",
                       [PlacementRace(1, "Video course", (Placement(1, "Video player"),), (), 12)])

    try:
        prepare(directory, ("First", "Second", "Third", "Pending"))
        old_seq = machine._match_seq
        window._show_live_placements()
        assert dialog.isVisible()
        assert set(names_and_totals().values()) == {"—"}

        accept(0, draft=True)
        assert not sent
        accept(1)
        wait_for_update(lambda: len(sent) == 1 and "61 pts" in dialog.score_summary.text())
        assert "1 / 12 races scored" in sent[0]["description"]
        assert all(table.item(row, 2).text() == "—" for row in range(table.rowCount()))
        assert set(names_and_totals()) == set(labels)

        selected = next(row for row in range(table.rowCount()) if table.item(row, 0).text() == labels[0])
        table.setCurrentCell(selected, 0)
        monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("Captain", True))
        dialog.rename.click()
        assert names_and_totals()["Captain"] == "15"
        accept(0)
        wait_for_update(lambda: len(sent) == 2 and names_and_totals()["Captain"] == "30")
        assert sent[1]["fields"][0]["name"].startswith("Race 1 / 12")
        assert "Captain" in sent[1]["fields"][1]["value"]

        accept(2, short=True)
        wait_for_update(lambda: len(sent) == 3 and "183 pts" in dialog.score_summary.text())
        assert sum(map(int, names_and_totals().values())) == 246
        assert names_and_totals()[labels[-1]] == "3"
        last = next(row for row in range(table.rowCount()) if table.item(row, 0).text() == labels[-1])
        assert table.item(last, 4).text() == "12 (DC)"
        assert f"{labels[-1]} (DC)" in sent[2]["fields"][2]["value"]
        assert sorted(map(int, re.findall(r" — (\d+) pts", sent[2]["description"]))) == [63, 183]
        accept(2, short=True)
        assert len(sent) == 3

        machine.reset()
        prepare(tmp_path / "second", ("New match",))
        wait_for_update(lambda: table.columnCount() == 3 and "second" in dialog.context.text())
        assert set(names_and_totals().values()) == {"—"}
        accept(3, seq=old_seq)
        assert len(MatchRecord.load(directory).races[3].placements) == 12
        assert not MatchRecord.load(tmp_path / "second").races[0].placements
        wait_for_update(lambda: not machine._webhook_running)
        assert len(sent) == 3
        assert dialog.score_summary.text() == ""
        assert review.table.item(0, 0).text() == "Video player"
        assert review.table.item(0, 2).text() == "1"
    finally:
        window.close()
        app.processEvents()
