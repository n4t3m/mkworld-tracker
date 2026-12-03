"""Exercise the automatic live scoreboard path through saved match history."""

from copy import deepcopy
from collections import Counter
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

import mktracker.state_machine as live
from mktracker.detection import team_results
from mktracker.detection.match_settings import MatchSettings
from mktracker.match_record import MatchRecord
from mktracker.team_scoring import recorded_team_totals, race_team_scores


def test_repeated_race_colors_survive_roster_spelling_normalization():
    votes = SimpleNamespace(
        placements=lambda: [(1, "Vy² Ruru"), (2, "TC JDC")],
        evidence=lambda **_: {
            "1": {"frames": 3, "spelling_frames": 0, "agreement": 1},
            "2": {"frames": 3, "spelling_frames": 3, "agreement": 1},
        },
    )
    evidence = live.GameStateMachine._result_evidence(
        votes, {1: Counter(red=3), 2: Counter(red=1, blue=2)},
    )
    assert evidence["1"]["team_color"] == "red"
    assert "team_color" not in evidence["2"]


def test_previous_team_roster_requires_current_color_agreement():
    previous = {f"Player {rank}": "red" if rank <= 6 else "blue" for rank in range(1, 13)}
    placements = [(rank, f"Player {rank}") for rank in range(1, 13)]
    placements[0] = (1, "Player 1♪")
    resolve = live.GameStateMachine._teams_from_same_roster
    teams = resolve(placements, {1: "red", 12: "blue"}, "Two Teams", previous)["teams"]
    assert [(team["color"], len(team["players"])) for team in teams] == [("red", 6), ("blue", 6)]
    assert resolve(placements, {1: "blue", 12: "red"}, "Two Teams", previous) is None
    placements[0] = (1, "Player 1x")
    assert resolve(placements, {1: "red", 12: "blue"}, "Two Teams", previous)
    assert resolve(placements, {2: "red", 12: "blue"}, "Two Teams", previous) is None
    placements[0] = (1, "Substitute")
    assert resolve(placements, {1: "red", 12: "blue"}, "Two Teams", previous) is None


def test_live_missing_rank_needs_two_distinct_reads_of_the_same_board(monkeypatch):
    rows = [(rank, f"Player {rank}") for rank in range(1, 13)]
    placements = [row for row in rows if row[0] != 3]
    evidence = {str(rank): {"status": "confirmed"} for rank, _ in placements}
    colors = {rank: "red" if rank <= 6 else "blue" for rank, _ in rows}
    # An animated overall board moved two previously confirmed players.
    moved = [(rank, dict(rows)[{1: 2, 2: 1}.get(rank, rank)]) for rank in range(1, 13)]
    monkeypatch.setattr(team_results, "_bands", lambda _: [(i, i + 1) for i in range(12)])
    monkeypatch.setattr(team_results, "_layout_shift", lambda *_: 0)
    monkeypatch.setattr(team_results, "_plus_rows", lambda *_: 12)
    monkeypatch.setattr(team_results, "read_team_results", lambda image: {
        "type": "race", "results": moved if frame_number(image) == 0 else rows,
        "team_colors": colors,
    })
    machine = live.GameStateMachine()
    try:
        frames = [frame(0), frame(1), frame(1)]
        assert machine._recover_missing_live_rows(list(enumerate(frames)), placements, evidence) == (
            placements, evidence,
        )
        recovered, corroborated = machine._recover_missing_live_rows(
            list(enumerate([*frames, frame(2)])), placements, evidence,
        )
        assert recovered == rows
        assert corroborated["3"]["team_color"] == "red"
        assert corroborated["3"]["frames"] == 2
        mixed, _ = machine._recover_missing_live_rows(
            list(enumerate([*frames, frame(2)])), [list(row) for row in placements], evidence,
        )
        assert [tuple(row) for row in mixed] == rows
    finally:
        machine.close()


def frame(number):
    return np.full((32, 48, 3), number + 30, dtype=np.uint8)


def frame_number(image):
    return int(image[0, 0, 0]) - 30


def test_short_board_requires_distinct_frames_with_the_eleven_player_awards():
    grid = {"row_centers": {1: 10, 2: 18}, "name_crop_x": (.68, .89)}
    reader = SimpleNamespace(predict_crops=lambda crops, **_: (
        [("+12", .95), ("+10", .95)] if frame_number(crops[0]) < 2
        else [("+15", .95), ("+12", .95)]
    ))
    check = live.GameStateMachine._verify_short_team_board
    assert check([(frame(0), grid), (frame(1), grid)], reader)
    assert not check([(frame(0), grid), (frame(0), grid), (frame(2), grid)], reader)


def test_short_board_requires_a_unique_missing_player_on_the_short_team():
    roster = {f"Player {rank}": "red" if rank <= 6 else "blue" for rank in range(1, 13)}
    present = [name for name in roster if name != "Player 3"]
    placements = list(enumerate(present, 1))
    evidence = {str(rank): {"team_color": roster[name]} for rank, name in placements}
    identify = live.GameStateMachine._identify_race_disconnect
    assert identify(placements, evidence, roster).name == "Player 3"
    placements[0] = (1, "Unrecognized substitute")
    assert identify(placements, evidence, roster) is None


class Reader:
    disabled = False

    @staticmethod
    def read(_image, grid):
        return grid


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live.NameModelReader, "available", lambda: False)
    monkeypatch.setattr(live.NameModelReader, "color_available", lambda: False)
    monkeypatch.setattr(live, "load_api_key", lambda: "")
    monkeypatch.setattr(live, "load_debug_mode", lambda: False)

    def unexpected_request(*_args, **_kwargs):
        pytest.fail("Offline review sent a race-results request")

    monkeypatch.setattr(live, "request_race_results", unexpected_request)
    clock = SimpleNamespace(seconds=0.)
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock.seconds))
    jobs = []

    class Worker:
        def __init__(self, *, target, args, kwargs=None, **_options):
            self.target, self.args, self.kwargs = target, args, kwargs or {}

        def start(self):
            jobs.append(self)
            self.target(*self.args, **self.kwargs)

    monkeypatch.setattr(live.threading, "Thread", Worker)
    machine = live.GameStateMachine()
    machine._match_dir = tmp_path / "match"
    machine._match_dir.mkdir()
    machine._match_started_at = datetime.now()
    monkeypatch.setattr(machine._finish_detector, "is_active", lambda _: True)
    monkeypatch.setattr(machine, "_handle_racing", lambda _: None)
    monkeypatch.setattr(machine, "_read_rank_local_then_fallback", lambda *_: None)
    monkeypatch.setattr(machine, "_notify_race_results", lambda _: None)

    def begin_race(roster):
        machine._races.append(live.RaceInfo("Acorn Heights", tuple(roster)))
        machine._current_race = len(machine._races)
        machine._transition(live.GameState.WAITING_FOR_RACE_END)
        machine.update(frame(0))
        clock.seconds += 2.1
        machine.update(frame(0))
        assert machine.state is live.GameState.READING_RACE_RESULTS

    def observe(number, delay=.25):
        clock.seconds += delay
        machine.update(frame(number))

    return machine, begin_race, observe, jobs


@pytest.mark.parametrize("colored", [False, True])
def test_scrolling_24_player_board_is_saved_once_without_api_key(session, monkeypatch, colored):
    machine, begin, observe, jobs = session
    roster = [f"Player {rank}" for rank in range(1, 25)]
    machine._match_settings = MatchSettings(
        "150cc", "Four Teams" if colored else "No Teams", "Normal", "No COM", 12, "10 seconds")
    if colored:
        machine._race_result_model = Reader()
        monkeypatch.setattr(team_results, "_bands", lambda _: [(0, 1)] * 12)
    else:
        machine._dark_race_result_model = Reader()

    class Detector:
        @staticmethod
        def has_race_results(image):
            number = frame_number(image)
            return number >= 10 or number in ((1, 2, 3, 4, 6, 7) if colored else (3, 4, 6, 7))

        has_colored_race_results = has_race_results

        @staticmethod
        def detect(image, **kwargs):
            assert kwargs["model_only"] and kwargs["rank_only"]
            number = frame_number(image)
            if number in (1, 2):
                ranks = range(15, 25)
            elif number >= 10 or number in (3, 4, 6, 7):
                ranks = range(1, 15)
            else:
                return None
            colors = ("red", "blue", "yellow", "green")
            return {"type": "race", "row_centers": dict.fromkeys(ranks, 1),
                    "results": [(rank, roster[rank - 1]) for rank in ranks],
                    "confidences": dict.fromkeys(ranks, 95),
                    "team_colors": {rank: colors[(rank - 1) % 4] for rank in ranks} if colored else {}}

    machine._result_detector = Detector()
    begin(roster)
    for number in range(1, 8):
        observe(number)
    for number in range(10, 60):
        observe(number, .1)
    for number in (8, 8, 9, 9, 6, 7):
        observe(number, 1.1)

    assert machine.state is live.GameState.WAITING_FOR_TRACK_PICK
    reader = machine._read_keyed_race_results_model if colored else machine._read_keyed_dark_race_results_model
    assert sum(job.target == reader for job in jobs) == 1
    match_dir = machine._match_dir
    record = MatchRecord.load(match_dir)
    assert len(record.races) == 1
    assert [(p.place, p.name) for p in record.races[0].placements] == list(enumerate(roster, 1))
    if colored:
        totals, count = recorded_team_totals(record)
        assert count == 1 and sum(totals.values()) == 144

    late = machine._make_results_callback(0, machine._match_seq, machine._match_dir)
    late(None, list(enumerate(roster[:12], 1)))
    assert MatchRecord.load(machine._match_dir) == record
    if colored:
        reassigned = deepcopy(machine.races[0].local_results)
        first, second = [team["players"] for team in reassigned["teams"][:2]]
        first[0], second[0] = second[0], first[0]
        late(reassigned, list(enumerate(roster, 1)))
        assert MatchRecord.load(match_dir) == record
    machine.reset()
    late(None, [(1, "Different name")])
    assert MatchRecord.load(match_dir) == record


def test_confirmed_team_total_survives_bot_and_return(session, monkeypatch):
    machine, begin, observe, _jobs = session
    roster = [f"R Player{rank}" if rank <= 6 else f"B Player{rank}" for rank in range(1, 13)]
    machine._match_settings = MatchSettings(
        "150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")
    machine._race_result_model = Reader()
    monkeypatch.setattr(team_results, "_bands", lambda _: [(0, 1)] * 12)

    class Detector:
        @staticmethod
        def has_colored_race_results(image, **_options):
            return 1 <= frame_number(image) <= 4

        @staticmethod
        def detect(_image, **_options):
            current = roster.copy()
            if machine._current_race == 2:
                current[0] = "Luigi CPU"
            if machine._current_race == 4:
                current = current[:11]
            ranks = range(1, len(current) + 1)
            return {"type": "race", "results": list(enumerate(current, 1)),
                    "confidences": dict.fromkeys(ranks, 95),
                    "team_colors": {rank: "red" if rank <= 6 else "blue" for rank in ranks}}

    machine._result_detector = Detector()
    for _ in range(4):
        begin(roster)
        for number in (1, 2, 3, 4, 5):
            observe(number)
        observe(5, 3.1)
        assert machine.state is live.GameState.WAITING_FOR_TRACK_PICK

    record = MatchRecord.load(machine._match_dir)
    assert [race.placements[0].name for race in record.races] == [
        roster[0], "Luigi CPU", roster[0], roster[0]]
    assert record.races[1].result_evidence["1"]["ocr_name"] == "Luigi CPU"
    assert record.races[1].result_evidence["1"]["status"] == "review"
    assert len(record.races[3].placements) == 11
    assert race_team_scores(record.races[3], record.settings) is None
    assert recorded_team_totals(record) == ({"red": 183, "blue": 63}, 3)

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel
    from mktracker.ui.match_history import MatchDetailView

    app = QApplication.instance() or QApplication([])
    view = MatchDetailView(machine._match_dir.parent)
    try:
        view.set_record(record)
        assert any("Recorded team points (3/4 races)" in label.text()
                   for label in view.findChildren(QLabel))
        view._on_race_selected(2)
        assert any("OCR read Luigi CPU" in label.toolTip() and "[review]" in label.text()
                   for label in view.findChildren(QLabel))
        view._on_race_selected(4)
        assert any("11/12 placements read" in label.text()
                   for label in view.findChildren(QLabel))
    finally:
        view.close()
