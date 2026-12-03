"""Regression coverage for bogus ranks in local team results."""
import time

import numpy as np
import pytest

import mktracker.state_machine as live
from mktracker.detection.match_settings import MatchSettings


def test_final_roster_uses_repeated_names_and_preserves_a_substitute():
    names = ["Red Alpha", "Red Bravo", "Red Charlie", "Red Delta", "Red Echo", "Red Foxtrot",
             "Blue Golf", "Blue Hotel", "Blue India", "Blue Juliet", "Blue Kilo", "Blue Lima"]
    machine = live.GameStateMachine()
    placements = tuple(enumerate(names, 1))
    machine._races = [live.RaceInfo("Peach Stadium", tuple(names), placements) for _ in range(8)]
    last = list(placements)
    last[0] = (1, "Red Alpa")
    last[1] = (2, "Swoop")
    machine._races.append(live.RaceInfo("Peach Stadium", (), tuple(last)))

    roster = machine._latest_final_roster(12)

    assert roster[0] == "Red Alpha"
    assert roster[1] == "Swoop"
    assert machine.races[-1].placements == tuple(last)


@pytest.mark.parametrize("counts", [(0, 12, 12), (0, 12, 24, 24)])
def test_team_preview_waits_for_the_roster_to_finish_appearing(monkeypatch, counts):
    machine = live.GameStateMachine()
    frames = [np.full((4, 4, 3), count, dtype=np.uint8) for count in counts]
    machine._state_entered_at = time.monotonic()
    machine._pending_team_preview = frames[0]
    monkeypatch.setattr(machine._track_detector, "has_player_panel", lambda _frame: True)
    monkeypatch.setattr(live, "preview_slot_count", lambda frame: int(frame[0, 0, 0]))
    monkeypatch.setattr(machine, "_read_team_preview", lambda *_args: None)
    started = []
    monkeypatch.setattr(machine, "_begin_race", lambda frame, _names: started.append(int(frame[0, 0, 0])))

    for frame in frames[1:-1]:
        machine._handle_reading_players(frame)
        assert not started
        assert machine._preview_slots is None

    machine._handle_reading_players(frames[-1])
    assert started == [counts[-1]]
    assert machine._preview_slots == counts[-1]


def test_local_team_results_wait_for_board_and_discard_ranks_outside_roster(monkeypatch):
    machine = live.GameStateMachine()
    placements = [(i, f"{'Red' if i <= 6 else 'Blue'} Player{i}") for i in range(1, 13)]
    names = [name for _, name in placements]
    machine._races = [live.RaceInfo("Peach Stadium", tuple(names[:-1]))]
    monkeypatch.setattr(machine._preview_roster, "visible_slot_count", lambda: 12)
    machine._match_settings = MatchSettings(
        "150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")
    machine._state = live.GameState.READING_RACE_RESULTS
    machine._state_entered_at = time.monotonic()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    class Reader:
        disabled = False

        def read(self, _frame, grid):
            return grid

    class Detector:
        board_visible = False
        expensive_reads = 0

        def has_colored_race_results(self, _frame, **_kwargs):
            return self.board_visible

        def detect(self, _frame, **_kwargs):
            self.expensive_reads += 1
            assert self.board_visible
            return {
                "type": "race",
                "results": placements + [(13, "Stray text"), (14, "More stray text")],
                "team_colors": {i: "red" if i <= 6 else "blue" for i in range(1, 13)},
            }

    machine._race_result_model = Reader()
    detector = machine._result_detector = Detector()
    monkeypatch.setattr(live, "load_api_key", lambda: "")
    monkeypatch.setattr(machine, "_save_match_record", lambda: None)
    monkeypatch.setattr(machine, "_notify_race_results", lambda _index: None)
    early_frames = []
    monkeypatch.setattr(machine, "_start_first_result_read", early_frames.append)

    def reject_gemini(*_args, **_kwargs):
        raise AssertionError("Local result reads must not require Gemini")

    monkeypatch.setattr(live, "request_race_results", reject_gemini)
    machine._handle_reading_results(frame)
    assert detector.expensive_reads == 0

    detector.board_visible = True
    machine._handle_reading_results(frame)
    detector.board_visible = False
    machine._handle_reading_results(frame)
    assert not machine._seen_race_results
    assert not machine._result_frames
    detector.board_visible = True
    machine._handle_reading_results(frame + 1)
    machine._handle_reading_results(frame + 2)
    machine._handle_reading_results(frame + 3)
    assert detector.expensive_reads == 0
    assert len(early_frames) == 1 and early_frames[0] is machine._result_frames[0]
    machine._read_keyed_race_results_model(
        machine._result_frames, 0, machine._match_seq, None, None, names[:-1],
        local_only=True,
    )
    race = machine.races[0]
    assert race.placements == tuple(placements)
    assert race.local_results is not None


@pytest.mark.parametrize("early_read_fails", [False, True])
def test_early_result_read_preserves_final_votes_and_can_retry(early_read_fails, monkeypatch):
    machine = live.GameStateMachine()
    frames = [np.full((4, 4, 3), value, dtype=np.uint8) for value in range(1, 4)]
    names = [f"Player {rank}" for rank in range(1, 13)]
    placements = list(enumerate(names, 1))
    decoded = []

    class Reader:
        disabled = False

        def read(self, frame, grid):
            decoded.append(int(frame[0, 0, 0]))
            if early_read_fails and len(decoded) == 1:
                self.disabled = True
                return grid
            return {**grid, "results": placements, "confidences": dict.fromkeys(range(1, 13), 99)}

    def detect(_frame, **_kwargs):
        return {"type": "race", "row_centers": dict(enumerate(range(12), 1)),
                "team_colors": {rank: "red" if rank <= 6 else "blue" for rank in range(1, 13)}}

    machine._race_result_model = Reader()
    monkeypatch.setattr(machine._result_detector, "detect", detect)
    stores = []
    monkeypatch.setattr(machine, "_store_local_keyed_race_results",
                        lambda *args, **kwargs: stores.append((args, kwargs)))
    read = machine._race_result_prefetch = live._RaceResultPrefetch()
    machine._prefetch_result_frames(read, tuple(frames), grace_local=True)
    assert stores == []
    assert (id(frames[0]) not in read.prefetched) == early_read_fails
    machine._read_keyed_race_results_model(
        frames, 0, machine._match_seq, None, None, names,
        local_only=True, expected_players=12, prefetch=read,
    )
    assert decoded == ([1, 1, 2] if early_read_fails else [1, 2])
    raced = stores.pop()
    machine._read_keyed_race_results_model(
        frames, 0, machine._match_seq, None, None, names,
        local_only=True, expected_players=12,
    )
    assert stores == [raced]


def test_late_preview_does_not_change_the_reader_mid_board(monkeypatch):
    machine = live.GameStateMachine()
    machine._match_settings = MatchSettings(
        "150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")
    machine._races = [live.RaceInfo("Faraway Oasis", ())]
    machine._state_entered_at = time.monotonic()
    machine._race_result_model = type("Reader", (), {"disabled": False})()
    monkeypatch.setattr(live, "load_api_key", lambda: "")
    calls = []
    monkeypatch.setattr(machine, "_handle_reading_results_ocr", calls.append)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    machine._handle_reading_results(frame)
    machine._preview_slots = 12
    machine._handle_reading_results(frame)
    assert len(calls) == 2
    assert machine._result_reader_mode == "ocr"


def test_local_results_recovery_only_reads_uncorroborated_rows(monkeypatch):
    machine = live.GameStateMachine()
    machine._races = [live.RaceInfo("Starview Peak", ())]
    monkeypatch.setattr(machine, "_save_match_record", lambda: None)
    monkeypatch.setattr(machine, "_notify_race_results", lambda _index: None)
    full_grid = {rank: rank for rank in range(1, 13)}
    reads = []

    class Reader:
        disabled = False

        def read(self, frame, grid):
            reads.append(set(grid["row_centers"]))
            return {**grid, "results": [(rank, f"Player {rank}")
                                         for rank in grid["row_centers"]
                                         if rank != 3 or frame[0, 0, 0] >= 4]}

    class Detector:
        def detect(self, _frame, *, rank_only, **_kwargs):
            assert rank_only == (len(reads) >= 4)
            return {"type": "race", "row_centers": full_grid}

    machine._race_result_model = Reader()
    machine._result_detector = Detector()
    frames = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(7)]
    machine._read_keyed_race_results_model(
        frames, 0, machine._match_seq, None, None, [], local_only=True,
    )

    assert reads == [set(full_grid)] * 4 + [{3}, {3}]
    assert machine.races[0].placements == tuple((rank, f"Player {rank}") for rank in full_grid)
