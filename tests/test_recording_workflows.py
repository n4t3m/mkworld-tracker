"""Replay a generated 12-race recording through Live View and Video Review."""
import json
from pathlib import Path
from runpy import run_path
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np

from mktracker import state_machine as live, video_analysis as review
from mktracker.capture.video_source import VideoCapture
from mktracker.live_tracking import LiveTrackingRunner
from mktracker.match_record import list_matches
from mktracker.video_timeline import VideoTimeline


RACES = 12
COURSES = {78: "Acorn Heights", 104: "Peach Stadium"}
ROSTER = [f"Racer {rank}" for rank in range(1, 13)]
PHASES = (30, 54, *COURSES, 128, 152, 176, 200)


def _phase(frame):
    pixel = int(frame[frame.shape[0] // 2, frame.shape[1] // 2, 0])
    return min(PHASES, key=lambda value: abs(value - pixel))


def _make_recording(path):
    fps = 2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 36))
    assert writer.isOpened()
    try:
        for index in range((8 + 50 * RACES) * fps):
            seconds = index / fps
            if seconds < 8:
                marker = 54 if seconds < 1 else 30
            else:
                race, offset = divmod(seconds - 8, 50)
                if offset < 3:
                    marker = tuple(COURSES)[int(race) % 2]
                elif 37 <= offset < 39:
                    marker = 128
                elif 40 <= offset < 44:
                    marker = 152
                elif 44 <= offset < 47:
                    marker = 176
                elif offset >= 47 and race == RACES - 1:
                    marker = 200
                else:
                    marker = 30
            writer.write(np.full((36, 64, 3), marker, dtype=np.uint8))
    finally:
        writer.release()


def test_full_match_through_live_capture_and_video_review(tmp_path, monkeypatch, stub_fonts):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "generated-match.mp4"
    _make_recording(video)
    placements = list(enumerate(ROSTER, 1))

    def course(frame):
        return COURSES.get(_phase(frame))

    def rules(_detector, frame):
        if _phase(frame) == 54:
            return live.MatchSettings("150cc", "No Teams", "Normal", "No COM", RACES, "10 seconds")
        return None

    def result(_detector, frame, **_kwargs):
        if _phase(frame) == 152:
            return {"type": "race", "results": placements}
        if _phase(frame) == 176:
            return {"type": "overall"}
        return None

    def final_card(_detector, frame, **_kwargs):
        if _phase(frame) == 200:
            rows = [(0, index, name, 120 - index) for index, name in enumerate(ROSTER)]
            return {"results": [(row[2], row[3]) for row in rows], "model_rows": rows}
        return None

    # Fixed screen observations keep recognition accuracy out of this long
    # replay. The capture, state transitions, scoring and storage are real.
    monkeypatch.setattr(live.MatchSettingsDetector, "detect", rules)
    monkeypatch.setattr(live.TrackSelectDetector, "detect",
                        lambda self, frame: {"track_name": name} if (name := course(frame)) else None)
    monkeypatch.setattr(live.TrackSelectDetector, "has_player_panel", staticmethod(lambda frame: bool(course(frame))))
    monkeypatch.setattr(live.PlayerReader, "read_players",
                        lambda self, frame, **kwargs: [SimpleNamespace(name=name) for name in ROSTER])
    monkeypatch.setattr(live.RaceFinishDetector, "is_active", lambda self, frame: _phase(frame) == 128)
    monkeypatch.setattr(live.RaceResultDetector, "detect", result)
    monkeypatch.setattr(live.MatchResultDetector, "detect", final_card)
    monkeypatch.setattr(live, "read_finish_rank", lambda *_args: 1)
    monkeypatch.setattr(review, "read_course", lambda frame, reader: course(frame))
    monkeypatch.setattr(review, "_at_analysis_size", lambda frame: frame)
    monkeypatch.setattr(review, "has_result_table", lambda frame: _phase(frame) in (152, 176))

    clock = SimpleNamespace(seconds=0.0)
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock.seconds))
    machine = live.GameStateMachine()
    runner = LiveTrackingRunner(machine)
    capture = VideoCapture()
    try:
        assert capture.open_file(str(video))
        for index in range(round(capture.duration * capture.fps)):
            frame = capture.read_frame()
            assert frame is not None
            clock.seconds = index / capture.fps
            assert runner.submit_frame(frame)
            runner.command(lambda: None).result(timeout=5)
            for future in runner.completed():
                future.result()
        assert machine.state is live.GameState.WAITING_FOR_MATCH
    finally:
        capture.close()
        runner.close()

    tracks = [tuple(COURSES.values())[index % 2] for index in range(RACES)]
    record, = list_matches()
    assert (tmp_path / "matches" / record.match_id / "table.png").is_file()
    assert [race.track_name for race in record.races] == tracks
    assert all([(row.place, row.name) for row in race.placements] == placements for race in record.races)
    assert record.final_standings is not None
    assert [(player.name, player.score) for player in record.final_standings.players] == [
        (name, 120 - index) for index, name in enumerate(ROSTER)
    ]

    timeline = review.analyze_video(str(video))
    assert timeline.complete
    assert [race.track for race in timeline.races] == tracks
    assert all(race.placements == [list(row) for row in placements] for race in timeline.races)
    assert VideoTimeline.load(str(video), timeline.duration) == timeline
    assert capture.open_file(str(video))
    try:
        for index in (RACES - 1, 0, RACES // 2):
            race = timeline.races[index]
            assert (race.start, race.finish, race.results) == tuple(8 + 50 * index + offset for offset in (0, 37, 40))
            capture.seek(race.results)
            assert _phase(capture.read_frame()) == 152
    finally:
        capture.close()


def test_private_recording_oracle_reports_lost_rows_and_bad_boundaries():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_recording_regression.py"
    check = run_path(str(script))["check_races"]
    expected = [{"course": "Acorn Heights", "min_placements": 12,
                 "placements": {"1": "Alice"}, "finish_seconds": [48, 49]}]
    observed = [{"course": "Acorn Heights", "placements": [[1, "Bob"]], "finish": 45}]
    errors, warnings = check("Video Review", expected, observed, review=True)
    assert any("expected at least 12" in error for error in errors)
    assert any("expected 'Alice'" in error for error in errors)
    assert any("expected 48" in error for error in errors)
    assert not warnings


def test_private_recording_check_distinguishes_formatting_from_player_identity():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_recording_regression.py"
    check = run_path(str(script))["check_races"]
    expected = [{"course": "Acorn Heights", "placements": {
        "1": "Tc Alice", "2": "Bobby", "3": "Ruru♪", "4": "X ★ Star",
        "5": "Tag2", "6": "Café", "7": "Red★", "8": "Red♪", "9": "Straße",
    }}]
    observed = [{"course": "Acorn Heights", "placements": [
        (1, "TC Alice"), (2, "Bob by"), (3, "Ruru"), (4, "xStar"),
        (5, "Tag3"), (6, "Cafe\u0301"), (7, "Red♪"), (8, "Red★"), (9, "Strasse"),
    ]}]

    errors, warnings = check("Video Review", expected, observed, review=True)

    assert [warning["differences"] for warning in warnings] == [
        ["capitalization"], ["spacing"], ["symbols"], ["capitalization", "spacing", "symbols"],
    ]
    assert len(errors) == 4
    assert "rank 5 OCR read 'Tag3'" in errors[0]
    assert all("share this normalized spelling" in error for error in errors[1:3])
    assert "rank 9 OCR read 'Strasse'" in errors[3]


def test_private_recording_check_runs_both_workflows_and_writes_summary(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_recording_regression.py"
    main = run_path(str(script))["main"]
    video = tmp_path / "private.mp4"
    video.touch()
    spec = tmp_path / "labels.json"
    spec.write_text(json.dumps({"races": [{"course": "Acorn Heights", "placements": {"1": "Alice"}}]}))
    calls = []

    def fake_run(command, *, check, timeout):
        calls.append(Path(command[1]).name)
        assert check and timeout > 0 and command[2] == str(video)
        destination = Path(command[command.index("--output") + 1])
        destination.mkdir()
        if destination.name == "live":
            match = destination / "match.json"
            match.write_text(json.dumps({"races": [{"track_name": "Acorn Heights",
                                                     "placements": [{"place": 1, "name": "Alice"}]}]}))
            (destination / "summary.json").write_text(json.dumps({
                "worker_errors": [], "pending_workers": [], "match_records": [str(match)],
            }))
        else:
            assert "--fresh" in command and "--check-ui" in command
            (destination / "verification.json").write_text(json.dumps([
                {"course": "Acorn Heights", "placements": [[1, "ALICE"]]},
            ]))

    monkeypatch.setattr(subprocess, "run", fake_run)
    output = tmp_path / "reports"
    assert main([str(video), str(spec), "--output", str(output), "--check-ui"]) == 0
    assert calls == ["simulate_live_view.py", "verify_video_timeline.py"]
    assert json.loads((output / "regression.json").read_text(encoding="utf-8")) == {
        "passed": True, "errors": [], "name_warnings": [{
            "workflow": "Video Review", "race": 1, "rank": 1, "expected": "Alice",
            "observed": "ALICE", "differences": ["capitalization"],
        }],
    }
