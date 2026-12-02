"""Coin-loss hits and black-screen falls in the recorded review timeline."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import json
import numpy as np
from pathlib import Path
import pytest
from PySide6.QtWidgets import QApplication

from mktracker.detection.hit_events import is_black_frame
from mktracker.hit_scan import classify_events, classify_lap_markers, scan_hit_events
from mktracker.ui.main_window import MainWindow
from mktracker.video_timeline import VideoRace, VideoTimeline, timestamp


def test_lap_markers_require_repeated_forward_reads_within_each_race():
    races = [VideoRace(0, "First", finish=10), VideoRace(12, "Second", finish=20)]
    samples = [(1, (1, 3)), (2, (1, 3)),
               (3, (2, 3)), (4, None), (5, (2, 3)), (6, (2, 3)),
               (7, (1, 3)), (8, (1, 3)),
               (13, (1, 5)), (14, (1, 5)),
               (15, (2, 3)), (16, (2, 3)),
               (17, (2, 5)), (18, (2, 5))]
    assert classify_lap_markers(samples, races, 22) == [
        dict(seconds=1, race_index=0, section=1, total=3),
        dict(seconds=3, race_index=0, section=2, total=3),
        dict(seconds=13, race_index=1, section=1, total=5),
        dict(seconds=17, race_index=1, section=2, total=5),
    ]


def test_pure_black_requires_the_whole_screen():
    black = np.full((180, 320, 3), 2, np.uint8)
    assert is_black_frame(black)
    dark_scene = black.copy()
    dark_scene[30:100, 70:220] = 25
    assert not is_black_frame(dark_scene)
    bars = black.copy()
    bars[25:155, 0:320] = 80
    assert not is_black_frame(bars)
    fixture = Path(__file__).parent / "fixtures" / "fall_blackout"
    assert not is_black_frame(cv2.imread(str(fixture / "220_5.png")))
    assert is_black_frame(cv2.imread(str(fixture / "221.png")))
    assert not is_black_frame(cv2.imread(str(fixture / "2025.png")))


def test_coin_loss_and_black_rescue_are_distinct():
    samples = [(i * .5, n) for i, n in enumerate(
        [8, 8, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, None, 2, 2, 2])]
    events = classify_events(samples, [7.1])
    assert events == [
        dict(seconds=1.0, before=8, after=5, kind="item_hit"),
        dict(seconds=7.1, before=5, after=2, kind="fall"),
    ]
    assert classify_events([(0, 0), (.5, 0), (1, 0)], []) == []


def test_confirmed_pre_black_hit_stays_separate_from_fall():
    samples = [(0, 8), (.5, 8), (1, 5), (1.5, 5), (2, None), (2.5, 5)]
    assert classify_events(samples, [1.8]) == [
        dict(seconds=1, before=8, after=5, kind="item_hit")]
    # Blackout can interrupt the second lower reading needed for a normal cue.
    assert classify_events([(0, 8), (.5, 8), (1, 5), (1.5, None),
                            (2, 5), (2.5, 5)], [1.5]) == [
        dict(seconds=1, before=8, after=5, kind="fall")]


def test_lava_or_shell_hit_then_fall_are_two_events():
    lava = [(586.5, 4), (587, 4), (587.5, 1), (588, 1), (588.5, 1),
            (589, None), (589.5, None), (590, 0), (590.5, 0)]
    assert classify_events(lava, [589.07]) == [
        dict(seconds=587.5, before=4, after=1, kind="item_hit"),
        dict(seconds=589.07, before=1, after=0, kind="fall"),
    ]
    shell = [(1266.5, 7), (1267, 7), (1267.5, 4), (1268, 4),
             (1268.5, None), (1269, 4), (1269.5, 1), (1270, 1)]
    assert classify_events(shell, [1268.5]) == [
        dict(seconds=1267.5, before=7, after=4, kind="item_hit"),
        dict(seconds=1269.5, before=4, after=1, kind="fall"),
    ]


FALL_TRACES = json.loads((Path(__file__).parent / "fixtures" / "hit_events" /
                          "fall_trace_labels.json").read_text())["cases"]


@pytest.mark.parametrize("case", FALL_TRACES,
                         ids=lambda case: f"{case['source_id']}-{case['black_time']:.1f}")
def test_reviewed_full_recording_fall_traces(case):
    events = classify_events(case["samples"], [case["black_time"]])
    falls = [event for event in events if event["kind"] == "fall"]
    assert len(falls) == 1
    assert (falls[0]["before"], falls[0]["after"]) == (case["before"], case["after"])
    assert case["black_time"] - 1 <= falls[0]["seconds"] <= case["black_time"] + 2
    assert not any(event["kind"] == "item_hit" and event["after"] == case["after"]
                   and abs(event["seconds"] - falls[0]["seconds"]) < 1 for event in events)


def test_scan_persists_events_and_review_seeks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "game.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    # 8→5 during play, then 5→2 across a full-black rescue frame.
    counts = [8, 8, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, None, 2, 2, 2]
    for i in range(len(counts) * 5):
        sample = i // 5
        value = 0 if 70 <= i < 75 else 80 + sample
        writer.write(np.full((180, 320, 3), value, np.uint8))
    writer.release()

    # The reader only runs on non-black half-second samples.
    usable = [n for i, n in enumerate(counts) if i != 14]
    monkeypatch.setattr("mktracker.hit_scan.HudCoinReader", lambda: type(
        "Reader", (), {"read": lambda self, frame: usable.pop(0)})())
    timeline = VideoTimeline.create(str(path), 9)
    timeline.races = [VideoRace(0, "Reviewed", placements=[[1, "Player"]])]
    timeline.complete = True
    assert scan_hit_events(timeline)
    assert [event["kind"] for event in timeline.hit_events] == ["item_hit", "fall"]
    loaded = VideoTimeline.load(str(path), 9)
    assert loaded.hit_events == timeline.hit_events
    assert loaded.races == timeline.races

    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self, **kwargs: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(path))
    try:
        labels = [window._timeline_list.item(i).text()
                  for i in range(window._timeline_list.count())]
        assert any("Player hit" in label for label in labels)
        assert not any("coins" in label for label in labels)
        fall = next(window._timeline_list.item(i) for i, label in enumerate(labels)
                    if "Fall off track" in label)
        fall_seconds = timeline.hit_events[1]["seconds"]
        assert fall.text().endswith(timestamp(fall_seconds))
        window._review_timeline_item(fall)
        assert window._paused
        assert window._capture.position == pytest.approx(max(0, fall_seconds - .5), abs=.11)
    finally:
        window.close()
def test_actual_cue_readers_preserve_results_across_capture_padding(tmp_path, monkeypatch):
    """Exercise the real cue readers/classifiers with lossless fixture frames."""
    from pathlib import Path
    import cv2
    import mktracker.hit_scan as scanning
    from mktracker.video_timeline import VideoTimeline

    monkeypatch.chdir(tmp_path)
    fixture_dir = Path(__file__).parent / "fixtures" / "race_finish"
    before = cv2.imread(str(fixture_dir / "bad_gameplay_lava.png"))
    middle = cv2.imread(str(fixture_dir / "bad_go_warm.png"))
    after = cv2.imread(str(fixture_dir / "bad_gameplay_desert2.png"))
    source = tmp_path / "gameplay.avi"
    source.write_bytes(b"fixture-frame source")

    class Frames:
        def __init__(self, padding): self.index, self.padding = -1, padding
        def isOpened(self): return True
        def get(self, prop): return 8
        def grab(self):
            self.index += 1
            return self.index < 36
        def retrieve(self):
            frame = before if self.index < 12 else middle if self.index < 24 else after
            return True, cv2.copyMakeBorder(frame, *self.padding, cv2.BORDER_CONSTANT)
        def release(self): pass

    def run(padding):
        monkeypatch.setattr(scanning.cv2, "VideoCapture", lambda _: Frames(padding))
        timeline = VideoTimeline.create(str(source), 4.5)
        assert scanning.scan_hit_events(timeline)
        return timeline

    expected = run((0, 0, 0, 0))
    assert expected.hit_events == [
        dict(seconds=1.5, before=6, after=3, kind="item_hit"),
        dict(seconds=3.0, before=3, after=0, kind="item_hit"),
    ]
    assert expected.item_held_intervals
    for padding in [(0, 0, 160, 40), (90, 10, 0, 0), (37, 83, 71, 23)]:
        actual = run(padding)
        for field in ("hit_events", "lap_markers", "item_spin_intervals", "item_held_intervals", "item_events"):
            assert getattr(actual, field) == getattr(expected, field)
