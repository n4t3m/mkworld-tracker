"""Exercise actual decoding, timeline persistence, and click-to-seek playback."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mktracker.capture.video_source import VideoCapture
from mktracker.video_timeline import VideoRace, VideoTimeline
from mktracker.ui.main_window import MainWindow


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "game.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    for i in range(40):
        writer.write(np.full((180, 320, 3), i * 6, np.uint8))
    writer.release()
    return path


def test_file_capture_seeks_and_releases(video):
    capture = VideoCapture()
    assert capture.open_file(str(video))
    assert capture.duration == pytest.approx(4)
    capture.seek(2)
    frame = capture.read_frame()
    assert 110 < frame.mean() < 135
    capture.close()
    assert capture.file_path is None
    assert not capture.is_open


def test_clock_capture_reuses_same_frame_and_decodes_short_catchup(video):
    capture = VideoCapture()
    assert capture.open_file(str(video))
    try:
        frame = capture.read_frame_at(1)
        index = capture.next_frame_index
        assert capture.read_frame_at(1) is frame
        assert capture.next_frame_index == index
        later = capture.read_frame_at(2.1)
        assert later.mean() > frame.mean() + 40
        capture.seek(1)
        assert capture.read_frame_at(1) is not frame
    finally:
        capture.close()


def test_live_ocr_keeps_gui_responsive_and_drops_queued_frames(video, tmp_path, monkeypatch):
    import threading
    from unittest.mock import Mock
    from PySide6.QtCore import QTimer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window._live_timer.stop()
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def slow_ocr(frame):
        calls.append(int(frame[0, 0, 0]))
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(window._state_machine, "update", slow_ocr)
    window._live_capture = Mock()
    window._live_capture.read_frame.return_value = np.zeros((180, 320, 3), np.uint8)
    heartbeats = []
    timer = QTimer()
    timer.timeout.connect(lambda: heartbeats.append(True))
    timer.start(10)
    try:
        for _ in range(100):
            QTest.qWait(10)
            window._frame_count = 14
            window._update_live_frame()
            if entered.is_set():
                break
        assert entered.is_set()
        for _ in range(60):
            window._update_live_frame()
        QTest.qWait(150)
        assert len(heartbeats) >= 3
        assert calls == [0]
        release.set()
        for _ in range(100):
            QTest.qWait(10)
            window._poll_live_tracking()
            if not window._live_runner._pending:
                break
        assert calls == [0]
    finally:
        release.set()
        timer.stop()
        window.close()


def test_manual_rules_override_a_late_ocr_result(video, tmp_path, monkeypatch):
    import threading
    from unittest.mock import Mock
    from mktracker.detection.match_settings import MatchSettings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window._live_timer.stop()
    entered = threading.Event()
    release = threading.Event()

    def late_rules(_frame):
        entered.set()
        assert release.wait(3)
        window._state_machine.match_settings = MatchSettings(
            "150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")

    monkeypatch.setattr(window._state_machine, "update", late_rules)
    window._live_capture = Mock()
    window._live_capture.read_frame.return_value = np.zeros((180, 320, 3), np.uint8)
    try:
        for _ in range(100):
            QTest.qWait(10)
            window._frame_count = 14
            window._update_live_frame()
            if entered.is_set():
                break
        assert entered.is_set()
        window._race_count_spin.setValue(6)
        release.set()
        for _ in range(100):
            QTest.qWait(10)
            window._poll_live_tracking()
            if not window._live_runner._pending:
                break
        assert window._state_machine.match_settings.race_count == 6
        assert window._settings_status.text() == "Manual"
    finally:
        release.set()
        window.close()


def test_live_detection_uses_elapsed_time_when_few_frames_arrive(video, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window._live_timer.stop()
    now = [10.]
    monkeypatch.setattr("mktracker.ui.main_window.time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(window._live_reader, "read_frame",
                        lambda _capture: np.zeros((180, 320, 3), np.uint8))
    submit = Mock(return_value=True)
    monkeypatch.setattr(window._live_runner, "submit_frame", submit)
    try:
        window._update_live_frame()
        now[0] += .2
        window._update_live_frame()
        now[0] += .4
        window._update_live_frame()
        assert window._frame_count == 3
        assert submit.call_count == 2
    finally:
        window.close()


def test_playback_follows_elapsed_time_after_render_stall(video, tmp_path, monkeypatch, wait_for_review_frame):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    now = [100.0]
    monkeypatch.setattr("mktracker.ui.main_window.time.monotonic", lambda: now[0])
    try:
        window._toggle_playback()
        # Simulate a blocked/slow UI: only one render callback in 1.8 seconds.
        now[0] += 1.8
        window._update_frame()
        wait_for_review_frame(window, 1.8)
        assert window._capture.position == pytest.approx(1.8, abs=.11)
        window._toggle_playback()
        paused_position = window._capture.position
        now[0] += 20
        window._update_frame()
        assert window._capture.position == paused_position
        window._toggle_playback()
        now[0] += .4
        window._update_frame()
        wait_for_review_frame(window, paused_position + .4)
        assert window._capture.position == pytest.approx(paused_position + .4, abs=.11)
    finally:
        window.close()


def test_pending_hud_cannot_overwrite_a_seek_or_mode_change(video, tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from mktracker.review_playback import ReviewPlaybackRunner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window._timer.stop()
    now = [100.]
    monkeypatch.setattr("mktracker.ui.main_window.time.monotonic", lambda: now[0])
    entered = threading.Event()
    release = threading.Event()

    def delayed_hud(frame):
        entered.set()
        assert release.wait(3)
        return 7, 10, (1, 3), "mushroom", None

    window._review_runner.close()
    window._review_runner = ReviewPlaybackRunner(
        executor=ThreadPoolExecutor(max_workers=4), read=delayed_hud)
    try:
        window._toggle_playback()
        now[0] += .4
        window._update_frame()
        assert entered.wait(1)
        # The pending frame must not change the displayed image or labels.
        assert window._last_frame.mean() < 10
        window._seek_video(2)
        assert 110 < window._last_frame.mean() < 135
        assert window._review_position.text() == "Race position: —"
        release.set()
        for _, _, _, future in window._review_runner._pending:
            future.result(timeout=1)
        window._update_frame()
        assert 110 < window._last_frame.mean() < 135
        assert window._review_seconds == pytest.approx(2, abs=.11)
        assert window._review_position.text() == "Race position: —"

        now[0] += .2
        window._update_frame()
        for _, _, _, future in window._review_runner._pending:
            future.result(timeout=1)
        window._review_mode_combo.setCurrentText("Time Trial")
        window._review_mode_combo.setCurrentText("Custom Room")
        window._update_frame()
        assert 110 < window._last_frame.mean() < 135
        assert window._review_position.text() == "Race position: —"
    finally:
        release.set()
        window.close()


def test_failed_background_hud_stops_playback_and_allows_retry(video, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from mktracker.review_playback import ReviewPlaybackRunner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window._timer.stop()
    now = [100.]
    monkeypatch.setattr("mktracker.ui.main_window.time.monotonic", lambda: now[0])

    def failed_read(frame):
        raise RuntimeError("injected HUD process failure")

    window._review_runner.close()
    failed_runner = ReviewPlaybackRunner(executor=ThreadPoolExecutor(max_workers=4), read=failed_read)
    window._review_runner = failed_runner
    try:
        displayed = window._last_frame
        window._toggle_playback()
        now[0] += .4
        window._update_frame()
        with pytest.raises(RuntimeError, match="injected HUD process failure"):
            failed_runner._pending[0][3].result(timeout=1)
        window._update_frame()
        assert window._paused
        assert window._play_btn.text() == "Play"
        assert window._last_frame is displayed
        assert window._review_runner is not failed_runner
        assert "Press Play to retry" in window.statusBar().currentMessage()
    finally:
        window.close()


@pytest.mark.parametrize("action", ["refresh", "open", "close"])
def test_analysis_cancellation_does_not_block_qt(video, tmp_path, monkeypatch, action):
    import threading
    import time
    from PySide6.QtCore import QEventLoop, QTimer
    from mktracker.ui.main_window import _VideoAnalysisThread

    monkeypatch.chdir(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def run(thread):
        calls.append((thread.source, thread.names_only))
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
            stat = video.stat()
            stale = VideoTimeline(str(video.resolve()), stat.st_size, stat.st_mtime_ns, duration=4)
            stale.analyzed_until = 999
            thread.progress.emit(stale)

    monkeypatch.setattr(_VideoAnalysisThread, "run", run)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window.show()
    heartbeat = QTimer()
    beats = []
    heartbeat.timeout.connect(lambda: beats.append(True))
    heartbeat.start(10)
    try:
        assert entered.wait(1)
        old = window._analysis_thread
        before = time.perf_counter()
        if action == "refresh":
            old.scan_only = True
            window._start_video_analysis(names_only=True)
        elif action == "open":
            assert window.open_video(str(video))
            assert window._review_mode_combo.isEnabled()
        else:
            window.close()
        assert time.perf_counter() - before < .25
        assert old.isInterruptionRequested()
        assert window._analysis_thread is None
        loop = QEventLoop()
        heartbeat.timeout.connect(lambda: loop.quit() if len(beats) >= 5 else None)
        QTimer.singleShot(1000, loop.quit)
        loop.exec()
        assert len(beats) >= 5
        assert len(calls) == 1
        release.set()
        deadline = QTimer()
        deadline.setSingleShot(True)
        deadline.timeout.connect(loop.quit)
        deadline.start(3000)
        poll = QTimer()
        poll.timeout.connect(lambda: loop.quit() if not window._retired_analysis_threads
                             and (action == "close" or len(calls) == 2) else None)
        poll.start(10)
        loop.exec()
        deadline.stop()
        poll.stop()
        assert not window._retired_analysis_threads
        assert window._timeline.analyzed_until != 999
        if action == "refresh":
            assert calls[-1] == (str(video), True)
        elif action == "open":
            assert len(calls) == 2
        else:
            assert not window.isVisible()
    finally:
        release.set()
        heartbeat.stop()
        window.close()
        app.processEvents()


def test_three_second_buttons_seek_and_keep_playback_state(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        assert not window._back_three_btn.isEnabled()
        assert not window._forward_three_btn.isEnabled()
        assert window.open_video(str(video))
        assert window._back_three_btn.isEnabled()
        assert window._forward_three_btn.isEnabled()
        window._seek_video(1)
        window._back_three_btn.click()
        assert window._capture.position == pytest.approx(0, abs=.26)
        window._forward_three_btn.click()
        assert window._capture.position == pytest.approx(3, abs=.26)
        window._forward_three_btn.click()
        assert window._capture.position >= window._capture.duration - .26
        assert window._last_frame is not None
        window._seek_video(0)
        window._toggle_playback()
        window._forward_three_btn.click()
        assert not window._paused
        assert window._play_btn.text() == "Pause"
        assert window._playback_clock is not None
    finally:
        window.close()


def test_timeline_cache_tracks_source_and_survives_reload(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    timeline = VideoTimeline.create(str(video), 4)
    timeline.races = [VideoRace(1, "Acorn Heights", finish=2, results=3)]
    timeline.complete = True
    timeline.save()
    loaded = VideoTimeline.load(str(video), 4)
    assert loaded == timeline
    # A changed source must not inherit old race detections.
    video.write_bytes(video.read_bytes() + b"changed")
    assert VideoTimeline.load(str(video), 4).races == []


def test_failed_video_open_keeps_current_review(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    try:
        window._timeline.races = [VideoRace(1, "Acorn Heights")]
        window._render_video_timeline()
        window._seek_video(2)
        original_frame = window._last_frame
        original_timeline = window._timeline

        def unexpected_analysis_stop():
            pytest.fail("A failed open interrupted the current analysis")

        with monkeypatch.context() as failed_open:
            failed_open.setattr(window, "_stop_video_analysis", unexpected_analysis_stop)
            assert not window.open_video(str(tmp_path / "missing.mp4"))
        assert window._capture.file_path == str(video)
        assert window._timeline is original_timeline
        assert window._last_frame is original_frame
        assert window._review_seconds == pytest.approx(2)
        assert window._paused and window._play_btn.isEnabled()
        assert "Could not open video" in window.statusBar().currentMessage()
        window._seek_video(3)
        assert window._review_seconds == pytest.approx(3)
    finally:
        window.close()


def test_open_pause_and_click_timeline_preserves_analysis(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("mktracker.ui.main_window.enumerate_sources", lambda: [])
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    try:
        assert window._mode_combo.currentText() == "Custom Room"
        assert window.open_video(str(video))
        assert window._paused
        window._timeline.races = [VideoRace(1, "Acorn Heights", finish=2)]
        window._timeline.complete = True
        window._render_video_timeline()
        app.processEvents()
        item = window._timeline_list.item(1)
        QTest.mouseClick(window._timeline_list.viewport(), Qt.MouseButton.LeftButton,
                         pos=window._timeline_list.visualItemRect(item).center())
        assert window._capture.position == pytest.approx(2, abs=.2)
        assert window._paused
        assert 110 < window._last_frame.mean() < 135
        assert len(window._timeline.races) == 1
        window._toggle_playback()
        assert not window._paused
        window._update_frame()
        window._toggle_playback()
        assert window._paused
        paused_at = window._capture.position
        window._update_frame()
        assert window._capture.position == paused_at
        assert len(window._timeline.races) == 1
    finally:
        window.close()


def test_analysis_updates_keep_timeline_scroll_and_lower_entries_clickable(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window.resize(1280, 800)
    window.show()
    try:
        window._timeline.races = [VideoRace(i * .12, f"Course {i}") for i in range(30)]
        window._render_video_timeline()
        app.processEvents()
        timeline_list = window._timeline_list
        scrollbar = timeline_list.verticalScrollBar()
        assert scrollbar.maximum() > 0
        scrollbar.setValue(scrollbar.maximum())
        last_item = timeline_list.item(timeline_list.count() - 1)
        window._timeline.analyzed_until = 2
        window._on_video_progress(window._timeline)
        assert scrollbar.value() == scrollbar.maximum()
        assert timeline_list.item(timeline_list.count() - 1) is last_item

        window._timeline.races.append(VideoRace(3.8, "Last course"))
        window._on_video_progress(window._timeline)
        assert scrollbar.value() > 0
        scrollbar.setValue(scrollbar.maximum())
        app.processEvents()
        last_item = timeline_list.item(timeline_list.count() - 1)
        QTest.mouseClick(timeline_list.viewport(), Qt.MouseButton.LeftButton,
                         pos=timeline_list.visualItemRect(last_item).center())
        assert window._capture.position == pytest.approx(3.8, abs=.2)
        assert window._paused
    finally:
        window.close()


def test_timeline_groups_races_laps_and_hits_without_item_entries(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    try:
        window._timeline.races = [VideoRace(0, "Acorn Heights", finish=2),
                                  VideoRace(2.5, "Dandelion Depths", finish=3.5)]
        window._timeline.lap_markers = [
            dict(seconds=.25, race_index=0, section=1, total=3),
            dict(seconds=1., race_index=0, section=2, total=3),
            dict(seconds=2.6, race_index=1, section=1, total=5),
        ]
        window._timeline.hit_events = [
            dict(seconds=.8, kind="item_hit", before=8, after=5),
            dict(seconds=1.2, kind="fall", before=5, after=2),
            dict(seconds=3., kind="item_hit", before=7, after=4),
        ]
        window._timeline.item_events = [dict(seconds=1., item="green_shell", cue="stack_decrease", uses=1)]
        window._timeline.item_held_intervals = [
            dict(start=1., end=1.5, slot="main", item="triple_green_shell"),
            dict(start=1.75, end=2.5, slot="main", item="double_green_shell"),
        ]
        window._timeline.item_spin_intervals = [dict(start=1., end=1.5, slot="reserve")]
        window._render_video_timeline()
        labels = [window._timeline_list.item(i).text().strip().split("  ·  ")[0]
                  for i in range(window._timeline_list.count())]
        assert labels == ["Race 1 · Acorn Heights", "Lap 1", "Player hit", "Lap 2",
                          "Fall off track", "Finish", "Race 2 · Dandelion Depths",
                          "Lap 1", "Player hit", "Finish"]
        assert all("coins" not in window._timeline_list.item(i).text().lower()
                   for i in range(window._timeline_list.count()))
        assert window._timeline_list.item(2).text().startswith("        Player hit")
        window._review_timeline_item(window._timeline_list.item(3))
        assert window._capture.position == pytest.approx(1., abs=.2)
        assert window._paused
    finally:
        window.close()


def test_review_follows_playback_without_overriding_manual_timeline_use(video, tmp_path, monkeypatch, wait_for_review_frame):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    try:
        window._timeline.races = [
            VideoRace(0, "First", placements=[[1, "First player"]]),
            VideoRace(2, "Second", placements=[[1, "Second player"]]),
        ]
        window._timeline.hit_events = [
            dict(seconds=1, kind="item_hit", before=8, after=5),
            dict(seconds=2.5, kind="fall", before=5, after=2),
        ]
        window._render_video_timeline()
        window._seek_video(1.1)
        assert "Player hit" in window._timeline_list.currentItem().text()
        assert "Race 1" in window._names_group.title()
        window._seek_video(2.1)
        assert "Race 2" in window._timeline_list.currentItem().text()
        assert "Race 2" in window._names_group.title()

        first = window._timeline_list.item(0)
        window._timeline_list.setCurrentItem(first)
        window._review_timeline_item(first)
        assert "Race 1" in window._names_group.title()
        assert window._review_follow_suspended_until > 0
        window._seek_video(2.7)
        assert window._timeline_list.currentItem() is first
        assert "Race 1" in window._names_group.title()
        # An explicit seek should show the new race even if automatic
        # following was suspended by the previous timeline click.
        window._seek_slider.setValue(2700)
        window._seek_from_slider()
        assert "Fall off track" in window._timeline_list.currentItem().text()
        assert "Race 2" in window._names_group.title()
        window._seek_relative(-2.4)
        assert window._timeline_list.currentItem() is first
        assert "Race 1" in window._names_group.title()
        window._review_follow_suspended_until = 0
        window.eventFilter(window._names_list.viewport(), QEvent(QEvent.Type.Wheel))
        window._seek_video(2.7)
        assert window._timeline_list.currentItem() is first
        assert "Race 1" in window._names_group.title()
        window._review_follow_suspended_until = 0
        window._seek_video(2.7)
        assert "Fall off track" in window._timeline_list.currentItem().text()
        assert "Race 2" in window._names_group.title()

        window._seek_video(0)
        now = [100.]
        monkeypatch.setattr("mktracker.ui.main_window.time.monotonic", lambda: now[0])
        window._toggle_playback()
        now[0] += 1.1
        window._update_frame()
        wait_for_review_frame(window, 1.1)
        assert "Player hit" in window._timeline_list.currentItem().text()
        now[0] += 1.1
        window._update_frame()
        wait_for_review_frame(window, 2.2)
        assert "Race 2" in window._timeline_list.currentItem().text()
        assert "Race 2" in window._names_group.title()
    finally:
        window.close()


def test_course_banner_excludes_previous_course_in_free_roam(screenshot_ocr):
    from pathlib import Path
    from mktracker.video_analysis import read_course
    fixture_dir = Path(__file__).parent / "fixtures" / "video_analysis"
    frame = lambda name: cv2.resize(cv2.imread(str(fixture_dir / name)), (1920, 1080))
    for filename, box, course in (
        ("course-preview.jpg", (1377, 359, 1644, 397), "Dandelion Depths"),
        ("preset-course.png", (1363, 357, 1656, 392), "SNES Mario Circuit 2"),
    ):
        image = frame(filename)
        reader = screenshot_ocr(image, (320, [(box, course)]), source_left=48)
        assert read_course(image, reader) == course
        reader.assert_finished()
    free_roam = frame("previous-course.jpg")
    assert read_course(free_roam, screenshot_ocr(free_roam)) is None


def test_video_result_screen_checks_use_corroborated_dark_board_ranks(monkeypatch):
    from pathlib import Path
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import has_result_table, has_race_point_differentials
    fixture_dir = Path(__file__).parent / "fixtures" / "video_analysis"

    def frame(name):
        return cv2.resize(cv2.imread(str(fixture_dir / name)), (1920, 1080))

    first, middle, tail = ("race-results-dark-24p.jpg", "race-results-dark-24p-partial.jpg",
                           "race-results-dark-24p-tail.jpg")
    # These three screenshots are already 1080p; alignment may reveal capture
    # padding. Match the underlying aligned pixels before replaying results.
    from mktracker.frame_geometry import game_frame
    boards = [(game_frame(frame(file)), ranks) for file, ranks in (
        (first, range(1, 14)), (middle, range(14, 25)), (tail, range(22, 25)),
    )]

    def detect(_detector, image, **options):
        for board, ranks in boards:
            if np.array_equal(board, image):
                return {"type": "race", "results": [(rank, f"Player {rank}") for rank in ranks]}
        return None

    monkeypatch.setattr(RaceResultDetector, "detect", detect)
    assert has_result_table(frame("overall-standings-colored-12p.jpg"))
    assert has_result_table(frame("race-results-dark-24p.jpg"))
    assert has_result_table(frame("race-results-dark-24p-partial.jpg"))
    assert has_result_table(frame("race-results-dark-24p-tail.jpg"))
    assert has_race_point_differentials(frame("race-results-dark-24p.jpg"))
    assert not has_race_point_differentials(frame("overall-standings-colored-12p.jpg"))
    assert not has_result_table(frame("result-animation.jpg"))
    assert not has_result_table(frame("ghost-valley-false-results.jpg"))
    assert not has_result_table(frame("previous-course.jpg"))


@pytest.mark.ocr_inference
def test_model_result_grid_reads_both_24p_pages():
    from pathlib import Path
    from mktracker.detection.name_model import NameModelReader
    from mktracker.detection.race_results import RaceResultDetector

    fixture_dir = Path(__file__).parent / "fixtures" / "video_analysis"
    if not NameModelReader.available():
        pytest.skip("No local dark checkpoint configured")
    detector = RaceResultDetector()
    for file, expected in (("race-results-dark-24p.jpg", range(1, 14)),
                           ("race-results-dark-24p-partial.jpg", range(14, 25))):
        frame = cv2.resize(cv2.imread(str(fixture_dir / file)), (1920, 1080))
        result = detector.detect(frame, teams=True, model_only=True, rank_only=True)
        assert result["type"] == "race"
        assert list(result["row_centers"]) == list(expected)
        assert result["results"] == []
    pinned = cv2.imread(str(fixture_dir / "race-results-dark-12p-pinned.jpg"))
    pinned_result = detector.detect(pinned, teams=True, model_only=True, rank_only=True)
    assert pinned_result["type"] == "race"
    assert 4 in pinned_result["row_centers"]
    for file in ("result-animation.jpg", "ghost-valley-false-results.jpg"):
        frame = cv2.resize(cv2.imread(str(fixture_dir / file)), (1920, 1080))
        assert detector.detect(frame, teams=True, model_only=True, rank_only=True) is None


@pytest.mark.ocr_inference
def test_model_result_grid_reads_colored_12p():
    from pathlib import Path
    from mktracker.detection.name_model import NameModelReader
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import _colored_room_size

    fixture_dir = Path(__file__).parent / "fixtures"
    if not NameModelReader.color_available():
        pytest.skip("No local color checkpoint configured")
    frame = cv2.imread(str(fixture_dir / "team_results" / "race-1.jpg"))
    result = RaceResultDetector().detect(frame, teams=True, model_only=True, rank_only=True)
    assert result["type"] == "race"
    assert list(result["row_centers"]) == list(range(1, 13))
    assert result["results"] == []
    # A one-pixel codec border can be removed internally; public crop
    # coordinates are translated back to this original screenshot.
    assert all(abs(round(actual * frame.shape[1]) - round(expected * frame.shape[1])) <= 1
               for actual, expected in zip(result["name_crop_x"], (.68, .89)))
    assert _colored_room_size(result) == 12


@pytest.mark.ocr_inference
def test_dark_scroll_gap_recovers_tail_seen_between_half_second_samples():
    from collections import deque
    from pathlib import Path
    from mktracker.detection.name_consensus import PlacementConsensus
    from mktracker.detection.name_model import NameModelReader
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import _fill_dark_scroll_gaps

    if not NameModelReader.available():
        pytest.skip("No local dark checkpoint configured")
    fixture_dir = Path(__file__).parent / "fixtures" / "video_analysis"
    middle = cv2.imread(str(fixture_dir / "dandelion-24p-scroll-middle.jpg"))
    tail = cv2.imread(str(fixture_dir / "dandelion-24p-scroll-tail.jpg"))
    assert middle is not None and tail is not None
    reader = NameModelReader()
    detector = RaceResultDetector()
    try:
        grid = detector.detect(middle, teams=True, model_only=True,
                               dark_model=reader, rank_only=True)
        votes = PlacementConsensus()
        votes.add(reader.read(middle, grid), frame_id=1)
        assert 24 not in dict(votes.placements())
        assert _fill_dark_scroll_gaps(
            votes, deque([(2, tail)], maxlen=8), set(), detector, reader)
        names = dict(votes.placements())
        assert names[23] == "SKaR"
        assert names[24] == "luce"
    finally:
        reader.close()


def test_model_rank_reader_corroborates_result_grids():
    from pathlib import Path
    from mktracker.detection.race_results import RaceResultDetector

    class RankReader:
        def predict_crops(self, crops):
            return [(str(index), .99) for index in range(1, len(crops) + 1)]

    fixture_dir = Path(__file__).parent / "fixtures" / "video_analysis"
    for filename, model in (("race-results-dark-24p.jpg", "dark_model"),
                            ("race-results-colored-12p-vy-tags.jpg", "color_model")):
        frame = cv2.imread(str(fixture_dir / filename))
        result = RaceResultDetector().detect(frame, teams=True, model_only=True,
                                             **{model: RankReader()})
        assert result is not None and result["type"] == "race"
        assert list(result["row_centers"]) == list(range(1, len(result["row_centers"]) + 1))


def test_three_team_dark_24p_result_uses_right_score_column(rank_ocr, monkeypatch):
    from pathlib import Path
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import has_race_point_differentials, has_result_table

    # EXwtxrNsdvE at 3:31; this room's 81px grid and right-side +points
    # differ from the bundled 77px dark-result fixtures.
    fixture = Path(__file__).parent / "fixtures" / "video_analysis" / "race-results-dark-3team-24p.jpg"
    frame = cv2.imread(str(fixture))
    reader = rank_ocr((1, None, 3, 4, 5, 6, 7, 8, 9, 10, None, None, 20, 20))
    result = RaceResultDetector().detect(frame, teams=True, model_only=True, rank_only=True,
                                         dark_model=reader)
    assert result is not None and result["type"] == "race"
    assert list(result["row_centers"]) == [*range(1, 13), 20]
    assert result["highlighted_rank"] == 20
    monkeypatch.setattr(RaceResultDetector, "detect", lambda *_args, **_kwargs: result)
    assert has_result_table(frame)
    assert has_race_point_differentials(frame)


def test_four_team_colored_24p_result_keeps_yellow_and_green_rows(rank_ocr):
    from pathlib import Path
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import _colored_room_size, has_race_point_differentials, has_result_table

    # t2MFiGRmP-g at 2:41: red, blue, yellow and green rows all contribute
    # to a 24-player result grid, but this top page alone cannot establish
    # room size: capture offsets also move 12-player tables horizontally.
    fixture = Path(__file__).parent / "fixtures" / "video_analysis" / "race-results-colored-4team-24p.jpg"
    frame = cv2.imread(str(fixture))
    result = RaceResultDetector().detect(frame, teams=True, model_only=True, rank_only=True,
                                         color_model=rank_ocr(range(1, 13)))
    assert result is not None and result["type"] == "race"
    assert list(result["row_centers"]) == list(range(1, 13))
    assert result["name_crop_x"][0] < .66
    assert result["grid_capacity"] is None
    assert _colored_room_size(result) == 12  # Minimum proven by visible ranks.
    assert has_result_table(frame)
    assert has_race_point_differentials(frame)


def test_cached_quarter_frame_fills_one_scrolling_24p_rank(rank_ocr):
    from collections import deque
    from pathlib import Path
    from mktracker.detection.name_consensus import PlacementConsensus
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import _fill_colored_scroll_gaps

    fixture = Path(__file__).parent / "fixtures" / "video_analysis" / "race-results-colored-4team-rank15.jpg"
    frame = cv2.imread(str(fixture))
    votes = PlacementConsensus()
    votes.add({"type": "race", "results": [(rank, f"Name{rank}")
                                          for rank in range(1, 25) if rank != 15]})

    class Reader(rank_ocr):
        calls = 0
        def read(self, frame, grid):
            self.calls += 1
            return {"type": "race", "results": [(15, "Monty Mole")],
                    "confidences": {15: 90}}

    reader = Reader((75, 16, 7, 18, 19, 20, 21, 22, 23, 244))
    buffer = deque([(1, frame)], maxlen=8)
    assert _fill_colored_scroll_gaps(votes, buffer, RaceResultDetector(), reader)
    assert dict(votes.placements())[15] == "Monty Mole"
    assert reader.calls == 1
    assert not _fill_colored_scroll_gaps(votes, buffer, RaceResultDetector(), reader)
    assert reader.calls == 1


def test_interleaved_sample_fills_a_twelve_player_name_gap():
    from collections import deque
    from types import SimpleNamespace

    from mktracker.detection.name_consensus import PlacementConsensus
    from mktracker.video_analysis import _fill_colored_scroll_gaps

    votes = PlacementConsensus()
    votes.add({"results": [(rank, f"Player {rank}") for rank in range(1, 13) if rank != 3]})
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    grid = {"type": "race", "row_centers": {3: 4}, "name_crop_x": (.68, .89)}
    detector = SimpleNamespace(detect=lambda *_args, **_kwargs: grid)
    reader = SimpleNamespace(read=lambda *_args: {"type": "race", "results": [(3, "TC JDC")]})

    assert _fill_colored_scroll_gaps(votes, deque([(1, frame)]), detector, reader)
    assert dict(votes.placements())[3] == "TC JDC"
    assert len(votes.placements()) == 12


def test_dark_quarter_frame_recovers_tail_before_recording_cuts_away(rank_ocr):
    from collections import deque
    from pathlib import Path
    from mktracker.detection.name_consensus import PlacementConsensus
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import _fill_dark_scroll_gaps

    # In the full 24p recording, ranks 23–24 are visible at 9:20.75 but the
    # next half-second sample has already scrolled past them.
    fixture = Path(__file__).parent / "fixtures" / "video_analysis" / "race-results-dark-24p-quarter-tail.jpg"
    frame = cv2.imread(str(fixture))
    votes = PlacementConsensus()
    votes.add({"type": "race", "results": [(rank, f"Name{rank}")
                                          for rank in range(1, 23)]})

    class Reader(rank_ocr):
        calls = 0
        def read(self, frame, grid):
            self.calls += 1
            return {"type": "race", "results": [(23, "SKaR"), (24, "luce")],
                    "confidences": {23: 95, 24: 95}}

    reader = Reader((*range(14, 25), None, None, None))
    examined = set()
    buffer = deque([(1, frame)], maxlen=8)
    assert _fill_dark_scroll_gaps(votes, buffer, examined, RaceResultDetector(), reader)
    assert dict(votes.placements())[23] == "SKaR"
    assert dict(votes.placements())[24] == "luce"
    assert not _fill_dark_scroll_gaps(votes, buffer, examined, RaceResultDetector(), reader)
    assert reader.calls == 1


def test_analysis_sequences_two_races_without_duplicate_finishes(video, tmp_path, monkeypatch):
    import mktracker.video_analysis as analysis
    monkeypatch.chdir(tmp_path)

    class Frames:
        index = -1
        def isOpened(self): return True
        def get(self, prop):
            return 2 if prop == cv2.CAP_PROP_FPS else 200
        def grab(self):
            self.index += 1
            return self.index < 200
        def retrieve(self):
            t = self.index / 2
            marker = 1 if 2 <= t < 5 else 3 if 60 <= t < 63 else 2 if 10 <= t < 12 or 80 <= t < 82 else 0
            return True, np.full((18, 32, 3), marker, np.uint8)
        def release(self): pass

    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda _: Frames())
    monkeypatch.setattr(analysis.TrackSelectDetector, "has_player_panel", lambda f: int(f[0, 0, 0]) in (1, 3))
    monkeypatch.setattr(analysis, "read_course", lambda f, reader=None: "Acorn Heights" if f[0, 0, 0] == 1 else "Peach Stadium")
    monkeypatch.setattr(analysis.RaceFinishDetector, "is_active", lambda self, f: f[0, 0, 0] == 2)
    monkeypatch.setattr(analysis, "has_result_table", lambda f: False)
    monkeypatch.setattr(analysis.RaceResultDetector, "has_race_results", lambda self, f: False)
    timeline = analysis.analyze_video(str(video))
    assert timeline.complete
    assert [(r.track, r.start, r.finish) for r in timeline.races] == [
        ("Acorn Heights", 2, 10), ("Peach Stadium", 60, 80)]
    assert VideoTimeline.load(str(video), 100) == timeline


@pytest.mark.parametrize("left", [.65, .68, .80])
def test_analysis_waits_for_scrolling_tail_after_repeated_twelve_rows(video, tmp_path, monkeypatch, left):
    """The first twelve supported names must not hide the rest of a 24p board."""
    import mktracker.video_analysis as analysis
    monkeypatch.chdir(tmp_path)

    class Frames:
        index = -1
        def isOpened(self): return True
        def get(self, prop): return 2 if prop == cv2.CAP_PROP_FPS else 24
        def grab(self):
            self.index += 1
            return self.index < 24
        def retrieve(self):
            return True, np.full((18, 32, 3), int(self.index >= 12), np.uint8)
        def release(self): pass

    class Reader:
        disabled = False
        @staticmethod
        def available(): return True
        @staticmethod
        def color_available(): return True
        def __init__(self, **kwargs): pass
        def read(self, frame, result): return result
        def close(self): pass

    def detect(_self, frame, **kwargs):
        ranks = range(13, 25) if frame[0, 0, 0] else range(1, 13)
        return {"type": "race", "results": [(rank, f"Player{rank:02d}") for rank in ranks],
                "row_centers": {rank: rank * 30 for rank in ranks},
                "name_crop_x": (left, left + .15),
                "confidences": {rank: 99 for rank in ranks}}

    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda _: Frames())
    monkeypatch.setattr(analysis, "NameModelReader", Reader)
    monkeypatch.setattr(analysis.TrackSelectDetector, "has_player_panel", lambda _: False)
    monkeypatch.setattr(analysis, "read_race_start_card_model", lambda *_: None)
    monkeypatch.setattr(analysis.RaceFinishDetector, "is_active", lambda *_: False)
    monkeypatch.setattr(analysis, "has_race_point_differentials", lambda _: True)
    monkeypatch.setattr(analysis.RaceResultDetector, "detect", detect)
    monkeypatch.setattr(analysis, "_fill_colored_scroll_gaps", lambda *_: False)
    timeline = analysis.analyze_video(str(video))
    assert timeline.complete
    assert timeline.races[0].placements == [[rank, f"Player{rank:02d}"] for rank in range(1, 25)]


def test_analysis_starts_next_race_from_trained_countdown_course_card(
    video, tmp_path, monkeypatch,
):
    import mktracker.video_analysis as analysis

    monkeypatch.chdir(tmp_path)

    class Frames:
        index = -1

        def isOpened(self): return True
        def get(self, prop):
            return 2 if prop == cv2.CAP_PROP_FPS else 160
        def grab(self):
            self.index += 1
            return self.index < 160
        def retrieve(self):
            t = self.index / 2
            marker = 2 if 5 <= t < 6 else 3 if 30 <= t < 31 else 0
            return True, np.full((18, 32, 3), marker, np.uint8)
        def release(self): pass

    class Reader:
        disabled = False

        @staticmethod
        def available(): return True
        @staticmethod
        def color_available(): return False
        def close(self): pass

    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda _: Frames())
    monkeypatch.setattr(analysis, "NameModelReader", Reader)
    monkeypatch.setattr(analysis.TrackSelectDetector, "has_player_panel",
                        lambda _frame: False)
    monkeypatch.setattr(analysis, "read_race_start_card_model",
                        lambda frame, _reader: (
                            ("SNES Ghost Valley 2", .99)
                            if frame[0, 0, 0] == 3 else None))
    monkeypatch.setattr(analysis.RaceFinishDetector, "is_active",
                        lambda _self, frame: frame[0, 0, 0] == 2)
    monkeypatch.setattr(analysis.RaceResultDetector, "detect",
                        lambda *_args, **_kwargs: None)
    timeline = analysis.analyze_video(str(video))
    assert [(race.track, race.start, race.finish) for race in timeline.races] == [
        ("Unknown course", 0, 5),
        ("SNES Ghost Valley 2", 30, None),
    ]


def test_cancelled_analysis_is_not_marked_complete(video, tmp_path, monkeypatch):
    from mktracker.video_analysis import analyze_video
    monkeypatch.chdir(tmp_path)
    timeline = analyze_video(str(video), cancelled=lambda: True)
    assert not timeline.complete


def test_short_result_clip_creates_review_race_without_finish(video, tmp_path, monkeypatch):
    """A downloaded result-only clip has no finish banner to anchor a race."""
    from types import SimpleNamespace
    import mktracker.video_analysis as analysis

    monkeypatch.chdir(tmp_path)
    class Frames:
        index = -1
        def isOpened(self): return True
        def get(self, prop):
            return 10 if prop == cv2.CAP_PROP_FPS else 80 if prop == cv2.CAP_PROP_FRAME_COUNT else 0
        def grab(self):
            self.index += 1
            return self.index < 40
        def retrieve(self): return True, np.full((180, 320, 3), 120, np.uint8)
        def release(self): pass

    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda _: Frames())
    monkeypatch.setattr(analysis.RaceFinishDetector, "is_active", lambda self, _: False)
    monkeypatch.setattr(analysis.TrackSelectDetector, "has_player_panel", lambda _: False)
    monkeypatch.setattr(analysis, "has_result_table", lambda _: True)
    monkeypatch.setattr(analysis, "has_race_point_differentials", lambda _: True)
    monkeypatch.setattr(analysis, "RaceResultDetector", lambda: SimpleNamespace(
        detect=lambda frame, teams: {"type": "race", "results": [(1, "Player1"), (2, "Player2")]}))
    monkeypatch.setattr(analysis.NameModelReader, "available", lambda: False)

    timeline = analysis.analyze_video(str(video))
    assert timeline.complete
    assert timeline.duration == pytest.approx(4)
    assert len(timeline.races) == 1
    assert timeline.races[0].finish is None
    assert timeline.races[0].results is not None
    assert timeline.races[0].placements == [[1, "Player1"], [2, "Player2"]]


def test_background_analysis_updates_window(video, tmp_path, monkeypatch):
    import time
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("mktracker.ui.main_window.enumerate_sources", lambda: [])
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    try:
        for _ in range(500):
            time.sleep(.02)
            app.processEvents()
            if not window._analysis_thread.isRunning():
                break
        app.processEvents()
        assert not window._analysis_thread.isRunning()
        assert window._timeline.complete
        assert window._analysis_progress.value() == 1000
        assert "Analysis complete" in window._analysis_progress.format()
        assert window._mode_combo.isEnabled()
        assert window._analyze_btn.isEnabled()
        assert "Analysis complete" in window._analysis_status.text()
    finally:
        window.close()


def test_analysis_progress_uses_video_time_and_resets_for_new_file(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    try:
        window._timeline.analyzed_until = 1
        window._on_video_progress(window._timeline)
        assert window._analysis_progress.value() == 250
        window._timeline.complete = True
        window._on_video_progress(window._timeline)
        assert window._analysis_progress.value() == 1000
        other = tmp_path / "other.mp4"
        other.write_bytes(video.read_bytes())
        assert window.open_video(str(other))
        assert window._analysis_progress.value() == 0
        window._on_video_analysis_failed("Test failure")
        assert "Analysis failed" in window._analysis_progress.format()
    finally:
        window.close()


def test_live_and_review_tabs_keep_independent_sources_and_modes(video, tmp_path, monkeypatch):
    from unittest.mock import Mock
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("mktracker.ui.main_window.enumerate_sources", lambda: [])
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    try:
        assert window._main_tabs.currentWidget() is window._video_review_tab
        assert window._video_review_tab.isAncestorOf(window._timeline_list)
        assert window._video_review_tab.isAncestorOf(window._play_btn)
        assert window._live_view_tab.isAncestorOf(window._combo)
        assert not window._live_view_tab.isAncestorOf(window._timeline_list)
        window._timeline.races = [VideoRace(1, "Acorn Heights", finish=2)]
        window._render_video_timeline()
        timeline = window._timeline
        window._seek_video(1)
        position = window._capture.position
        window._toggle_playback()
        window._main_tabs.setCurrentWidget(window._live_view_tab)
        assert window._paused
        app.processEvents()
        window._mode_combo.setCurrentText("Time Trial")
        assert window._review_mode_combo.currentText() == "Custom Room"
        live = Mock()
        live.read_frame.return_value = np.full((180, 320, 3), 220, np.uint8)
        window._live_capture = live
        window._sources = [{"index": 2, "label": "Test capture"}]
        window._on_source_changed(0)
        for _ in range(100):
            QTest.qWait(10)
            window._update_live_frame()
            if window._live_last_frame is not None:
                break
        live.open.assert_called_once_with(2)
        window._update_live_frame()
        assert window._capture.position == position
        assert window._timeline is timeline
        assert window._timeline_list.count() == 2
        assert window._live_last_frame.mean() == 220
        window._main_tabs.setCurrentWidget(window._video_review_tab)
        assert window._capture.position == position
        assert window._paused
        # Opening another recording must not reset an ongoing live match.
        reset = Mock(side_effect=AssertionError("Video review reset live state"))
        window._state_machine.reset = reset
        assert window.open_video(str(video))
        reset.assert_not_called()
    finally:
        window.close()


def test_refresh_names_updates_visible_results_without_rescanning(video, tmp_path, monkeypatch):
    import time
    monkeypatch.chdir(tmp_path)
    timeline = VideoTimeline.create(str(video), 4)
    timeline.races = [VideoRace(1, "Acorn Heights", finish=2, results=3)]
    timeline.complete = True
    timeline.save()
    calls = []
    def refreshed(timeline, *, progress, cancelled):
        calls.append(timeline.source)
        timeline.races[0].placements = [[1, "Player1"], [2, "Player2"]]
        timeline.save()
        progress(timeline)
    monkeypatch.setattr("mktracker.ui.main_window.refresh_names", refreshed)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    window.show()
    app.processEvents()
    try:
        position = window._capture.position
        QTest.mouseClick(window._refresh_names_btn, Qt.MouseButton.LeftButton)
        for _ in range(300):
            time.sleep(.01)
            app.processEvents()
            if window._analysis_thread and not window._analysis_thread.isRunning():
                break
        app.processEvents()
        assert calls == [str(video.resolve())]
        assert window._timeline.races[0].start == 1
        assert window._capture.position == position
        assert window._names_list.item(0).text() == "1. Player1"
        assert window._names_list.item(1).text() == "2. Player2"
        assert window._analysis_progress.value() == 1000
        assert "Names refreshed" in window._analysis_progress.format()
        assert window._refresh_names_btn.isEnabled()
    finally:
        window.close()


def test_name_refresh_waits_through_one_misclassified_standings_frame(video, tmp_path, monkeypatch):
    from unittest.mock import Mock
    import mktracker.video_analysis as analysis
    monkeypatch.chdir(tmp_path)
    timeline = VideoTimeline.create(str(video), 20)
    timeline.races = [VideoRace(0, "Course", finish=0)]
    class Capture:
        frame = 0
        def isOpened(self): return True
        def get(self, prop): return 4
        def set(self, *args): return True
        def read(self):
            self.frame += 1
            return True, np.full((18, 32, 3), self.frame, np.uint8)
        def release(self): pass
    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda _: Capture())
    monkeypatch.setattr(analysis, "has_result_table", lambda _: True)
    monkeypatch.setattr(analysis.NameModelReader, "available", lambda: False)
    partial = {"type": "race", "results": [(1, "Player1")], "confidences": {1: 90}}
    full = {"type": "race", "results": [(1, "Player1"), (2, "Player2")], "confidences": {1: 90, 2: 90}}
    overall = {"type": "overall", "results": [(1, "Wrong standings order")]}
    detector = Mock()
    detector.detect.side_effect = [partial, overall, full, full, overall, overall, overall]
    monkeypatch.setattr(analysis, "RaceResultDetector", lambda: detector)
    analysis.refresh_names(timeline)
    assert timeline.races[0].placements == [[1, "Player1"], [2, "Player2"]]
    assert timeline.races[0].placement_evidence["2"]["frames"] == 2
    assert detector.detect.call_count == 7


def test_refresh_names_reads_result_only_clip(video, tmp_path, monkeypatch):
    import mktracker.video_analysis as analysis
    monkeypatch.chdir(tmp_path)
    timeline = VideoTimeline.create(str(video), 4)
    timeline.races = [VideoRace(0, "Result clip", results=1.5)]
    samples = []
    def sample(cap, start, end, *, cancelled):
        samples.append((start, end))
        for t in (1.5, 2.0):
            yield t, np.full((180, 320, 3), 120, np.uint8)
    monkeypatch.setattr(analysis, "_sample_window", sample)
    monkeypatch.setattr(analysis, "has_result_table", lambda _: True)
    monkeypatch.setattr(analysis.TrackSelectDetector, "has_player_panel", lambda _: False)
    monkeypatch.setattr(analysis.RaceResultDetector, "detect", lambda self, frame, teams: {
        "type": "race", "results": [(1, "Player1"), (2, "Player2")]})
    monkeypatch.setattr(analysis.NameModelReader, "available", lambda: False)

    analysis.refresh_names(timeline)
    assert samples == [(1.0, 4)]
    assert timeline.races[0].finish is None
    assert timeline.races[0].placements == [[1, "Player1"], [2, "Player2"]]


def test_refresh_names_preserves_saved_evidence_if_model_cannot_read_board(video, tmp_path, monkeypatch):
    import mktracker.video_analysis as analysis

    monkeypatch.chdir(tmp_path)
    timeline = VideoTimeline.create(str(video), 4)
    saved = VideoRace(0, "Result clip", results=1.5, placements=[[1, "Player1"]],
                      placement_evidence={"1": {"status": "confirmed", "frames": 2}},
                      team_colors={"1": "red"}, result_format="team")
    timeline.races = [saved]
    monkeypatch.setattr(analysis, "_read_result_frame", lambda *args: None)
    monkeypatch.setattr(analysis.TrackSelectDetector, "has_player_panel", lambda _frame: False)

    analysis.refresh_names(timeline)

    assert timeline.races == [saved]


def test_review_displays_frame_agreement_and_uncertainty(video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(video))
    try:
        window._timeline.races = [VideoRace(0, "Course", placements=[[1, "Player1"], [2, "Player2"]],
            placement_evidence={"1": {"status": "confirmed", "frames": 5, "agreement": 1, "spelling_agreement": .9},
                                "2": {"status": "review", "frames": 2, "agreement": .55, "spelling_agreement": .5}})]
        window._render_video_timeline()
        assert window._names_list.item(0).text() == "1. Player1"
        assert window._names_list.item(1).text().endswith("[review]")
        assert "5 frames" in window._names_list.item(0).toolTip()
        assert "1/2 corroborated" in window._names_group.title()
        window._timeline.save()
        loaded = VideoTimeline.load(str(video), 4)
        assert loaded.races[0].placement_evidence["1"]["frames"] == 5
    finally:
        window.close()
