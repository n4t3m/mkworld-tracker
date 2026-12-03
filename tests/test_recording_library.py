"""Saved recording folders and batch processing through Video Review."""
from __future__ import annotations

import os
from time import sleep

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from mktracker.detection.hit_events import HIT_SCAN_VERSION
from mktracker.recording_library import analyze_library_recording, discover_recordings
from mktracker.ui.main_window import MainWindow
from mktracker.ui.recording_library import RecordingLibraryDialog
from mktracker.video_timeline import TEAM_SCAN_VERSION, VideoRace, VideoTimeline


def _wait_until(ready):
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: loop.quit() if ready() else None)
    poll.start(10)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    deadline.start(5000)
    if not ready():
        loop.exec()
    poll.stop()
    deadline.stop()
    assert ready()


def test_discovery_recurses_deduplicates_and_reports_missing_folders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "recordings"
    nested = root / "event"
    nested.mkdir(parents=True)
    recording = nested / "Race.MP4"
    recording.touch()
    other = root / "another.mkv"
    other.touch()
    (root / "ignore.txt").touch()
    missing = tmp_path / "offline"
    timeline = VideoTimeline.create(str(recording), 10)
    timeline.complete = True
    timeline.team_scan_version = TEAM_SCAN_VERSION
    timeline.hit_scan_version = HIT_SCAN_VERSION
    board = [[rank, f"Racer {rank}"] for rank in range(1, 13)]
    timeline.races = [VideoRace(0, results=5, placements=board,
                                preview_players=[row[1] for row in board])]
    timeline.save()

    rows, unavailable = discover_recordings([root, nested, missing])
    assert {row.path: (row.status, row.results) for row in rows} == {
        recording: ("Analysis saved", "1/1 complete"),
        other: ("Not analyzed", "—"),
    }
    assert unavailable == [missing]


def test_batch_reuses_complete_timelines_and_analyzes_other_recordings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cached = tmp_path / "cached.mp4"
    cached.touch()
    pending = tmp_path / "pending.mp4"
    pending.touch()
    timeline = VideoTimeline.create(str(cached), 10)
    timeline.complete = True
    timeline.save()
    analyzed = []
    followups = []

    def analyze(source, **_kwargs):
        analyzed.append(source)
        return VideoTimeline.create(source, 11)

    monkeypatch.setattr("mktracker.recording_library.analyze_video", analyze)
    monkeypatch.setattr("mktracker.recording_library.finish_video_analysis",
                        lambda timeline, **_kwargs: followups.append(timeline.source))
    monkeypatch.setattr("mktracker.recording_library.scan_results_checks", lambda *_a, **_kw: False)
    assert analyze_library_recording(cached).duration == 10
    assert analyze_library_recording(pending).duration == 11
    assert analyzed == [str(pending)]
    assert followups == [str(cached), str(pending)]


def test_video_review_library_saves_folders_and_batches_without_switching_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings_path = str(tmp_path / "app.ini")
    settings = QSettings(settings_path, QSettings.Format.IniFormat)
    monkeypatch.setattr("mktracker.ui.main_window.RecordingLibraryDialog",
                        lambda parent, **kwargs: RecordingLibraryDialog(parent, settings=settings, **kwargs))
    monkeypatch.setattr("mktracker.ui.main_window.enumerate_sources", lambda: [])
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda *_args, **_kwargs: None)

    folder = tmp_path / "recordings"
    folder.mkdir()
    first = folder / "first.mp4"
    writer = cv2.VideoWriter(str(first), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    for shade in range(135, 155):
        writer.write(np.full((180, 320, 3), shade, np.uint8))
    writer.release()
    bad = folder / "invalid.mp4"
    bad.touch()
    last = folder / "other.mp4"
    last.touch()

    visited = []

    def analyze(path, **_kwargs):
        visited.append(path)
        if path == bad:
            raise ValueError("Unreadable recording")
        timeline = VideoTimeline.create(str(path), 2)
        timeline.complete = True
        timeline.hit_scan_version = HIT_SCAN_VERSION
        if path == first:
            timeline.rules_teams = "Two Teams"
            timeline.races = [VideoRace(0, "Acorn Heights", finish=.5, results=1,
                                        placements=[[1, "First Player"]])]
        timeline.save()
        return timeline

    monkeypatch.setattr("mktracker.ui.recording_library.analyze_library_recording", analyze)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: str(folder))
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(first))
    try:
        window.show()
        next(button for button in window._video_review_tab.findChildren(QPushButton)
             if button.text() == "Recording Library…").click()
        library = window._recording_library
        _wait_until(lambda: library.add_button.isEnabled())
        library.add_button.click()
        _wait_until(lambda: library.recordings.topLevelItemCount() == 3 and library.add_button.isEnabled())
        capture = window._capture
        live_state = window._state_machine.state
        library.recordings.selectAll()
        library.analyze_button.click()
        _wait_until(lambda: not library.batch_running)
        assert set(visited) == {first, bad, last}
        assert window._capture is capture and capture.file_path == str(first)
        assert window._state_machine.state == live_state
        assert window._timeline.complete
        assert "3/3 processed, 1 failed" in library.status.text()
        library.recordings.clearSelection()
        item = next(library.recordings.topLevelItem(index)
                    for index in range(library.recordings.topLevelItemCount())
                    if library.recordings.topLevelItem(index).text(0) == first.name)
        item.setSelected(True)
        assert item.text(3) == "1 to check"
        race = library.races.topLevelItem(0)
        assert "room size unknown" in race.text(1)
        assert race.text(3) == "1 to check"
        race.setSelected(True)
        library.open_race_button.click()
        assert window._capture is capture and window._paused
        assert 0.95 <= window._review_seconds <= 1.05
        assert "Race 1" in window._names_group.title()

        reopened = RecordingLibraryDialog(window, can_analyze=lambda: True,
                                          settings=QSettings(settings_path, QSettings.Format.IniFormat))
        assert reopened.folders.item(0).text() == str(folder)
        reopened.folders.setCurrentRow(0)
        reopened.remove_button.click()
        _wait_until(lambda: reopened.refresh_button.isEnabled())
        assert reopened.folders.count() == 0 and first.is_file()
        reopened.close()
    finally:
        window.close()
        app.processEvents()


def test_stopping_batch_keeps_queued_recordings_unprocessed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = QApplication.instance() or QApplication([])
    directory = tmp_path / "recordings"
    directory.mkdir()
    for filename in ("one.mp4", "two.mp4"):
        (directory / filename).touch()
    settings = QSettings(str(tmp_path / "batch.ini"), QSettings.Format.IniFormat)
    dialog = RecordingLibraryDialog(None, can_analyze=lambda: True, settings=settings)
    started = []

    def analyze(path, *, cancelled, **_kwargs):
        started.append(path)
        while not cancelled():
            sleep(.01)
        return VideoTimeline.create(str(path), 10)

    monkeypatch.setattr("mktracker.ui.recording_library.analyze_library_recording", analyze)
    try:
        dialog.add_folder(directory)
        _wait_until(lambda: dialog.recordings.topLevelItemCount() == 2 and dialog.refresh_button.isEnabled())
        dialog.recordings.selectAll()
        dialog.analyze_button.click()
        _wait_until(lambda: bool(started))
        dialog.cancel_button.click()
        _wait_until(lambda: not dialog.batch_running)
        assert len(started) == 1
        assert "Batch stopped" in dialog.status.text()
        assert dialog.recordings.topLevelItem(1).text(1) == "Not run"
    finally:
        dialog.shutdown()
        _wait_until(lambda: not dialog.batch_running and dialog._scan is None)
        dialog.close()
        app.processEvents()
