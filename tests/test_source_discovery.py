"""Source discovery must never start a webcam or choose one automatically."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace
from unittest.mock import Mock

from PySide6.QtWidgets import QApplication

from mktracker.capture import video_source
from mktracker.ui.main_window import MainWindow


def test_discovery_reads_metadata_without_opening_devices(monkeypatch):
    cameras = Mock(return_value=[
        SimpleNamespace(index=0, name="Webcam", path="webcam"),
        SimpleNamespace(index=2, name="Capture card", path="capture"),
    ])
    monkeypatch.setattr(video_source, "enumerate_cameras", cameras)
    monkeypatch.setattr(video_source, "supported_backends", (video_source._CAPTURE_BACKEND,))
    opened = Mock(side_effect=AssertionError("Discovery opened a camera"))
    monkeypatch.setattr(video_source.cv2, "VideoCapture", opened)
    assert video_source.enumerate_sources() == [
        {"index": 0, "label": "Webcam", "path": "webcam"},
        {"index": 2, "label": "Capture card", "path": "capture"},
    ]
    cameras.assert_called_once_with(video_source._CAPTURE_BACKEND)
    opened.assert_not_called()


def test_unsupported_discovery_never_falls_back_to_camera_probing(monkeypatch):
    monkeypatch.setattr(video_source, "supported_backends", ())
    cameras = Mock(side_effect=AssertionError("Unsupported discovery attempted camera probing"))
    monkeypatch.setattr(video_source, "enumerate_cameras", cameras)
    assert video_source.enumerate_sources() == []
    cameras.assert_not_called()


def test_startup_and_refresh_require_an_explicit_source_selection(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    sources = [
        {"index": 0, "label": "Webcam", "path": "webcam"},
        {"index": 2, "label": "Capture card", "path": "capture"},
    ]
    monkeypatch.setattr("mktracker.ui.main_window.enumerate_sources", lambda: list(sources))
    opened = Mock(side_effect=AssertionError("Startup opened a camera"))
    monkeypatch.setattr(video_source.cv2, "VideoCapture", opened)
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    select = Mock(return_value=None)
    monkeypatch.setattr(window._live_reader, "open", select)
    try:
        app.processEvents()
        assert window._combo.currentIndex() == -1
        assert window._combo.placeholderText() == "Select a video source…"
        window._refresh_sources()
        app.processEvents()
        select.assert_not_called()
        opened.assert_not_called()
        # Select the capture card; the webcam is never opened first.
        window._combo.setCurrentIndex(1)
        select.assert_called_once_with(window._live_capture, 2)
        window._refresh_sources()
        assert window._combo.currentIndex() == 1
        assert select.call_count == 1
        # Removal clears the selection instead of choosing the remaining webcam.
        sources.pop()
        window._refresh_sources()
        assert window._combo.currentIndex() == -1
        assert select.call_count == 1
        opened.assert_not_called()
    finally:
        window.close()
