"""Lap/checkpoint fractions from recorded single-player HUDs."""
import os
import json
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from mktracker.detection.hud_laps import HudLapReader
from mktracker.ui.main_window import MainWindow


FIXTURES = Path(__file__).parent / "fixtures"
VOD_CASES = json.loads((FIXTURES / "hud_laps" / "labels.json").read_text())


def _crop_frame(name: str) -> np.ndarray:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    crop = cv2.imread(str(FIXTURES / "hud_coins" / name))
    assert crop is not None
    frame[940:, :480] = crop
    return frame


@pytest.mark.parametrize("case", VOD_CASES, ids=lambda case: case["image"])
def test_held_out_four_five_six_section_crops(case):
    crop = cv2.imread(str(FIXTURES / "hud_laps" / case["image"]))
    assert crop is not None
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[940:, :480] = crop
    reader = HudLapReader()
    assert reader.read(frame) == (case["current"], case["total"])
    assert reader.read(cv2.resize(frame, (960, 540))) == (case["current"], case["total"])


@pytest.mark.parametrize("case", VOD_CASES, ids=lambda case: case["image"])
@pytest.mark.parametrize("padding", [(0, 0, 160, 40), (90, 10, 0, 0), (37, 83, 71, 23)])
def test_recorded_lap_fraction_with_asymmetric_padding(case, padding):
    crop = cv2.imread(str(FIXTURES / "hud_laps" / case["image"]))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[940:, :480] = crop
    assert HudLapReader().read(cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)) == (
        case["current"], case["total"])


@pytest.mark.parametrize("names,expected", [
    ("oct-75 oct-85 oct-91 oct-97 oct-109 oct-310 oct-320 oct-510 oct-530 oct-550 sep-90 sep-105 sep-120 sep-345 sep-360 sep-375", (1, 3)),
    ("oct-139 oct-148 oct-330 oct-350 oct-555.3 oct-555.6 oct-560 oct-570 sep-135 sep-150 sep-165 sep-180", (2, 3)),
    ("oct-169 oct-184 oct-200 oct-370 oct-390 oct-620 oct-850 sep-195 sep-210 sep-225 sep-240", (3, 3)),
    ("oct-210 oct-430 oct-460 sep-75 sep-255 sep-270 sep-285 sep-300 sep-315 sep-330", None),
])
def test_held_out_coin_crops_also_show_lap(names, expected):
    reader = HudLapReader()
    for name in names.split():
        assert reader.read(_crop_frame(name + ".png")) == expected, name


@pytest.mark.parametrize("name,expected", [
    ("bad_gameplay_lava", (2, 3)),
    ("bad_gameplay_desert", (3, 3)),
    ("bad_gameplay_spaceport", (2, 6)),
    ("bad_gameplay_yellow_road", (4, 6)),
    ("bad_results", None),
    ("bad_track_select", None),
])
def test_full_capture_frames(name, expected):
    frame = cv2.imread(str(FIXTURES / "race_finish" / f"{name}.png"))
    assert frame is not None
    assert HudLapReader().read(frame) == expected


def test_neutral_five_checkpoint_countdown():
    frame = cv2.imread(str(FIXTURES / "video_analysis" /
                           "race-start-course-card-24p.jpg"))
    assert HudLapReader().read(frame) == (1, 5)


def test_non_race_screens_do_not_gain_laps():
    reader = HudLapReader()
    for folder in ("track_select", "player_reader", "race_results", "team_results"):
        for path in (FIXTURES / folder).glob("*"):
            if path.suffix.lower() in (".png", ".jpg"):
                frame = cv2.imread(str(path))
                assert reader.read(frame) is None, path


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (960, 540)])
@pytest.mark.parametrize("padding", [(0, 0, 40, 40), (60, 60, 0, 0),
                                     (37, 83, 71, 23)])
def test_capture_padding_and_resizing(size, padding):
    frame = cv2.imread(str(FIXTURES / "race_finish" / "bad_gameplay_spaceport.png"))
    padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(padded, size)
    assert HudLapReader().read(resized) == (2, 6)


def test_missing_and_ambiguous_hud():
    reader = HudLapReader()
    for frame in (None, np.empty((0, 0, 3), np.uint8),
                  np.zeros((1080, 1920, 3), np.uint8),
                  np.full((1080, 1920, 3), 255, np.uint8)):
        assert reader.read(frame) is None
    covered = _crop_frame("oct-75.png")
    covered[965:1045, 95:150] = 0  # Hide the coin icon used as the HUD anchor.
    assert reader.read(covered) is None


def test_lap_display_updates_on_direct_seeks_and_mode_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda self, **kwargs: None)
    path = tmp_path / "laps.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (1920, 1080))
    assert writer.isOpened()
    for name in ("oct-75.png", "oct-139.png", "oct-169.png", "oct-210.png"):
        for _ in range(4):
            writer.write(_crop_frame(name))
    writer.release()
    app = QApplication.instance() or QApplication([])
    window = MainWindow(initial_video=str(path))
    try:
        assert window._review_laps.text() == "Lap / checkpoint: 1/3"
        for seconds, value in [(2, "3/3"), (3, "—"), (1, "2/3"), (0, "1/3")]:
            window._seek_video(seconds)
            assert window._review_laps.text() == f"Lap / checkpoint: {value}"
        window._review_mode_combo.setCurrentText("Time Trial")
        assert window._review_laps.text() == "Lap / checkpoint: —"
        window._review_mode_combo.setCurrentText("Custom Room")
        assert window._review_laps.text() == "Lap / checkpoint: 1/3"
    finally:
        window.close()
