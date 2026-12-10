"""Model reading on a real custom-room settings card."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from mktracker.detection.match_settings import MatchSettings, MatchSettingsDetector
from mktracker.detection.name_model import NameModelReader


_FRAME = Path(__file__).parent / "fixtures" / "match_settings" / "12p-first-frame.jpg"
_BRIGHT_SKY = "12p-capture-bright-sky.jpg"
_BRIGHT_SKY_VOD = "12p-vod-sep21-bright-sky.jpg"
_UNCONFIRMED = "12p-capture-without-confirmation.jpg"
_EXPECTED = MatchSettings("150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")


def test_settings_model_path_parses_six_values():
    class Reader:
        disabled = False

        def predict_crops(self, crops):
            if len(crops) == 1:
                return [("The rules have been decided!", .99)]
            assert len(crops) == 6
            return [(value, .99) for value in
                    ("150cc", "Two Teams", "Normal.", "No COM", "12 Races", "10 seconds")]

    frame = cv2.imread(str(_FRAME))
    assert MatchSettingsDetector(Reader()).detect(frame) == _EXPECTED


@pytest.mark.parametrize("filename,bounds", [
    (_BRIGHT_SKY, (337, 310, 1228, 625)),
    (_BRIGHT_SKY_VOD, (348, 311, 1211, 610)),
])
def test_bright_sky_capture_reaches_rules_ocr(screenshot_ocr, filename, bounds):
    frame = cv2.imread(str(_FRAME.parent / filename))
    # Align the observed white settings panel to the OCR reference. The sky
    # touches the outer rim but stays clear of these rows.
    x, y, width, height = bounds
    sx, sy = 1217 / width, 617 / height
    matrix = np.float32([[sx, 0, 353 - x * sx], [0, sy, 313 - y * sy]])
    reference = cv2.warpAffine(frame, matrix, (1920, 1080))
    reader = screenshot_ocr(
        reference,
        (320, [((653, 1015, 1402, 1064), "The rules have been decided!")]),
        (320, [
            ((960, 378, 1459, 454), "150cc"),
            ((960, 459, 1459, 540), "Two Teams"),
            ((960, 540, 1459, 621), "Normal."),
            ((960, 621, 1459, 702), "NoCOM"),
            ((960, 702, 1459, 783), "12 Races"),
            ((960, 783, 1459, 864), "10 seconds"),
        ]),
    )
    assert MatchSettingsDetector(reader).detect(frame) == _EXPECTED
    reader.assert_finished()


@pytest.mark.ocr_inference
@pytest.mark.parametrize("filename,expected", [
    ("12p-first-frame.jpg", _EXPECTED),
    ("12p-capture-leading-digit.png", _EXPECTED),
    (_BRIGHT_SKY, _EXPECTED),
    (_BRIGHT_SKY_VOD, _EXPECTED),
    (_UNCONFIRMED, None),
])
@pytest.mark.parametrize("variant", ["original", "720p", "side_padding", "top_padding", "recompressed"])
def test_local_model_reads_real_settings_card(filename, expected, variant):
    frame = cv2.imread(str(_FRAME.parent / filename))
    if variant == "720p":
        frame = cv2.resize(frame, (1280, 720))
    elif variant == "side_padding":
        frame = cv2.copyMakeBorder(frame, 0, 0, 160, 40, cv2.BORDER_CONSTANT)
    elif variant == "top_padding":
        frame = cv2.copyMakeBorder(frame, 90, 10, 0, 0, cv2.BORDER_CONSTANT)
    elif variant == "recompressed":
        _, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    reader = NameModelReader()
    try:
        assert MatchSettingsDetector(reader).detect(frame) == expected
        assert not reader.disabled
    finally:
        reader.close()


@pytest.mark.parametrize("filename", ["12p-first-frame.jpg", "12p-capture-leading-digit.png", _BRIGHT_SKY])
def test_unconfirmed_card_does_not_start_match(filename):
    frame = cv2.imread(str(_FRAME.parent / filename))
    frame[990:] = 0  # Card alone, without the rules-decided confirmation.

    class Reader:
        disabled = False

        def predict_crops(self, crops):
            assert len(crops) == 1
            return [("", 0)]

    assert MatchSettingsDetector(Reader()).detect(frame) is None


@pytest.mark.parametrize("filename", [
    "bad_gameplay_naples.png", "bad_player_list_06.png",
    "bad_twoteams_midrace_standings.png", "12p-vod-final.jpg",
])
def test_other_screens_are_rejected_before_ocr(filename):
    frame = cv2.imread(str(_FRAME.parents[1] / "match_results" / filename))

    class Reader:
        disabled = False

        def predict_crops(self, crops):
            pytest.fail("Non-settings screen reached rules OCR")

    assert MatchSettingsDetector(Reader()).detect(frame) is None
