"""Model reading on a real custom-room settings card."""
from pathlib import Path

import cv2
import pytest

from mktracker.detection.match_settings import MatchSettings, MatchSettingsDetector
from mktracker.detection.name_model import NameModelReader


_FRAME = Path(__file__).parent / "fixtures" / "match_settings" / "12p-first-frame.jpg"
_EXPECTED = MatchSettings("150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")


def test_settings_model_path_parses_six_values_without_tesseract(monkeypatch):
    import pytesseract

    class Reader:
        disabled = False

        def predict_crops(self, crops):
            if len(crops) == 1:
                return [("The rules have been decided!", .99)]
            assert len(crops) == 6
            return [(value, .99) for value in
                    ("150cc", "Two Teams", "Normal.", "No COM", "12 Races", "10 seconds")]

    monkeypatch.setattr(pytesseract, "image_to_string",
                        lambda *args, **kwargs: pytest.fail("Settings OCR called Tesseract"))
    frame = cv2.imread(str(_FRAME))
    assert MatchSettingsDetector(Reader()).detect(frame) == _EXPECTED


@pytest.mark.skipif(not NameModelReader.available(), reason="Optional local model is unavailable")
@pytest.mark.parametrize("filename", ["12p-first-frame.jpg", "12p-capture-leading-digit.png"])
@pytest.mark.parametrize("variant", ["original", "720p", "side_padding", "top_padding", "recompressed"])
def test_local_model_reads_real_settings_card(filename, variant):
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
        assert MatchSettingsDetector(reader).detect(frame) == _EXPECTED
    finally:
        reader.close()


@pytest.mark.parametrize("filename", ["12p-first-frame.jpg", "12p-capture-leading-digit.png"])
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
