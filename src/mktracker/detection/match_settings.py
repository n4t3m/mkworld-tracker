from __future__ import annotations

import dataclasses
import difflib
import re

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
from mktracker.detection.local_text import predict_local_crops

# Centre of the screen must be bright (the white settings card).
_CENTER_ROI = (0.20, 0.25, 0.80, 0.85)
_CENTER_BRIGHTNESS_MIN = 150

_MATCH_CUTOFF = 0.5

# Valid values for each setting.
_VALID_CLASSES = ("50cc", "100cc", "150cc")
_VALID_TEAMS = ("No Teams", "Two Teams", "Three Teams", "Four Teams")
_VALID_ITEMS = ("Normal", "Frantic", "Custom Items", "Mushrooms Only")
_VALID_COM = ("No COM", "Easy", "Normal", "Hard")
_VALID_INTERMISSION = ("10 seconds", "One minute")

@dataclasses.dataclass(frozen=True)
class MatchSettings:
    cc_class: str
    teams: str
    items: str
    com_difficulty: str
    race_count: int
    intermission: str


def _fuzzy(text: str, options: tuple[str, ...]) -> str | None:
    matches = difflib.get_close_matches(text, options, n=1, cutoff=_MATCH_CUTOFF)
    return matches[0] if matches else None


def _card_bounds(mask: np.ndarray, aspect_min: float, aspect_max: float) -> tuple[int, int, int, int] | None:
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, width, height = cv2.boundingRect(contour)
        if (0 < x < x + width < w and 0 < y < y + height < h
                and width > .45 * w and height > .45 * h
                and aspect_min < width / height < aspect_max
                and cv2.contourArea(contour) > .8 * width * height):
            return x, y, width, height
    return None


def _normalize_settings_card(frame: np.ndarray) -> np.ndarray | None:
    """Align the white card before cropping its values and confirmation."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 185)).astype(np.uint8)
    bounds = _card_bounds(white, 1.2, 2.0)
    left, top, ref_width, ref_height = 317, 120, 1292, 848
    if bounds is None:
        # Bright scenery can connect to the rim. Opening removes the thin rim
        # and leaves the wider white panel containing the six settings rows.
        size = 2 * round(frame.shape[0] * .015) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        panel = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
        bounds = _card_bounds(panel, 1.7, 2.3)
        if bounds is None:
            return None
        left, top, ref_width, ref_height = 353, 313, 1217, 617

    x, y, width, height = bounds
    sx, sy = ref_width / width, ref_height / height
    matrix = np.float32([[sx, 0, left - x * sx], [0, sy, top - y * sy]])
    # Warp the full frame so the banner below the card follows the alignment.
    return cv2.warpAffine(frame, matrix, (1920, 1080))


class MatchSettingsDetector:
    """Detects the 'rules decided' screen and extracts match settings."""

    def __init__(self, name_reader=None) -> None:
        self._name_reader = name_reader

    def is_active(self, frame: np.ndarray) -> bool:
        """Fast brightness check — is the white settings card visible?"""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = _CENTER_ROI
        center = frame[int(h * y1) : int(h * y2), int(w * x1) : int(w * x2)]
        gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray)) > _CENTER_BRIGHTNESS_MIN

    def _predict(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if self._name_reader is None:
            return predict_local_crops(crops)
        return self._name_reader.predict_crops(crops)

    def _check_banner(self, frame: np.ndarray) -> bool:
        """OCR the bottom banner and look for 'rules'/'decided'."""
        h, w = frame.shape[:2]
        roi = frame[round(h * .94):round(h * .985), round(w * .34):round(w * .73)]
        reads = self._predict([roi])
        return bool(reads and reads[0][1] >= .65 and
                    ("rules" in reads[0][0].casefold() or "decided" in reads[0][0].casefold()))

    def _read_settings(self, frame: np.ndarray) -> MatchSettings | None:
        """OCR the settings card and parse the six setting values."""
        h, w = frame.shape[:2]
        rows = ((.35, .42), (.425, .5), (.5, .575),
                (.575, .65), (.65, .725), (.725, .8))
        crops = [frame[round(h * top):round(h * bottom),
                       round(w * .50):round(w * .76)] for top, bottom in rows]
        reads = self._predict(crops)
        if len(reads) != 6 or any(confidence < .65 for _, confidence in reads):
            return None
        values = [name.strip() for name, _ in reads]
        cc_class = _fuzzy(values[0], _VALID_CLASSES)
        teams = _fuzzy(values[1], _VALID_TEAMS)
        items = _fuzzy(values[2], _VALID_ITEMS)
        com_difficulty = _fuzzy(values[3], _VALID_COM)
        count = re.search(r"\d+", values[4])
        intermission = _fuzzy(values[5], _VALID_INTERMISSION)
        if all((cc_class, teams, items, com_difficulty, count, intermission)):
            return MatchSettings(cc_class, teams, items, com_difficulty,
                                 int(count.group()), intermission)
        return None

    @screen_reader
    def detect(self, frame: np.ndarray) -> MatchSettings | None:
        """Locate the card → brightness check → banner OCR → settings OCR."""
        frame = _normalize_settings_card(frame)
        if frame is None:
            return None
        if not self.is_active(frame):
            return None
        if not self._check_banner(frame):
            return None
        return self._read_settings(frame)
