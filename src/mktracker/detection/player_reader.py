from __future__ import annotations

import dataclasses
import re

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
from mktracker.detection.local_text import predict_local_crops

# Grid geometry (normalised to frame size).
_LEFT_PANEL_RIGHT = 0.47  # right edge of left panel
_ROW_DETECT_LEFT = 0.02   # left edge for row brightness scan
_ROW_BRIGHTNESS_MIN = 40  # mean brightness for an occupied row
_MAX_ROWS = 12            # maximum player rows

# Column boundaries (absolute pixel positions are detected dynamically,
# but these ratios define the two-column split).
_GAP_SEARCH_LEFT = 0.20
_GAP_SEARCH_RIGHT = 0.35

# Cell crop ratios (relative to individual cell width).
_AVATAR_SKIP = 0.17       # skip avatar on left
_SCORE_CROP = 0.75        # keep left 75% of name area to exclude score

_CELL_PAD_Y = 12          # pixels to skip at top/bottom of cell


@dataclasses.dataclass(frozen=True)
class PlayerInfo:
    name: str


class PlayerReader:
    """Reads player names from the track-selection screen."""

    def __init__(self, name_reader=None) -> None:
        self._name_reader = name_reader

    @screen_reader
    def read_players(
        self, frame: np.ndarray, *, teams: bool = False
    ) -> list[PlayerInfo]:
        """Read occupied name cells using the supplied or layout-specific model."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rows = self._find_rows(gray, h, w)
        if not rows:
            return []
        columns = self._find_columns(gray, rows, h, w)
        if columns[0] is None:
            return []

        crops = []
        for ry1, ry2 in rows:
            for column in columns:
                if column is None:
                    continue
                cx1, cx2 = column
                width = cx2 - cx1
                if width < 20:
                    continue
                top, bottom = ry1 + _CELL_PAD_Y, ry2 - _CELL_PAD_Y
                inner = gray[top:bottom, cx1:cx2]
                if not inner.size or float(np.max(inner)) < 80:
                    continue
                x1 = cx1 + int(width * _AVATAR_SKIP)
                x2 = x1 + int((cx2 - x1) * _SCORE_CROP)
                crops.append(frame[top:bottom, x1:x2])

        reads = (self._name_reader.predict_crops(crops) if self._name_reader is not None
                 else predict_local_crops(crops, color=teams))
        players = []
        for raw, confidence in reads:
            if confidence >= .5 and (name := _clean_name(_clean_name(raw.rstrip(" >)]}")))):
                players.append(PlayerInfo(name=name))
        return players

    # ------------------------------------------------------------------
    # Grid detection
    # ------------------------------------------------------------------

    @staticmethod
    def _find_rows(
        gray: np.ndarray, h: int, w: int
    ) -> list[tuple[int, int]]:
        """Find occupied player-box rows via horizontal brightness bands."""
        panel = gray[:, int(w * _ROW_DETECT_LEFT) : int(w * _LEFT_PANEL_RIGHT)]
        row_means = np.mean(panel, axis=1)

        # Collect raw bands.
        raw: list[tuple[int, int]] = []
        in_band = False
        start = 0
        for y in range(int(h * 0.90)):
            if not in_band and row_means[y] > _ROW_BRIGHTNESS_MIN:
                start = y
                in_band = True
            elif in_band and row_means[y] < _ROW_BRIGHTNESS_MIN:
                raw.append((start, y))
                in_band = False

        # Merge bands separated by tiny gaps (< 6px, caused by brightness
        # fluctuations within a single row) then drop fragments shorter than
        # 40px (not real player rows).
        merged: list[tuple[int, int]] = []
        for y1, y2 in raw:
            if merged and y1 - merged[-1][1] < 6:
                merged[-1] = (merged[-1][0], y2)
            else:
                merged.append((y1, y2))

        return [(y1, y2) for y1, y2 in merged if y2 - y1 >= 40][:_MAX_ROWS]

    @staticmethod
    def _find_columns(
        gray: np.ndarray,
        rows: list[tuple[int, int]],
        h: int,
        w: int,
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        """Return (left_col, right_col) as (x1, x2) tuples."""
        # Average brightness across all rows for a clean profile.
        sample_ys = []
        for y1, y2 in rows:
            margin = (y2 - y1) // 4
            sample_ys.extend(range(y1 + margin, y2 - margin))
        if not sample_ys:
            return None, None

        profile = np.mean(gray[sample_ys, :], axis=0)

        gap_lo = int(w * _GAP_SEARCH_LEFT)
        gap_hi = int(w * _GAP_SEARCH_RIGHT)
        gap_center = int(gap_lo + np.argmin(profile[gap_lo:gap_hi]))

        # Left column edges
        left_start = None
        for x in range(int(w * 0.01), gap_center):
            if profile[x] > _ROW_BRIGHTNESS_MIN:
                left_start = x
                break
        left_end = None
        for x in range(gap_center, int(w * 0.01), -1):
            if profile[x] > _ROW_BRIGHTNESS_MIN:
                left_end = x
                break
        left_col = (left_start, left_end) if left_start and left_end else None

        # Right column: starts after gap, scan right for edge but cap at
        # the left panel boundary.
        right_start = None
        right_limit = int(w * _LEFT_PANEL_RIGHT)
        for x in range(gap_center, right_limit):
            if profile[x] > _ROW_BRIGHTNESS_MIN:
                right_start = x
                break
        right_end = None
        for x in range(right_limit, gap_center, -1):
            if profile[x] > _ROW_BRIGHTNESS_MIN:
                right_end = x
                break
        right_col = (right_start, right_end) if right_start and right_end else None

        return left_col, right_col


def _clean_name(text: str) -> str:
    """Remove avatar-icon noise and box-edge artefacts from OCR text."""
    # --- leading noise (avatar/sticker icon leaking into crop) ---
    # Sticker pattern: optional chars + ">" followed by optional space
    # e.g. "2â‚¬> Kod49", "E> choko", ">â‚¬> name", "o. RK AciiD", "oo. RK AciiD"
    text = re.sub(r"^.*?>\s*", "", text)
    # Leading "o." / "oo." pattern from sticker icons
    text = re.sub(r"^o{1,2}\.\s*", "", text)
    # One or more non-alnum chars (possibly with commas/spaces) at the start
    text = re.sub(r"^[^a-zA-Z0-9]+[\s,]*", "", text)
    # Short alphanumeric + non-alnum noise (e.g. "m@ THE sun", "2â‚¬ name")
    text = re.sub(r"^[a-z0-9]{1,2}[^a-zA-Z0-9\s]+\s*", "", text)
    # Single lowercase letter or digit + space before an uppercase letter
    text = re.sub(r"^[a-z0-9]\s+(?=[A-Z])", "", text)
    # Two lowercase letters + comma/space (e.g. "ma Kod49", "e, Kaleb")
    text = re.sub(r"^[a-z]{1,2}[,\s]+", "", text)
    # Leading single digit + space (sticker icon read as digit, e.g. "2 shehan")
    text = re.sub(r"^\d\s+", "", text)

    # --- trailing noise (score digits / box border artefacts) ---
    # Trailing " <letters>)" pattern from box edge
    text = re.sub(r"\s+\w{0,2}[)}\]]+$", "", text)
    # Trailing bare digits with optional punctuation (leftover scores: "50.", "60")
    text = re.sub(r"\s+\d+[.\s]*$", "", text)
    # Trailing pipe/bracket
    text = re.sub(r"\s*[|}\]]+$", "", text)
    # Trailing degree symbols, dashes, or OCR artefacts (e.g. "59Â°", "77â€”")
    text = re.sub(r"\s+\d*[Â°â€”â€“\-\u00b0\ufffd]+$", "", text)
    # Trailing single non-alnum char (e.g. stray period, tilde)
    text = re.sub(r"\s+[^a-zA-Z0-9]$", "", text)

    return text.strip()
