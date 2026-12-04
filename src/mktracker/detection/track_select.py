from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader

from mktracker.detection.course_model import read_course_banner_model

logger = logging.getLogger(__name__)

# Seconds to skip detection after a confirmed match.
_COOLDOWN_SECONDS = 15.0

# Player-list-panel detector: we sample a vertical strip well inside the left
# panel, mean-collapse to a 1D row-brightness profile, detrend with a gaussian
# blur, and look at the autocorrelation peak in the lag range covering one
# pill row (~50-180 px on a 1080p frame). The proper track-select screen has
# a clearly periodic pill pattern; voting screens (full-screen world map) and
# in-race overlays (3D scenery) do not. Real fixtures land at 0.43-0.92, but
# real in-game frames can dip to ~0.30 (e.g. transition states with a not-
# yet-fully-rendered panel), so this threshold alone isn't sufficient to
# reject voting screens whose island scenery happens to be periodic â€” the
# multi-canonical-match check in ``read_track_name`` handles that case.
_PANEL_STRIP_X1 = 0.05
_PANEL_STRIP_X2 = 0.30
_PANEL_DETREND_KSIZE = 51
_PANEL_PERIOD_MIN_LAG = 40
_PANEL_PERIOD_MAX_LAG = 180
_PANEL_AUTOCORR_MIN = 0.30

# Secondary check: count rows in the left strip whose horizontal-edge
# response (Sobel-Y, top-decile threshold) spans â‰¥40% of the strip width.
# Player-list pills produce wide flat top/bottom edges that span the panel;
# 3D gameplay scenery and voting-screen world-map graphics produce shorter,
# more diagonal edges. Across all 16 positive fixtures this score is 47-98;
# all 6 negative fixtures (voting + gameplay overlays) score 0-43; the
# leaked race-4 frame (Shy Guy Bazaar gameplay overlay, peak 0.301) scores
# 30; the leaked race-8 frame (DK Spaceport gameplay overlay, peak 0.509)
# scores 1. Threshold 45 sits in the gap.
_PANEL_LONG_EDGE_PCTILE = 90  # threshold per-pixel: top-decile Sobel-Y
_PANEL_LONG_EDGE_ROW_FRAC = 0.40  # row counts as "long" if 40%+ pixels are edge
_PANEL_MIN_LONG_EDGES = 45


class TrackSelectDetector:
    """Detect the selected course on the map beside the player panel."""

    def __init__(self, name_reader=None) -> None:
        self._last_match_time: float = 0.0
        self._name_reader = name_reader

    @staticmethod
    @screen_reader
    def has_player_panel(frame: np.ndarray) -> bool:
        """Return True iff the left side has the periodic pill-row pattern.

        Discriminates the proper track-select screen (which always has the
        player-list panel on the left) from the voting screen (full-screen
        world map, no panel) and from in-race gameplay frames where the
        track-name overlay briefly appears (3D scenery, no panel).

        Two checks combined:

        1. Autocorrelation peak in the row-brightness profile â€” pill rows
           give a strong periodic signal; smooth scenery does not.
        2. Count of rows whose horizontal Sobel-Y response spans â‰¥40% of
           the strip width â€” pill top/bottom edges produce wide horizontal
           lines, but 3D scenery edges are shorter and more diagonal.

        The autocorr alone leaks on gameplay frames whose scenery happens
        to be periodic (race-8 brick-wall corridor scored 0.509); the
        long-edge count alone is enough to reject those.
        """
        h, w = frame.shape[:2]
        strip = frame[:, int(w * _PANEL_STRIP_X1) : int(w * _PANEL_STRIP_X2)]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
        profile = gray.mean(axis=1)

        # Detrend so we measure the high-freq pill rhythm, not slow lighting
        # gradients across the panel.
        smoothed = cv2.GaussianBlur(
            profile.reshape(-1, 1), (1, _PANEL_DETREND_KSIZE), 0
        ).flatten()
        detrended = profile - smoothed
        detrended -= detrended.mean()

        # Autocorrelation via FFT, normalised to [0, 1] at lag 0.
        n = len(detrended)
        if n < _PANEL_PERIOD_MAX_LAG + 1:
            return False
        spec = np.fft.fft(detrended, n=2 * n)
        acorr = np.fft.ifft(spec * np.conj(spec)).real[:n]
        if acorr[0] <= 0:
            return False
        acorr /= acorr[0]

        peak = float(
            acorr[_PANEL_PERIOD_MIN_LAG : _PANEL_PERIOD_MAX_LAG + 1].max()
        )
        if peak < _PANEL_AUTOCORR_MIN:
            return False

        # Long-horizontal-edge count: rejects gameplay overlays whose scenery
        # has periodic structure but no pill-shaped UI rows.
        gray8 = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        sobel_y = np.abs(cv2.Sobel(gray8, cv2.CV_32F, 0, 1, ksize=3))
        edge_threshold = float(np.percentile(sobel_y, _PANEL_LONG_EDGE_PCTILE))
        binary = sobel_y > edge_threshold
        row_frac = binary.mean(axis=1)
        long_edges = int((row_frac > _PANEL_LONG_EDGE_ROW_FRAC).sum())
        return long_edges >= _PANEL_MIN_LONG_EDGES

    @screen_reader
    def read_track_name(self, frame: np.ndarray) -> tuple[str, float] | None:
        """Read a single recognized course from the map banner."""
        return read_course_banner_model(frame, self._name_reader)

    @screen_reader
    def detect(self, frame: np.ndarray) -> dict | None:
        """Full pipeline: cooldown gate, panel pre-check, OCR, fuzzy match.

        Returns ``{"track_name": str}`` or ``None``.
        """
        if time.monotonic() - self._last_match_time < _COOLDOWN_SECONDS:
            return None
        if not self.has_player_panel(frame):
            return None
        result = self.read_track_name(frame)
        if result is None:
            return None
        name, _ratio = result
        return {"track_name": name}
