"""Read the single-player lap/checkpoint fraction beside the coin HUD."""
from pathlib import Path

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader

from mktracker.detection.hud_coins import coin_regions


def _digit(mask: np.ndarray, labels: np.ndarray, index: int,
           stats: np.ndarray) -> np.ndarray:
    x, y, width, height, _ = stats[index]
    cut = (labels[y:y+height, x:x+width] == index).astype(np.uint8) * 255
    return cv2.resize(cut, (28, 40), interpolation=cv2.INTER_NEAREST) > 127


class HudLapReader:
    """Return (current, total) for an unambiguous visible HUD fraction.

    The coin icon anchors the adjacent flag panel, so capture padding and
    resizing do not require fixed recording coordinates. Each frame stands
    alone: a hidden or uncertain display returns None.
    """

    def __init__(self) -> None:
        self.templates = [(int(path.stem), cv2.imread(str(path), 0) > 127)
                          for path in sorted((Path(__file__).parent / "coin_templates").glob("*.png"))]

    def _read_digit(self, ink: np.ndarray, *, margin: float = .08) -> int | None:
        scores = sorted((np.count_nonzero(ink & template) /
                         max(1, np.count_nonzero(ink | template)), value)
                        for value, template in self.templates)
        scores.reverse()
        if len(scores) < 2 or scores[0][0] < .74 or scores[0][0] - scores[1][0] < margin:
            return None
        return scores[0][1]

    def _read_region(self, roi: np.ndarray) -> tuple[int, int] | None:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] < 105) & (hsv[:, :, 2] > 175)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(white)
        parts = [index for index in range(1, count)
                 if 225 <= stats[index, cv2.CC_STAT_LEFT] < 340
                 and 10 <= stats[index, cv2.CC_STAT_TOP] <= 35
                 and 12 <= stats[index, cv2.CC_STAT_WIDTH] <= 36
                 and 25 <= stats[index, cv2.CC_STAT_HEIGHT] <= 45
                 # Downsampled slashes can lose a few boundary pixels. The
                 # diagonal, spacing and digit checks below remain required.
                 and stats[index, cv2.CC_STAT_AREA] >= 120]
        parts.sort(key=lambda index: stats[index, cv2.CC_STAT_LEFT])
        readings = []
        for first, slash, last in zip(parts, parts[1:], parts[2:]):
            a, b, c = stats[first], stats[slash], stats[last]
            if not (a[3] >= 34 and 25 <= b[3] <= 33 and 25 <= c[3] <= 33
                    and b[2] <= 20 and b[4] <= 250
                    and 0 <= b[0] - a[0] - a[2] <= 18
                    and 0 <= c[0] - b[0] - b[2] <= 12
                    and abs((a[1] + a[3]) - (c[1] + c[3])) <= 4):
                continue
            slash_pixels = labels[b[1]:b[1]+b[3], b[0]:b[0]+b[2]] == slash
            upper = np.flatnonzero(slash_pixels[:b[3] // 3].any(axis=0))
            lower = np.flatnonzero(slash_pixels[-b[3] // 3:].any(axis=0))
            if not len(upper) or not len(lower) or upper.mean() - lower.mean() < b[2] * .35:
                continue
            current = self._read_digit(_digit(white, labels, first, stats))
            # The smaller denominator loses more shape detail after resizing.
            total = self._read_digit(_digit(white, labels, last, stats), margin=.04)
            if current is None or total is None or not (1 <= current <= total <= 9):
                continue
            readings.append((current, total))
        return readings[0] if len(readings) == 1 else None

    @screen_reader
    def read(self, frame: np.ndarray) -> tuple[int, int] | None:
        reads = [value for region in coin_regions(frame, output_width=350)
                 if (value := self._read_region(region)) is not None]
        return reads[0] if len(reads) == 1 else None
