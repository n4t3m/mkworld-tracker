"""Deterministic coin-loss cues for recorded single-player races."""
from dataclasses import dataclass

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader


HIT_SCAN_VERSION = 10


@screen_reader
def is_black_frame(frame: np.ndarray) -> bool:
    """Recognize a nearly pure black full frame, including codec noise."""
    if frame is None or frame.size == 0:
        return False
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    value = small.max(axis=2)
    return bool(value.mean() < 4 and (value < 12).mean() > .98)


@dataclass(frozen=True)
class CoinLossEvent:
    seconds: float
    before: int
    after: int


class CoinLossDetector:
    """Require corroborating counter readings around a damage-sized coin loss.

    This is evidence of coin loss, not proof of an item hit: falling off the
    course can have the same effect. One unreadable HUD sample is bridged;
    a dark rescue transition breaks continuity.
    """

    def __init__(self, max_gap: float = 1.1) -> None:
        self.max_gap = max_gap
        self.reset()

    def reset(self) -> None:
        """Break continuity at a confirmed non-gameplay transition."""
        self._previous: tuple[float, int] | None = None
        self._stable = 0
        self._pending: tuple[float, int, int, bool] | None = None
        self._missing_at: float | None = None
        self._rising: tuple[float, int] | None = None

    def add(self, seconds: float, count: int | None) -> CoinLossEvent | None:
        previous = self._previous
        if count is None:
            if (previous and self._missing_at is None
                    and 0 < seconds - previous[0] <= self.max_gap):
                self._missing_at = seconds
                self._rising = None
                if self._pending:
                    self._pending = None
                    self._stable = 1
                return None
            self._previous = None
            self._stable = 0
            self._pending = None
            self._missing_at = None
            self._rising = None
            return None
        bridged = self._missing_at is not None
        if (previous and (seconds <= previous[0] or seconds - previous[0] > self.max_gap
                          or (bridged and seconds - self._missing_at > self.max_gap))):
            self._previous = None
            self._stable = 0
            self._pending = None
            self._missing_at = None
            self._rising = None
            previous = None
            bridged = False
        self._missing_at = None
        if previous is None:
            self._previous = (seconds, count)
            self._stable = 1
            self._rising = None
            return None
        _, old_count = previous
        self._previous = (seconds, count)
        if count == old_count:
            self._rising = None
            self._stable = 1 if bridged else self._stable + 1
            if self._pending and self._pending[2] == count and self._stable >= 2:
                at, before, after, _ = self._pending
                self._pending = None
                return CoinLossEvent(at, before, after)
            return None
        if self._pending:
            at, before, after, pickup_eligible = self._pending
            if pickup_eligible and not bridged and count == after + 1:
                self._pending = None
                self._rising = None
                self._stable = 1
                return CoinLossEvent(at, before, after)
        rising = self._rising
        candidate_from_rise = (rising is not None and old_count == rising[1]
                               and 0 < seconds - rising[0] <= self.max_gap)
        if (self._stable >= 2 or candidate_from_rise) and old_count > count and (
                old_count - count in (2, 3) or (old_count < 3 and count == 0)):
            pickup_eligible = not bridged and old_count - count == 3
            self._pending = (seconds, old_count, count, pickup_eligible)
        else:
            self._pending = None
        self._rising = (seconds, count) if self._stable >= 2 and count == old_count + 1 else None
        self._stable = 1
        return None
