"""Bounded, current-frame HUD reads for recorded playback."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from mktracker.detection.hud_position import HudPositionReader
from mktracker.detection.hud_coins import HudCoinReader
from mktracker.detection.hud_laps import HudLapReader
from mktracker.detection.hud_items import HudItemReader


_readers = None


def _read_hud(frame):
    global _readers
    if _readers is None:
        _readers = (HudPositionReader(), HudCoinReader(), HudLapReader(), HudItemReader())
    position, coins, laps, items = _readers
    main, reserve = items.read_pair(frame)
    return position.read(frame), coins.read(frame), laps.read(frame), main, reserve


class ReviewPlaybackRunner:
    def __init__(self, *, executor=None, read=None):
        # Separate interpreters avoid serializing the Python portions of the
        # HUD readers behind the GUI's GIL. Spawn is safe with an existing Qt
        # application on every supported desktop platform.
        self._executor = executor if executor is not None else ProcessPoolExecutor(
            max_workers=4, mp_context=get_context("spawn"))
        self._read = read or _read_hud
        self._pending = []
        self._generation = 0
        self._last_displayed = float("-inf")

    @property
    def available(self):
        return len(self._pending) < 4

    def submit(self, frame, seconds):
        if not self.available:
            return False
        future = self._executor.submit(self._read, frame)
        self._pending.append((self._generation, seconds, frame, future))
        return True

    def poll(self):
        ready = [item for item in self._pending if item[3].done()]
        current = [item for item in ready if item[0] == self._generation
                   and item[1] > self._last_displayed and not item[3].cancelled()]
        if not current:
            self._pending = [item for item in self._pending if not item[3].done()]
            return None
        # Publish completed frames in time order. Polling is faster than the
        # source frame rate, so simultaneous completions need not discard a
        # good frame. Late older frames are still rejected after publication.
        _, seconds, frame, future = min(current, key=lambda item: item[1])
        self._pending = [item for item in self._pending if not item[3].done()
                         or item[0] == self._generation and item[1] > seconds]
        self._last_displayed = seconds
        return frame, seconds, future.result()

    def invalidate(self):
        self._generation += 1
        self._last_displayed = float("-inf")
        for _, _, _, future in self._pending:
            future.cancel()

    def close(self):
        self.invalidate()
        self._executor.shutdown(wait=False, cancel_futures=True)
