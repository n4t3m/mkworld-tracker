import threading
import time
from types import SimpleNamespace

import numpy as np

from mktracker.live_tracking import LiveTrackingRunner


def test_controls_follow_active_ocr_and_frames_cannot_accumulate():
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    actions = []

    def update(frame):
        entered.set()
        assert release.wait(3)
        actions.append(("frame", int(frame[0, 0, 0])))

    runner = LiveTrackingRunner(SimpleNamespace(update=update, close=closed.set))
    frame = np.zeros((2, 2, 3), np.uint8)
    try:
        assert runner.submit_frame(frame)
        assert entered.wait(1)
        frame[:] = 10
        reset = runner.command(actions.append, ("reset", None))
        assert not runner.submit_frame(frame)
        release.set()
        reset.result(timeout=2)
        assert actions == [("frame", 0), ("reset", None)]
        assert all(future.done() for future in runner.completed())
    finally:
        release.set()
        runner.close()
    assert closed.wait(2)


def test_close_during_ocr_returns_immediately_and_cancels_pending_controls():
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    def update(_frame):
        entered.set()
        assert release.wait(3)

    runner = LiveTrackingRunner(SimpleNamespace(update=update, close=closed.set))
    assert runner.submit_frame(np.zeros((2, 2, 3), np.uint8))
    assert entered.wait(1)
    pending = runner.command(lambda: None)
    try:
        started = time.perf_counter()
        runner.close()
        assert time.perf_counter() - started < .1
        assert pending.cancelled()
        assert not runner.submit_frame(np.zeros((2, 2, 3), np.uint8))
    finally:
        release.set()
    assert closed.wait(2)
