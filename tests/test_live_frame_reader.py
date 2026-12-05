import threading
import time

import numpy as np

from mktracker.capture.live_reader import LiveFrameReader


def test_slow_read_and_close_stay_off_caller_thread():
    caller = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class Capture:
        def read_frame(self):
            assert threading.get_ident() != caller
            entered.set()
            assert release.wait(3)
            return np.zeros((2, 2, 3), np.uint8)

        def close(self):
            assert threading.get_ident() != caller
            assert release.is_set()
            closed.set()

    capture = Capture()
    reader = LiveFrameReader()
    try:
        assert reader.read_frame(capture) is None
        assert entered.wait(1)
        assert reader.read_frame(capture) is None
        reader.close(capture)
        assert not closed.is_set()
    finally:
        release.set()
        reader.close(capture)
    assert closed.wait(2)


def test_source_switch_discards_an_inflight_old_frame():
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class Capture:
        value = 1

        def read_frame(self):
            value = self.value
            if value == 1:
                entered.set()
                assert release.wait(3)
            return np.full((2, 2, 3), value, np.uint8)

        def open(self, index):
            assert release.is_set()
            self.value = index
            return True

        def close(self):
            closed.set()

    capture = Capture()
    reader = LiveFrameReader()
    try:
        reader.read_frame(capture)
        assert entered.wait(1)
        opened = reader.open(capture, 2)
        release.set()
        assert opened.result(timeout=2)
        deadline = time.monotonic() + 2
        frame = None
        while frame is None and time.monotonic() < deadline:
            frame = reader.read_frame(capture)
            time.sleep(.01)
        assert frame is not None and np.all(frame == 2)
    finally:
        release.set()
        reader.close(capture)
    assert closed.wait(2)
