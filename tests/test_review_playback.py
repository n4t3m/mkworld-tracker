import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mktracker.review_playback import ReviewPlaybackRunner


def test_playback_is_bounded_and_never_displays_an_older_completed_frame():
    runner = ReviewPlaybackRunner(executor=ThreadPoolExecutor(max_workers=4))
    entered = [threading.Event() for _ in range(4)]
    release = [threading.Event() for _ in range(4)]

    def read(frame):
        number = int(frame[0, 0, 0])
        entered[number].set()
        assert release[number].wait(3)
        return number, None, None, None, None

    runner._read = read
    try:
        for number in range(4):
            assert runner.submit(np.full((2, 2, 3), number, np.uint8), number)
        assert all(event.wait(1) for event in entered)
        assert not runner.available
        assert not runner.submit(np.zeros((2, 2, 3), np.uint8), 4)
        release[3].set()
        result = None
        for _ in range(100):
            result = runner.poll()
            if result is not None:
                break
            time.sleep(.005)
        frame, seconds, hud = result
        assert seconds == hud[0] == int(frame[0, 0, 0]) == 3
        release[0].set()
        release[1].set()
        release[2].set()
        for _ in range(100):
            assert runner.poll() is None
            if not runner._pending:
                break
            time.sleep(.005)
        assert not runner._pending
    finally:
        for event in release:
            event.set()
        runner.close()


def test_seek_or_source_change_rejects_the_previous_generation():
    runner = ReviewPlaybackRunner(executor=ThreadPoolExecutor(max_workers=4))
    entered = threading.Event()
    release = threading.Event()

    def read(frame):
        entered.set()
        assert release.wait(3)
        return 7, 10, (1, 3), None, None

    runner._read = read
    try:
        assert runner.submit(np.zeros((2, 2, 3), np.uint8), 20)
        assert entered.wait(1)
        runner.invalidate()
        release.set()
        for _ in range(100):
            assert runner.poll() is None
            if not runner._pending:
                break
            time.sleep(.005)
        assert not runner._pending
        assert runner.submit(np.zeros((2, 2, 3), np.uint8), 1)
        result = None
        for _ in range(100):
            result = runner.poll()
            if result is not None:
                break
            time.sleep(.005)
        assert result[1] == 1
        assert result[2][0] == 7
    finally:
        release.set()
        runner.close()


def test_simultaneous_completed_frames_are_published_in_order():
    runner = ReviewPlaybackRunner(executor=ThreadPoolExecutor(max_workers=4),
                                  read=lambda frame: (None,) * 5)
    try:
        for seconds in (1, 2, 3, 4):
            assert runner.submit(np.zeros((2, 2, 3), np.uint8), seconds)
        for _, _, _, future in runner._pending:
            future.result(timeout=1)
        assert [runner.poll()[1] for _ in range(4)] == [1, 2, 3, 4]
        assert runner.poll() is None
    finally:
        runner.close()
