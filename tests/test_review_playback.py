from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np

from mktracker.review_playback import ReviewPlaybackRunner


class ManualExecutor:
    """Hold submitted jobs in flight until the test delivers each result."""

    def __init__(self):
        self.jobs = []

    def submit(self, read, frame):
        future = Future()
        future.set_running_or_notify_cancel()
        self.jobs.append((future, read, frame))
        return future

    def complete(self, index):
        future, read, frame = self.jobs[index]
        future.set_result(read(frame))

    def shutdown(self, *, wait, cancel_futures):
        pass


def _frame(number):
    return np.full((2, 2, 3), number, np.uint8)


def _read_number(frame):
    return int(frame[0, 0, 0]), None, None, None, None


def test_playback_is_bounded_and_never_displays_an_older_completed_frame():
    executor = ManualExecutor()
    runner = ReviewPlaybackRunner(executor=executor, read=_read_number)
    for number in range(4):
        assert runner.submit(_frame(number), number)
    assert not runner.available
    assert not runner.submit(_frame(4), 4)

    executor.complete(3)
    frame, seconds, hud = runner.poll()
    assert seconds == hud[0] == int(frame[0, 0, 0]) == 3

    for index in range(3):
        executor.complete(index)
        assert runner.poll() is None
    assert runner.available
    assert runner.submit(_frame(4), 4)
    runner.close()


def test_seek_or_source_change_rejects_the_previous_generation():
    executor = ManualExecutor()
    runner = ReviewPlaybackRunner(executor=executor, read=_read_number)
    assert runner.submit(_frame(8), 20)
    runner.invalidate()
    assert runner.submit(_frame(7), 1)

    executor.complete(0)
    assert runner.poll() is None
    executor.complete(1)
    frame, seconds, hud = runner.poll()
    assert seconds == 1
    assert int(frame[0, 0, 0]) == hud[0] == 7
    runner.close()


def test_simultaneous_completed_frames_are_published_in_order():
    executor = ManualExecutor()
    runner = ReviewPlaybackRunner(executor=executor, read=_read_number)
    for seconds in range(1, 5):
        assert runner.submit(_frame(seconds), seconds)
    for index in (2, 3, 0, 1):
        executor.complete(index)
    assert [runner.poll()[1] for _ in range(4)] == [1, 2, 3, 4]
    assert runner.poll() is None
    runner.close()


def test_spawned_worker_reads_current_hud_after_changing_directories(tmp_path, monkeypatch):
    image = Path(__file__).parent / "fixtures" / "hud_position" / "sep-105.png"
    visible = np.zeros((1080, 1920, 3), np.uint8)
    visible[810:, 1574:] = cv2.imread(str(image))
    hidden = np.zeros_like(visible)
    monkeypatch.chdir(tmp_path)
    runner = ReviewPlaybackRunner()
    try:
        for frame, seconds, expected in ((visible, 1.25, 1), (hidden, 2.5, None)):
            assert runner.submit(frame, seconds)
            runner._pending[0][3].result(timeout=30)
            rendered, timestamp, hud = runner.poll()
            assert rendered is frame
            assert timestamp == seconds
            assert hud == (expected, None, None, None, None)
    finally:
        runner.close()
