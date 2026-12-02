"""Acquire live frames without blocking Qt or accumulating old video."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time


class LiveFrameReader:
    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-capture")
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._capture = None
        self._generation = 0
        self._latest = None
        self._error = None
        self._closed = False

    def _select(self, capture):
        self._generation += 1
        self._latest = None
        self._error = None
        if self._capture is not None and self._capture is not capture:
            self._executor.submit(self._capture.close)
        self._capture = capture
        return self._generation

    def open(self, capture, index):
        with self._lock:
            if self._closed:
                return None
            generation = self._select(capture)
            future = self._executor.submit(capture.open, index)
            future.add_done_callback(lambda result: self._opened(result, capture, generation))
            return future

    def _opened(self, future, capture, generation):
        if not future.cancelled() and future.exception() is None and future.result():
            with self._lock:
                self._schedule(capture, generation)

    def _schedule(self, capture, generation):
        if self._closed or generation != self._generation:
            return
        future = self._executor.submit(self._read, capture)
        future.add_done_callback(lambda result: self._received(result, capture, generation))

    def _read(self, capture):
        started = time.monotonic()
        frame = capture.read_frame()
        self._wake.wait(max(0., 1 / 30 - (time.monotonic() - started)))
        return frame

    def _received(self, future, capture, generation):
        with self._lock:
            if self._closed or generation != self._generation or future.cancelled():
                return
            error = future.exception()
            if error is not None:
                self._error = error
                return
            self._latest = future.result()
            self._schedule(capture, generation)

    def read_frame(self, capture):
        with self._lock:
            if self._closed:
                return None
            if capture is not self._capture:
                generation = self._select(capture)
                self._schedule(capture, generation)
            if self._error is not None:
                error, self._error = self._error, None
                raise error
            frame, self._latest = self._latest, None
            return frame

    def release(self, capture):
        with self._lock:
            if self._closed:
                return
            previous = self._capture
            self._select(None)
            if capture is not previous:
                self._executor.submit(capture.close)

    def close(self, capture):
        with self._lock:
            if self._closed:
                return
            previous = self._capture
            self._select(None)
            if capture is not previous:
                self._executor.submit(capture.close)
            self._closed = True
            self._wake.set()
            self._executor.shutdown(wait=False)
