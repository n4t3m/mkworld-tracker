"""Serialize live tracking work without blocking the GUI event loop."""
from concurrent.futures import ThreadPoolExecutor


class LiveTrackingRunner:
    def __init__(self, machine):
        self.machine = machine
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-tracking")
        self._pending = []
        self._closed = False

    def command(self, function, *args):
        if self._closed:
            return None
        future = self._executor.submit(function, *args)
        self._pending.append(future)
        return future

    def submit_frame(self, frame):
        # Capture continues while inference runs. Process the next available
        # frame after completion instead of queuing stale video.
        if self._closed or any(not future.done() for future in self._pending):
            return False
        self.command(self.machine.update, frame.copy())
        return True

    def completed(self):
        done = [future for future in self._pending if future.done()]
        self._pending = [future for future in self._pending if not future.done()]
        return done

    def close(self):
        if self._closed:
            return
        self._closed = True
        for future in self._pending:
            future.cancel()
        # Release OCR processes after the active update finishes. Cleanup,
        # including waiting for result workers, also stays off the GUI thread.
        self._executor.submit(self.machine.close)
        self._executor.shutdown(wait=False)
