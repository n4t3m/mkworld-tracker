"""Write optional Live View screenshots outside the tracking worker."""
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
from threading import BoundedSemaphore

import cv2
import numpy as np


logger = logging.getLogger(__name__)


class DebugFrameWriter:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="debug-frames")
        self._slots = BoundedSemaphore(24)

    def submit(self, path: Path, frame: np.ndarray) -> None:
        """Queue an owned frame snapshot, dropping it if the disk falls behind."""
        if not self._slots.acquire(blocking=False):
            logger.warning("Debug screenshot queue full, skipping %s", path.name)
            return
        self._executor.submit(self._write, path, frame)

    def _write(self, path: Path, frame: np.ndarray) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), frame):
                logger.warning("Could not save debug screenshot %s", path)
        except (OSError, cv2.error):
            logger.exception("Could not save debug screenshot %s", path)
        finally:
            self._slots.release()

    def close(self) -> None:
        self._executor.shutdown(wait=True)
