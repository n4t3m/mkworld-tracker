"""Shared model workers for detectors that do not own an OCR worker."""
from __future__ import annotations

import atexit
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mktracker.detection.name_model import NameModelReader

_workers: dict[bool, NameModelReader] = {}
_locks = {False: Lock(), True: Lock()}


@contextmanager
def local_text_reader(*, color: bool = False) -> Iterator[NameModelReader | None]:
    """Borrow a shared worker for the duration of a complete read."""
    from mktracker.detection.name_model import NameModelReader

    if not (NameModelReader.color_available() if color else NameModelReader.available()):
        yield None
        return
    with _locks[color]:
        if color not in _workers:
            worker = _workers[color] = NameModelReader(color=color)
            atexit.register(worker.close)
        yield _workers[color]


def predict_local_crops(
    crops: list[np.ndarray], *, color: bool = False, width: int = 320,
) -> list[tuple[str, float]]:
    """Read single-line game text with the configured checkpoint."""
    if not crops:
        return []
    with local_text_reader(color=color) as reader:
        return reader.predict_crops(crops, width=width) if reader is not None else []
