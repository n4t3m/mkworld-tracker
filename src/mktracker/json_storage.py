"""Atomic writes for the tracker's JSON records and caches."""

import json
import time
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
        # Sync/indexing software can briefly hold the destination on Windows.
        for attempt in range(6):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.05 * (attempt + 1))
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
