"""Compare HUD outputs across full-frame and reconstructed crop fixtures.

Run from the repository root: uv run python scripts/audit_hud_geometry.py
Changes measure geometry sensitivity, not accuracy. Newly available readings
need visual review; an unchanged unknown is not successful recognition.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np

from mktracker.detection.hud_coins import HudCoinReader
from mktracker.detection.hud_items import HudItemReader
from mktracker.detection.hud_laps import HudLapReader
from mktracker.detection.hud_position import HudPositionReader

# Crop placement and applicable readers match the corresponding fixture tests.
CROP_LAYOUTS = {
    "hud_position": (810, 1574, ("position",)),
    "hud_coins": (940, 0, ("coins", "laps")),
    "hud_laps": (940, 0, ("laps",)),
    "hud_items": (0, 0, ("item", "reserve_item")),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--output", type=Path, default=Path("analysis/hud-geometry-audit.json"))
    parser.add_argument("--readers", nargs="+", choices=("position", "coins", "laps", "item", "reserve_item"))
    args = parser.parse_args()
    items = HudItemReader()
    readers = {
        "position": HudPositionReader().read,
        "coins": HudCoinReader().read,
        "laps": HudLapReader().read,
        "item": items.read,
        "reserve_item": items.read_secondary,
    }
    if args.readers:
        readers = {name: read for name, read in readers.items() if name in args.readers}
    counts = defaultdict(Counter)
    changes = []
    images = 0
    start = time.monotonic()
    for path in sorted(args.fixtures.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Unreadable fixture: {path}")
        height, width = frame.shape[:2]
        if height < 480 or not 1.4 <= width / height <= 2:
            if path.parent.name not in CROP_LAYOUTS:
                continue
            y, x, selected = CROP_LAYOUTS[path.parent.name]
            canvas = np.zeros((1080, 1920, 3), np.uint8)
            canvas[y:y + height, x:x + width] = frame
            frame = canvas
        else:
            selected = tuple(readers)
        selected = tuple(name for name in selected if name in readers)
        if not selected:
            continue
        images += 1
        variants = {
            "720p": cv2.resize(frame, (1280, 720)),
            "side_padding": cv2.copyMakeBorder(frame, 0, 0, 160, 40, cv2.BORDER_CONSTANT),
            "top_padding": cv2.copyMakeBorder(frame, 90, 10, 0, 0, cv2.BORDER_CONSTANT),
        }
        for name in selected:
            baseline = readers[name](frame)
            for variant, transformed in variants.items():
                actual = readers[name](transformed)
                counts[name]["checks"] += 1
                if actual == baseline:
                    counts[name]["unchanged"] += 1
                    continue
                kind = ("lost_reading" if actual is None else
                        "new_reading" if baseline is None else "changed_value")
                counts[name][kind] += 1
                changes.append({
                    "image": path.relative_to(args.fixtures).as_posix(),
                    "reader": name, "variant": variant, "baseline": baseline,
                    "actual": actual, "kind": kind,
                })
        if images % 25 == 0:
            print(f"{images} reconstructed/full frames, {len(changes)} output changes", flush=True)
    report = {
        "images": images, "elapsed_seconds": round(time.monotonic() - start, 2),
        "scope": "Comparison with original output, not a new accuracy label. "
                 "HUD crops reconstructed at their documented test coordinates.",
        "counts": dict(counts), "changes": changes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "changes"}), flush=True)


if __name__ == "__main__":
    main()
