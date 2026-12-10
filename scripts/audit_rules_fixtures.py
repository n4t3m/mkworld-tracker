"""Audit rules-screen acceptance across the complete application image corpus.

Run from the repository root with the local dark checkpoint configured:
    uv run python scripts/audit_rules_fixtures.py
Generated variants test geometry, not additional independent recordings.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2

from mktracker.detection.match_settings import MatchSettings, MatchSettingsDetector
from mktracker.detection.name_model import NameModelReader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--output", type=Path, default=Path("analysis/rules-fixture-audit.json"))
    args = parser.parse_args()
    expected = MatchSettings("150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")
    positives = {"match_settings/12p-first-frame.jpg",
                 "match_settings/12p-capture-leading-digit.png",
                 "match_settings/12p-capture-bright-sky.jpg",
                 "match_settings/12p-vod-sep21-bright-sky.jpg"}
    reader = NameModelReader()
    if not reader.available():
        parser.error("Configure the local dark OCR checkpoint before auditing")
    detector = MatchSettingsDetector(reader)
    paths = sorted(p for p in args.fixtures.rglob("*")
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
    rows = []
    counts = Counter()
    start = time.monotonic()
    try:
        for index, path in enumerate(paths, 1):
            relative = path.relative_to(args.fixtures).as_posix()
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Unreadable image: {path}")
            h, w = frame.shape[:2]
            variants = {"original": frame}
            # Full frames and cropped HUD fixtures are reported separately.
            if h >= 480 and 1.4 <= w / h <= 2.0:
                variants.update({
                    "720p": cv2.resize(frame, (1280, 720)),
                    "side_padding": cv2.copyMakeBorder(frame, 0, 0, 160, 40, cv2.BORDER_CONSTANT),
                    "top_padding": cv2.copyMakeBorder(frame, 90, 10, 0, 0, cv2.BORDER_CONSTANT),
                })
                _, compressed = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                variants["recompressed"] = cv2.imdecode(compressed, cv2.IMREAD_COLOR)
            for variant, image in variants.items():
                result = detector.detect(image)
                if reader.disabled:
                    raise RuntimeError(f"Model worker failed while reading {relative}/{variant}")
                wanted = expected if relative in positives else None
                passed = result == wanted
                counts["checks"] += 1
                counts["passed" if passed else "failed"] += 1
                counts["expected_rules" if wanted else "expected_non_rules"] += 1
                rows.append({"image": relative, "shape": [h, w], "variant": variant,
                             "expected": asdict(wanted) if wanted else None,
                             "actual": asdict(result) if result else None, "passed": passed})
            if index % 25 == 0:
                print(f"{index}/{len(paths)} images, {counts['checks']} checks, "
                      f"{counts['failed']} mismatches", flush=True)
    finally:
        reader.close()
    report = {"image_count": len(paths), "counts": dict(counts),
              "elapsed_seconds": round(time.monotonic() - start, 2),
              "label_scope": f"{len(positives)} known rules images; other images are expected non-rules. "
                             "Review any unexpected detections before changing labels.",
              "results": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}), flush=True)
    raise SystemExit(bool(counts["failed"]))


if __name__ == "__main__":
    main()
