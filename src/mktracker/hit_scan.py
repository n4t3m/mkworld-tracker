"""Deterministic, recorded-video coin-loss and fall cues."""
from __future__ import annotations

from dataclasses import asdict

import cv2

from mktracker.detection.hit_events import CoinLossDetector, HIT_SCAN_VERSION, is_black_frame
from mktracker.detection.hud_coins import HudCoinReader
from mktracker.video_timeline import VideoTimeline


def classify_events(samples: list[tuple[float, int | None]],
                    black_times: list[float]) -> list[dict]:
    """Confirm coin drops and classify losses adjacent to a black rescue frame."""
    detector = CoinLossDetector()
    losses = []
    black_index = 0
    for seconds, count in samples:
        while black_index < len(black_times) and black_times[black_index] <= seconds:
            detector.reset()
            black_index += 1
        event = detector.add(seconds, count)
        if event is not None:
            losses.append(asdict(event))

    events = [{**loss, "kind": "item_hit"} for loss in losses]

    # A rescue can hide the HUD between its last pre-black and first post-black
    # reading. Require two matching readings on each side before linking them.
    for black in black_times:
        before = [(t, n) for t, n in samples if black - 2 <= t < black and n is not None]
        after = [(t, n) for t, n in samples if black < t <= black + 3 and n is not None]
        if len(before) < 2 or len(after) < 2:
            continue
        pre_drop = None
        if (before[-1][1] == before[-2][1]
                and before[-1][0] - before[-2][0] <= 1.1):
            old = before[-1][1]
        elif (len(before) >= 3 and before[-2][1] == before[-3][1]
              and before[-2][0] - before[-3][0] <= 1.1):
            # The first lower count appeared immediately before blackout.
            old, pre_drop = before[-3][1], before[-1]
        else:
            continue
        drop = None
        for index, (at, count) in enumerate(after[:-1]):
            following_at, following = after[index + 1]
            loss = old - count
            if (loss in (1, 2, 3) and (loss != 1 or count == 0)
                    and following_at - at <= 1.1
                    and (following == count or (loss == 3 and following == count + 1))):
                drop = (at, count)
                break
        if drop is None:
            continue
        at, new = drop
        if pre_drop is not None and pre_drop[1] == new:
            at = pre_drop[0]
        # Distinct losses on opposite sides of the blackout stay separate:
        # a hit (including lava contact) can be followed by a rescue fall.
        if any(abs(event["seconds"] - at) <= .5 and event["after"] == new
               for event in events):
            continue
        events.append(dict(seconds=at if (after[0][1] == old or
                                         (pre_drop is not None and pre_drop[1] == new)) else black,
                           before=old, after=new, kind="fall"))
    return sorted(events, key=lambda event: event["seconds"])


def scan_hit_events(timeline: VideoTimeline, *, cancelled=lambda: False,
                    progress=lambda timeline: None) -> bool:
    """Scan a video independently of race OCR; commit only a finished cue scan."""
    cap = cv2.VideoCapture(timeline.source)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {timeline.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    coin_step = max(1, round(fps / 2))
    black_step = max(1, round(fps / 8))
    reader = HudCoinReader()
    samples: list[tuple[float, int | None]] = []
    black_times: list[float] = []
    was_black = False
    index = -1
    try:
        while not cancelled() and cap.grab():
            index += 1
            if index % coin_step and index % black_step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Cannot decode video at {index / fps:.1f}s")
            seconds = index / fps
            black = is_black_frame(frame)
            if black and not was_black:
                black_times.append(seconds)
            was_black = black
            if index % coin_step == 0:
                samples.append((seconds, None if black else reader.read(frame)))
            if index % max(1, round(fps * 5)) == 0:
                timeline.hit_scanned_until = seconds
                progress(timeline)
        if cancelled():
            return False
        timeline.hit_events = classify_events(samples, black_times)
        timeline.hit_scan_version = HIT_SCAN_VERSION
        timeline.hit_scanned_until = timeline.duration
        timeline.save()
        progress(timeline)
        return True
    finally:
        cap.release()
