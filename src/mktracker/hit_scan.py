"""Deterministic, recorded-video hit, fall, and item HUD cues."""
from __future__ import annotations

from dataclasses import asdict

import cv2
import numpy as np

from mktracker.detection.hit_events import CoinLossDetector, HIT_SCAN_VERSION, is_black_frame
from mktracker.detection.hud_coins import HudCoinReader
from mktracker.detection.hud_items import HudItemReader
from mktracker.detection.hud_laps import HudLapReader
from mktracker.detection.item_events import classify_item_held, classify_spinning
from mktracker.video_timeline import VideoRace, VideoTimeline
from mktracker.frame_geometry import game_frame


def classify_lap_markers(samples: list[tuple[float, tuple[int, int] | None]],
                         races: list[VideoRace], duration: float) -> list[dict]:
    """Keep only repeated, advancing lap or checkpoint reads within each race."""
    markers = []
    for race_index, race in enumerate(races):
        next_start = races[race_index + 1].start if race_index + 1 < len(races) else duration
        end = min(next_start, race.finish if race.finish is not None else duration)
        previous = None
        total = None
        last_section = 0
        for seconds, value in samples:
            if seconds < race.start:
                continue
            if seconds > end:
                break
            if value is None:
                continue
            section, count = value
            if (previous is not None and previous[1] == value
                    and seconds - previous[0] <= 2
                    and (total is None or count == total)
                    and section > last_section):
                markers.append(dict(seconds=previous[0], race_index=race_index,
                                    section=section, total=count))
                total = count
                last_section = section
            previous = (seconds, value)
    return markers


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
    item_step = max(1, round(fps / 4))
    lap_step = max(1, round(fps))
    reader = HudCoinReader()
    item_reader = HudItemReader()
    lap_reader = HudLapReader()
    samples: list[tuple[float, int | None]] = []
    item_samples: list[tuple[float, str | None, str | None]] = []
    lap_samples: list[tuple[float, tuple[int, int] | None]] = []
    spin_changes: list[tuple] = []
    previous_slots = None
    black_times: list[float] = []
    was_black = False
    index = -1
    try:
        while not cancelled() and cap.grab():
            index += 1
            if index % coin_step and index % black_step and index % item_step and index % lap_step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Cannot decode video at {index / fps:.1f}s")
            frame = game_frame(frame)
            seconds = index / fps
            black = is_black_frame(frame)
            if black and not was_black:
                black_times.append(seconds)
            was_black = black
            if index % coin_step == 0:
                samples.append((seconds, None if black else reader.read(frame)))
            if index % lap_step == 0:
                lap_samples.append((seconds, None if black else lap_reader.read(frame)))
            if index % item_step == 0:
                item, reserve = (None, None) if black else item_reader.read_pair(frame)
                item_samples.append((seconds, item, reserve))
            if index % black_step == 0:
                slot_frame = None if black else item_reader.aligned_frame(frame)
                if slot_frame is None:
                    previous_slots = None
                else:
                    height, width = slot_frame.shape[:2]
                    slots = []
                    edges = []
                    for x0, x1, y0, y1 in ((250, 385, 75, 205), (110, 195, 60, 145)):
                        region = slot_frame[round(y0 * height / 1080):round(y1 * height / 1080),
                                       round(x0 * width / 1920):round(x1 * width / 1920)]
                        small = cv2.resize(region, (32, 32), interpolation=cv2.INTER_AREA)
                        slots.append(cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16))
                    for x0, x1, y0, y1 in ((235, 400, 60, 225), (100, 205, 50, 155)):
                        region = slot_frame[round(y0 * height / 1080):round(y1 * height / 1080),
                                       round(x0 * width / 1920):round(x1 * width / 1920)]
                        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
                        h, w = hsv.shape[:2]
                        edge = hsv[round(.12 * h):round(.88 * h), round(.93 * w):]
                        edges.append(float(((edge[:, :, 0] >= 80) & (edge[:, :, 0] <= 115)
                                            & (edge[:, :, 1] >= 50)).mean()))
                    differences = ([float(np.abs(a - b).mean()) for a, b in zip(slots, previous_slots)]
                                   if previous_slots is not None else [0., 0.])
                    spin_changes.append((seconds, *differences, *edges))
                    previous_slots = slots
            if index % max(1, round(fps * 5)) == 0:
                timeline.hit_scanned_until = seconds
                progress(timeline)
        if cancelled():
            return False
        timeline.hit_events = classify_events(samples, black_times)
        timeline.lap_markers = classify_lap_markers(lap_samples, timeline.races, timeline.duration)
        timeline.item_spin_intervals = classify_spinning(spin_changes, samples, item_samples)
        timeline.item_held_intervals = classify_item_held(item_samples, timeline.item_spin_intervals)
        timeline.item_events = []
        timeline.hit_scan_version = HIT_SCAN_VERSION
        timeline.hit_scanned_until = timeline.duration
        timeline.save()
        progress(timeline)
        return True
    finally:
        cap.release()
