"""Sample scoreboard totals only where adjacent race rosters changed."""
from __future__ import annotations

from collections import defaultdict
import hashlib

import cv2

from mktracker.detection.name_consensus import similar_names
from mktracker.detection.name_model import NameModelReader
from mktracker.detection.team_results import _band_team_color, _bands, _layout_shift, _plus_rows
from mktracker.video_analysis import _at_analysis_size, _sample_window
from mktracker.video_final_standings import _identity_key, _read_cell, _score
from mktracker.video_roster import RosterRow, roster_changes
from mktracker.video_timeline import ROSTER_SCORE_SCAN_VERSION, VideoTimeline


def _targets(timeline: VideoTimeline) -> dict[int, dict[int, RosterRow]]:
    changes, histories = roster_changes(timeline, {})
    targets: dict[int, dict[int, RosterRow]] = defaultdict(dict)
    for change in changes:
        if len(change.before) != 1 or len(change.after) != 1:
            continue
        old, new = change.before[0], change.after[0]
        previous = [row for row in histories[new.identity] if row.race < old.race]
        for row in (old, new, *previous[-1:]):
            if row.color:
                targets[row.race][row.placement.rank] = row
    return targets


def _scan_key(timeline: VideoTimeline, targets: dict[int, dict[int, RosterRow]]) -> str:
    inputs = [(number, timeline.races[number - 1].results,
               [(rank, row.placement.name, row.color, row.room_size) for rank, row in sorted(rows.items())])
              for number, rows in sorted(targets.items())]
    return hashlib.sha256(repr((ROSTER_SCORE_SCAN_VERSION, inputs)).encode()).hexdigest()


def needs_roster_score_scan(timeline: VideoTimeline) -> bool:
    if not timeline.complete:
        return False
    targets = _targets(timeline)
    return bool(targets or timeline.roster_scores) and timeline.roster_score_scan_key != _scan_key(timeline, targets)


def _score_rows(frame, targets: dict[int, RosterRow]) -> dict[int, int]:
    bands = _bands(frame)
    if len(bands) < 8:
        return {}
    shift = _layout_shift(frame, bands)
    width = frame.shape[1]
    result = {}
    full_small_board = len(bands) == 12 and all(row.room_size == 12 for row in targets.values())
    for index, (top, bottom) in enumerate(bands, 1):
        color = _band_team_color(frame, (top, bottom), shift)
        candidates = {rank: row for rank, row in targets.items() if row.color == color}
        if not candidates or _plus_rows(frame, [(top, bottom)], shift):
            continue
        if full_small_board:
            candidates = {rank: row for rank, row in candidates.items() if rank == index}
        if not candidates:
            continue

        def crop(left, right, padding=12):
            return frame[top + padding:bottom - padding,
                         round(width * (left + shift)):round(width * (right + shift))]

        actual = _read_cell(crop(.688, .87, padding=7), color)
        actual_key = _identity_key(actual)
        if not actual_key:
            continue
        matches = [rank for rank, row in candidates.items() if actual_key == _identity_key(row.placement.name)]
        if not matches:
            rank = _score(_read_cell(crop(.606, .638), color, digits=True))
            row = candidates.get(rank)
            if row is not None and not row.npc and similar_names(actual, row.placement.name):
                matches.append(rank)
        if len(matches) != 1:
            continue
        # A tight crop excludes dark background decorations that can be read
        # as trailing digits. Use the wider crop for three-digit scores.
        tight = _score(_read_cell(crop(.936, .976), color, digits=True))
        wide = _score(_read_cell(crop(.932, .983), color, digits=True))
        score = tight if tight is not None else wide
        if wide is not None and wide >= 100 and str(wide).endswith(str(tight)):
            score = wide
        if score is not None and score > 0:
            rank, = matches
            if rank in result:
                # The same name should never occupy two visible rows.
                return {}
            result[rank] = score
    return result


def scan_roster_scores(timeline: VideoTimeline, *, cancelled=lambda: False, force=False) -> bool:
    if not timeline.complete or cancelled():
        return False
    targets = _targets(timeline)
    key = _scan_key(timeline, targets)
    if not (targets or timeline.roster_scores) or (not force and timeline.roster_score_scan_key == key):
        return False
    if targets and not NameModelReader.color_available():
        return False
    cap = cv2.VideoCapture(timeline.source) if targets else None
    readings = {}
    try:
        if cap is not None and not cap.isOpened():
            return False
        for number, ranks in sorted(targets.items()):
            anchor = timeline.races[number - 1].results
            votes = defaultdict(lambda: defaultdict(list))
            seen = set()
            for seconds, frame in _sample_window(cap, anchor + 1.5, min(anchor + 8, timeline.duration),
                                                 interval=.5, cancelled=cancelled):
                frame = _at_analysis_size(frame)
                frame_id = hash(frame.tobytes())
                if frame_id in seen:
                    continue
                seen.add(frame_id)
                for rank, points in _score_rows(frame, ranks).items():
                    votes[rank][points].append(seconds)
            accepted = {}
            for rank, by_points in votes.items():
                ordered = sorted(by_points.items(), key=lambda entry: len(entry[1]), reverse=True)
                points, times = ordered[0]
                if len(times) >= 2 and (len(ordered) == 1 or len(times) > len(ordered[1][1])):
                    accepted[str(rank)] = {"points": points, "seconds": times[0], "frames": len(times),
                                           "anchor": anchor, "name": ranks[rank].placement.name,
                                           "color": ranks[rank].color}
            if accepted:
                readings[str(number)] = accepted
    finally:
        if cap is not None:
            cap.release()
    if cancelled():
        return False
    if key != timeline.roster_score_scan_key or readings:
        timeline.roster_scores = readings
    timeline.roster_score_scan_key = key
    timeline.save()
    return True
