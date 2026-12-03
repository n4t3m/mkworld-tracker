"""Compare cached race results against recorded game rules and final scores."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
import pytesseract

from mktracker.detection.match_results import MatchResultDetector
from mktracker.detection.match_results_model import _TEAM_TOTAL_CROPS, _small_team_x_shift
from mktracker.detection.match_settings import MatchSettingsDetector
from mktracker.player_placements import video_placement_races
from mktracker.team_scoring import TEAM_COLOR_ORDER, team_format_from_colors
from mktracker.video_analysis import _at_analysis_size, _sample_window
from mktracker.video_timeline import VideoTimeline


def read_final_team_totals(frame, *, teams: str, room_size: int) -> tuple[dict[str, int], str]:
    """Read the large numbers only after recognizing the game's final card."""
    if teams not in TEAM_COLOR_ORDER:
        return {}, ""
    banner = MatchResultDetector._has_result_banner(frame, teams=teams)
    panel_shift = -.10
    if not banner and not (teams == "Two Teams" and room_size == 12
                           and MatchResultDetector.has_two_team_points_panel(frame, row_shift=panel_shift)):
        return {}, ""
    if teams == "Two Teams":
        layout = "two_teams_small" if room_size <= 12 else "two_teams_large"
    else:
        layout = teams.lower().replace(" ", "_")
    top, bottom, limits = _TEAM_TOTAL_CROPS[layout]
    if not banner:
        top += round(frame.shape[0] * panel_shift)
        bottom += round(frame.shape[0] * panel_shift)
    shift = _small_team_x_shift(frame) if layout == "two_teams_small" else 0
    totals = {}
    for color, (left, right) in zip(TEAM_COLOR_ORDER[teams], limits):
        padding = 28 if layout == "two_teams_small" else 12
        crop = frame[top:bottom, max(0, left + shift - padding):right + shift + padding]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 190]), np.array([179, 110, 255]))
        text = pytesseract.image_to_string(
            255 - white, config="--psm 7 -c tessedit_char_whitelist=0123456789",
        ).strip()
        if not (text.isascii() and text.isdecimal() and 1 <= len(text) <= 3):
            return {}, ""
        totals[color] = int(text)
    return (totals, "final card" if banner else "score panel") if sum(totals.values()) > 0 else ({}, "")


def scan_results_checks(timeline: VideoTimeline, *, cancelled=lambda: False) -> bool:
    """Read short setup and end-card windows once for an unchanged race timeline."""
    if not timeline.complete or not timeline.races or cancelled():
        return False
    last_board = next((race for race in reversed(timeline.races) if race.results is not None), None)
    boards = video_placement_races(timeline)
    formats = {team_format_from_colors(set(dict(board.team_colors).values()))
               for board in boards if board.complete and len(board.team_colors) == board.expected}
    formats.discard(None)
    room_size = max((board.expected or 0 for board in boards), default=0)

    def check_key() -> str:
        return str((4, timeline.races[0].start, last_board.results if last_board else None,
                    room_size, sorted(formats), timeline.rules_teams))

    if timeline.results_check_key == check_key():
        return False
    cap = cv2.VideoCapture(timeline.source)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {timeline.source}")
    try:
        rules = MatchSettingsDetector()
        votes = Counter()
        end = min(55, timeline.races[0].start, timeline.duration) if timeline.rules_race_count is None else 0
        seen = set()
        for _, frame in _sample_window(cap, 0, end, interval=.5, cancelled=cancelled):
            frame = _at_analysis_size(frame)
            frame_id = hash(frame.tobytes())
            if frame_id in seen:
                continue
            seen.add(frame_id)
            if settings := rules.detect(frame):
                response = (settings.race_count, settings.teams)
                votes[response] += 1
                if votes[response] >= 2:
                    timeline.rules_race_count, timeline.rules_teams = response
                    break

        observed_formats = formats.copy()
        if timeline.rules_teams in TEAM_COLOR_ORDER:
            observed_formats.add(timeline.rules_teams)
        if last_board is not None and len(observed_formats) == 1:
            mode, = observed_formats
            if room_size in (12, 24):
                _scan_final_card(cap, timeline, last_board.results, mode, room_size, cancelled)
        if cancelled():
            return False
        timeline.results_check_key = check_key()
        timeline.save()
        return True
    except pytesseract.TesseractNotFoundError:
        return False
    finally:
        cap.release()


def _scan_final_card(cap, timeline, anchor, mode, room_size, cancelled) -> None:
    seen = set()
    start = anchor + 3
    end = min(anchor + 45, timeline.duration)
    previous = None
    previous_at = start
    for seconds, frame in _sample_window(cap, start, end, interval=.5, cancelled=cancelled):
        frame = _at_analysis_size(frame)
        frame_id = hash(frame.tobytes())
        if frame_id in seen:
            continue
        seen.add(frame_id)
        totals, source = read_final_team_totals(frame, teams=mode, room_size=room_size)
        if totals:
            if totals == previous and seconds - previous_at <= 1.5:
                if source == "final card" or timeline.final_result_source != "final card":
                    timeline.final_team_totals = totals
                    timeline.final_result_at = seconds
                    timeline.final_result_source = source
            previous = totals
            previous_at = seconds
