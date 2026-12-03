"""Read final player totals in Video Review without altering race evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from difflib import SequenceMatcher
import unicodedata

import cv2
import pytesseract

from mktracker.detection.match_results import MatchResultDetector
from mktracker.detection.match_results_model import (
    _LAYOUTS, _small_team_x_shift, final_card_layout, read_final_standings_rows,
)
from mktracker.detection.name_model import NameModelReader
from mktracker.detection.team_results import _band_team_color, _bands, _layout_shift, _plus_rows, _read_sheet, _sheet
from mktracker.match_record import FinalStandings
from mktracker.player_placements import placement_players, video_placement_races
from mktracker.recording_score import accounts_for_missing_points, recording_score_target
from mktracker.results_table import recording_standings
from mktracker.team_scoring import TEAM_COLOR_ORDER, local_final_standings, team_format_from_colors
from mktracker.video_analysis import _at_analysis_size, _sample_window
from mktracker.video_result_checks import read_final_team_totals
from mktracker.video_timeline import FINAL_CARD_SCAN_VERSION, VideoFinalCard, VideoTimeline

_RAISED_TAG_SYMBOLS = str.maketrans("", "", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _identity_key(name: str) -> str:
    text = unicodedata.normalize("NFKC", name.translate(_RAISED_TAG_SYMBOLS)).casefold()
    return "".join(char for char in text if char.isalnum())


class _RecordingRoster:
    """Match final-card spellings to known identities, scoped to the observed team."""

    def __init__(self, races) -> None:
        team_colors = {race.number: dict(race.team_colors) for race in races}
        self.members = []
        for player in placement_players(races, {}):
            if not player.results or player.uncertain:
                continue
            keys = {_identity_key(name) for name in
                    player.aliases | {player.name, *(row.name for row in player.results.values())}}
            colors = {team_colors[number].get(row.rank) for number, row in player.results.items()}
            self.members.append((player.name, keys - {""}, colors - {None}))

    def resolve(self, name: str, color: str | None) -> str | None:
        key = _identity_key(name)
        if not key:
            return None
        candidates = [(label, keys) for label, keys, colors in self.members
                      if color is None or not colors or color in colors]
        exact = [label for label, keys in candidates if key in keys]
        if exact:
            return exact[0] if len(exact) == 1 else None
        if len(key) < 2:
            return None
        digits = tuple(char for char in key if char.isdecimal())
        scored = sorted(((max((SequenceMatcher(None, key, other, autojunk=False).ratio()
                               for other in keys if tuple(char for char in other if char.isdecimal()) == digits),
                              default=0), label) for label, keys in candidates), reverse=True)
        if scored and scored[0][0] >= .72:
            runner_up = scored[1][0] if len(scored) > 1 else 0
            return scored[0][1] if scored[0][0] >= .79 and scored[0][0] - runner_up >= .09 else None
        # A late substitute may appear only on the final card. Preserve the
        # spelling only if independent complete cards agree on that identity.
        return name.strip() if len(key) >= 3 else None


def _column_colors(mode: str, room_size: int) -> tuple[str | None, ...]:
    if mode == "No Teams":
        return (None,) if room_size <= 12 else (None, None)
    colors = TEAM_COLOR_ORDER[mode]
    return tuple(color for color in colors for _ in range(2 if mode == "Two Teams" and room_size == 24 else 1))


def _score(text: str) -> int | None:
    text = text.strip()
    return int(text) if text.isascii() and text.isdecimal() and 1 <= len(text) <= 3 else None


def _read_cell(crop, color: str | None, *, digits: bool = False) -> str:
    binarize = {
        "red": MatchResultDetector._binarise_red,
        "blue": MatchResultDetector._binarise_blue,
        "yellow": MatchResultDetector._binarise_yellow,
        "green": MatchResultDetector._binarise_green,
        None: MatchResultDetector._binarise_no_teams,
    }[color]
    binary = binarize(crop)
    if binary is None or not binary.size:
        return ""
    expanded = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    expanded = cv2.copyMakeBorder(expanded, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
    config = "--psm 7" + (" -c tessedit_char_whitelist=0123456789" if digits else "")
    return pytesseract.image_to_string(expanded, config=config).strip()


def _card_rows(frame, mode, room_size, roster, reader):
    layout = final_card_layout(mode, room_size)
    first, pitch, columns = _LAYOUTS[layout]
    colors = _column_colors(mode, room_size)
    shift = _small_team_x_shift(frame) if layout == "two_teams_small" else 0
    model_rows = (read_final_standings_rows(frame, teams=mode, player_count=room_size,
                                          reader=reader, verify_team_totals=False)
                  if reader is not None and not reader.disabled else [])
    predictions = {(column, row): (name, points) for column, row, name, points in model_rows}
    result = []
    for column, ((left, right, score_left, score_right), color) in enumerate(zip(columns, colors)):
        for row in range(room_size // len(columns)):
            center = first + row * pitch
            name, points = predictions.get((column, row), ("", None))
            name = roster.resolve(name, color)
            if name is None:
                # A compact binarized crop recovers names lost in the wide
                # chevron pattern, such as Will on the October blue card.
                name_crop = frame[center - 23:center + 23, left + shift:min(right, left + 247) + shift]
                name = roster.resolve(_read_cell(name_crop, color), color)
            if points is None:
                score_crop = frame[center - 23:center + 23, score_left + shift:score_right + shift]
                points = _score(_read_cell(score_crop, color, digits=True))
            if name is None or points is None:
                return []
            result.append((column, row, name, points))
    return result


def _verified_layout(rows, mode: str, room_size: int, team_totals: dict[str, int]) -> FinalStandings | None:
    if len({_identity_key(name) for _, _, name, _ in rows}) != room_size:
        return None
    per_column: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for column, row, _, points in rows:
        per_column[column].append((row, points))
    for cells in per_column.values():
        ranked = [points for _, points in sorted(cells)]
        if ranked != sorted(ranked, reverse=True):
            return None
    result = local_final_standings(rows, mode, room_size)
    if result is None:
        return None
    if mode in TEAM_COLOR_ORDER:
        teams = [replace(team, color=color) for color, team in zip(TEAM_COLOR_ORDER[mode], result.teams)]
        if {team.color: team.points for team in teams} != team_totals:
            return None
        return replace(result, teams=teams)
    return result


def _standing_key(standings: FinalStandings) -> tuple:
    if standings.teams:
        return tuple(sorted((team.color, _identity_key(row.name), row.score)
                            for team in standings.teams for row in team.players))
    return tuple(sorted((None, _identity_key(row.name), row.score) for row in standings.players))


class _CardVotes:
    def __init__(self) -> None:
        self.counts = Counter()
        self.samples = {}
        self.frames = set()

    def add(self, standings: FinalStandings, seconds: float, frame_id: int) -> None:
        if frame_id in self.frames:
            return
        self.frames.add(frame_id)
        key = _standing_key(standings)
        self.counts[key] += 1
        self.samples[key] = (standings, seconds)

    def verified(self, source: str) -> VideoFinalCard | None:
        if len(self.counts) == 1:
            key, = self.counts
            if self.counts[key] >= 2:
                standings, seconds = self.samples[key]
                return VideoFinalCard(standings, seconds, source, self.counts[key])
        return None


def _running_score_rows(frame, roster, reader):
    width, height = frame.shape[1], frame.shape[0]
    bands = _bands(frame)
    if len(bands) != 12:
        return []
    shift = _layout_shift(frame, bands)
    if _plus_rows(frame, bands, shift):
        return []
    colors = [_band_team_color(frame, band, shift) for band in bands]
    if Counter(colors) != {"red": 6, "blue": 6}:
        return []
    score_left, score_right = round(width * (.932 + shift)), round(width * (.983 + shift))
    score_crops = [frame[(a + b) // 2 - 24:(a + b) // 2 + 24, score_left:score_right] for a, b in bands]
    if reader is not None and not reader.disabled:
        names = reader.predict_crops([frame[a + 8:b - 5, round(width * (.69 + shift)):round(width * (.865 + shift))]
                                      for a, b in bands])
        scores = reader.predict_crops(score_crops, width=64)
    else:
        names = _read_sheet(_sheet(frame, bands, .69 + shift, .865 + shift, 730), 12)
        scores = _read_sheet(_sheet(frame, bands, .932 + shift, .983 + shift, 148), 12, digits=True)
    if len(names) != 12 or len(scores) != 12:
        return []
    groups = defaultdict(list)
    for index, (color, (raw_name, _), (raw_score, _)) in enumerate(zip(colors, names, scores)):
        name = roster.resolve(raw_name, color)
        a, b = bands[index]
        if name is None:
            crop = frame[max(0, a + 4):min(height, b - 4),
                         round(width * (.69 + shift)):round(width * (.82 + shift))]
            name = roster.resolve(_read_cell(crop, color), color)
        points = _score(raw_score)
        if points is None:
            points = _score(_read_cell(score_crops[index], color, digits=True))
        if name is None or points is None:
            return []
        groups[color].append((name, points))
    return [(column, row, name, points) for column, color in enumerate(("red", "blue"))
            for row, (name, points) in enumerate(sorted(groups[color], key=lambda item: -item[1]))]


def _room_format(timeline, races):
    modes = {team_format_from_colors(set(dict(race.team_colors).values()))
             for race in races if race.complete and len(race.team_colors) == race.expected}
    modes.discard(None)
    if timeline.rules_teams:
        modes.add(timeline.rules_teams)
    if any(race.result_format == "individual" for race in timeline.races):
        modes.add("No Teams")
    sizes = {race.expected for race in races if race.expected}
    if len(modes) == len(sizes) == 1:
        return next(iter(modes)), next(iter(sizes))
    return None, None


def scan_final_standings(timeline: VideoTimeline, *, cancelled=lambda: False, force: bool = False) -> bool:
    """Verify the final card across frames and cache it separately from placements."""
    if cancelled() or not timeline.complete or (not force and not timeline.needs_final_card_scan):
        return False
    anchor = next((race.results for race in reversed(timeline.races) if race.results is not None), None)
    races = video_placement_races(timeline)
    mode, room_size = _room_format(timeline, races)
    if anchor is None or mode is None:
        return False
    roster = _RecordingRoster(races)
    race_table, scored = recording_standings(races, {})
    recorded_totals = {team.color: team.points for team in race_table.teams or []}
    target = recording_score_target(timeline, races)
    partial_table, _ = recording_standings(races, {}, include_partial=True, expected_rule=mode)
    use_score_panel = (
        mode == "Two Teams" and room_size == 12 and target is not None
        and set(timeline.final_team_totals) == {"red", "blue"}
        and timeline.final_result_source == "score panel"
        and timeline.final_result_at is not None and anchor < timeline.final_result_at <= anchor + 45
    )
    use_running_scores = (mode == "Two Teams" and room_size == 12 and
                          timeline.rules_race_count == len(races) == scored
                          and (not timeline.final_team_totals or timeline.final_team_totals == recorded_totals))
    model_available = NameModelReader.available() if mode == "No Teams" else NameModelReader.color_available()
    reader = NameModelReader(color=mode != "No Teams") if model_available else None
    cap = cv2.VideoCapture(timeline.source)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {timeline.source}")
    official, running = _CardVotes(), _CardVotes()
    saw_card = False
    try:
        start = anchor + 2.5
        end = min(timeline.duration, anchor + 50)
        if timeline.final_result_source == "final card" and timeline.final_result_at is not None:
            start = max(start, timeline.final_result_at - 9)
            end = min(end, timeline.final_result_at + 3)
        seen = set()
        for seconds, frame in _sample_window(cap, start, end, interval=.75, cancelled=cancelled):
            frame = _at_analysis_size(frame)
            frame_id = hash(frame.tobytes())
            if frame_id in seen:
                continue
            seen.add(frame_id)
            if MatchResultDetector._has_result_banner(frame, teams=mode):
                saw_card = True
                totals = {}
                if mode != "No Teams":
                    totals, source = read_final_team_totals(frame, teams=mode, room_size=room_size)
                    if not totals or source != "final card":
                        continue
                    if timeline.final_result_source == "final card" and totals != timeline.final_team_totals:
                        continue
                rows = _card_rows(frame, mode, room_size, roster, reader)
                if card := _verified_layout(rows, mode, room_size, totals):
                    official.add(card, seconds, frame_id)
            elif not saw_card and seconds <= anchor + (15 if use_score_panel else 11):
                if use_running_scores or use_score_panel:
                    rows = _running_score_rows(frame, roster, None if use_score_panel else reader)
                    totals = timeline.final_team_totals if use_score_panel else recorded_totals
                    if board := _verified_layout(rows, mode, room_size, totals):
                        complete_match = use_running_scores and _standing_key(board) == _standing_key(race_table)
                        recovered = use_score_panel and accounts_for_missing_points(
                            races, partial_table, board, *target,
                        )
                        if complete_match or recovered:
                            running.add(board, seconds, frame_id)
        if cancelled():
            return False
        card = official.verified("final card")
        if card is None and not saw_card and timeline.final_result_source != "final card":
            card = running.verified("closing scoreboard")
        previous = timeline.final_card
        if (previous is not None and card is None and len(official.counts) <= 1
                and not any(count >= 2 for count in official.counts.values())):
            # A retry with an unavailable reader or a partial pass adds no
            # corroborated contradiction to a card already verified for this file.
            card = previous
        timeline.final_card = card
        timeline.final_card_scan_version = FINAL_CARD_SCAN_VERSION
        if card is not None:
            timeline.final_card_status = "verified"
        elif len(official.counts) > 1:
            timeline.final_card_status = "conflicting"
        else:
            timeline.final_card_status = "incomplete" if saw_card else "unavailable"
        timeline.save()
        return True
    except pytesseract.TesseractNotFoundError:
        return False
    finally:
        cap.release()
        if reader is not None:
            reader.close()
