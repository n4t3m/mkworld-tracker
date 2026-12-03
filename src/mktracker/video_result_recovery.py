"""Revisit flagged race windows and merge corroborated results into the cache."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from statistics import median

import cv2
import pytesseract

from mktracker.detection.name_consensus import PlacementConsensus, name_key, similar_names
from mktracker.detection.name_model import NameModelReader
from mktracker.detection.race_results import RaceResultDetector
from mktracker.detection.race_finish import RaceFinishDetector
from mktracker.detection.team_results import _bands, _layout_shift, _plus_rows
from mktracker.detection.track_select import TrackSelectDetector
from mktracker.player_placements import load_player_corrections, video_placement_races
from mktracker.recording_quality import RaceQuality, RecordingQuality, recording_quality
from mktracker.recording_score import score_total
from mktracker.team_scoring import points_for_place, team_format_from_colors
from mktracker.video_analysis import _at_analysis_size, _read_result_frame, _sample_window, read_course
from mktracker.video_timeline import VideoRace, VideoTimeline


def saved_recording_quality(timeline: VideoTimeline) -> RecordingQuality:
    try:
        corrections = load_player_corrections(timeline.player_corrections_path)
    except (OSError, ValueError):
        return recording_quality(timeline, {}, corrections_unreadable=True)
    return recording_quality(timeline, corrections)


def needs_result_gap_retry(timeline: VideoTimeline) -> bool:
    if not timeline.complete or not timeline.races:
        return False
    quality = saved_recording_quality(timeline)
    return not quality.corrections_unreadable and any(
        not race.ready and not race.attempted for race in quality.races
    )


def _result_window(timeline: VideoTimeline, number: int) -> tuple[float, float]:
    race = timeline.races[number - 1]
    end = timeline.duration
    if number < len(timeline.races):
        next_start = timeline.races[number].start
        # A fallback start can be the previous FINISH rather than a course preview.
        anchor = race.results if race.results is not None else race.finish
        if next_start > (anchor + 2 if anchor is not None else race.start):
            end = min(end, next_start)
    if race.results is not None:
        return max(race.start, race.results - 2, 0), min(end, race.results + 10)
    if race.finish is not None:
        return race.finish + 2, min(end, race.finish + 35)
    return max(race.start, end - 35, 0), end


def _agrees_with_saved_board(result: dict, locked: dict[int, str]) -> bool:
    matches = conflicts = moved = 0
    saved_ranks = {key: rank for rank, key in locked.items()}
    for rank, name in result.get("results", ()):
        key = name_key(name)
        if key in saved_ranks and saved_ranks[key] != rank:
            moved += 1
        if rank in locked:
            if similar_names(locked[rank], key):
                matches += 1
            else:
                conflicts += 1
    return moved < 2 and (conflicts < 2 or matches >= conflicts)


@dataclass
class _RecoveryReads:
    roster: list[str]
    names: PlacementConsensus = field(init=False)
    format_counts: Counter = field(default_factory=Counter)
    colors: dict[int, Counter] = field(default_factory=lambda: defaultdict(Counter))
    first_board: float | None = None

    def __post_init__(self) -> None:
        self.names = PlacementConsensus(self.roster)

    def add(self, result: dict, seconds: float, frame_id: int) -> None:
        if not self.names.add(result, frame_id=frame_id):
            return
        if (result.get("results") or result.get("row_centers")) and self.first_board is None:
            self.first_board = seconds
        if mode := result.get("result_format"):
            self.format_counts[mode] += 1
        for rank, color in result.get("team_colors", {}).items():
            self.colors[rank][color] += 1


def _roster_matches(placements, roster: list[str]) -> dict[int, str]:
    candidates = {name_key(name): name for name in roster}
    matched = {}
    for rank, name in placements:
        key = name_key(name)
        if key in candidates:
            matched[rank] = candidates[key]
        else:
            options = [candidate for other, candidate in candidates.items() if similar_names(key, other)]
            if len(options) == 1:
                matched[rank] = options[0]
    counts = Counter(name_key(name) for name in matched.values())
    return {rank: name for rank, name in matched.items() if counts[name_key(name)] == 1}


def _merge_recovered(
    race: VideoRace, report: RaceQuality, reads: _RecoveryReads, *, adjacent_roster: list[str] | None = None,
) -> None:
    original = dict(race.placements)
    updated = dict(original)
    evidence = reads.names.evidence()
    targets = set(report.unresolved_ranks)
    placements = reads.names.placements()
    matches = _roster_matches(placements, adjacent_roster or [])
    credible = []
    for rank, name in placements:
        entry = evidence[str(rank)]
        repeated = (entry.get("frames", 0) >= 2 and entry.get("agreement", 0) >= .7
                    and entry.get("spelling_agreement", 0) >= .6 and not entry.get("glyph_review"))
        roster_supported = rank in matches and entry["frames"] >= 3 and entry["agreement"] >= .72
        if repeated or roster_supported:
            credible.append((rank, name))
    for rank, name in credible:
        if rank in original and rank not in targets:
            continue
        entry = evidence[str(rank)]
        if rank not in original and rank in matches:
            entry["raw_name"] = name
            name = matches[rank]
            entry["session_match"] = {"name": name, "result_races": 1}
        key = name_key(name)
        if any(other_rank != rank and name_key(other) == key for other_rank, other in updated.items()):
            continue
        prior = race.placement_evidence.get(str(rank), {})
        if rank not in original:
            updated[rank] = name
        elif key != name_key(original[rank]):
            # A different name on a previously saved rank needs stronger
            # evidence than a matching second read, especially during the scroll.
            if (entry.get("status") != "confirmed" or
                    entry["frames"] <= prior.get("frames", 0)):
                continue
            updated[rank] = name
        else:
            name = original[rank]
            if entry.get("status") != "confirmed" and entry["frames"] <= prior.get("frames", 0):
                continue
        if rank in original and updated[rank] != original[rank]:
            entry["raw_name"] = prior.get("raw_name", original[rank])
        race.placement_evidence[str(rank)] = {**prior, **entry}
    race.placements = [[rank, name] for rank, name in sorted(updated.items())]
    if race.results is None and updated and reads.first_board is not None:
        race.results = reads.first_board
    if reads.format_counts["team"] >= 2:
        race.result_format = "team"
    elif (reads.format_counts["individual"] >= 2 and not reads.format_counts["team"]
          and not race.team_colors and not report.team_issue):
        race.result_format = "individual"
    for rank, choices in reads.colors.items():
        color, support = choices.most_common(1)[0]
        if rank in updated and support >= 2 and support * 4 >= choices.total() * 3:
            race.team_colors.setdefault(str(rank), color)
            race.result_format = "team"


def _read_window(cap, start, end, race, report, detector, dark, color, cancelled,
                 *, interval=.25) -> _RecoveryReads:
    reads = _RecoveryReads(race.preview_players)
    locked = {rank: name_key(name) for rank, name in race.placements if rank not in report.unresolved_ranks}
    names_needed = report.board_issue or bool(report.unresolved_ranks)
    overall_streak = 0
    for seconds, frame in _sample_window(cap, start, end, interval=interval, cancelled=cancelled):
        frame = _at_analysis_size(frame)
        if names_needed:
            result = _read_result_frame(frame, detector, dark, color)
        else:
            result = detector.detect(frame, teams=True, model_only=True, rank_only=True,
                                     dark_model=dark if dark is not None and not dark.disabled else None,
                                     color_model=color if color is not None and not color.disabled else None)
        if result and result.get("type") == "race":
            if _agrees_with_saved_board(result, locked):
                reads.add(result, seconds, hash(frame.tobytes()))
                overall_streak = 0
        elif (result and result.get("type") == "overall" and reads.first_board is not None
              and seconds >= (race.results if race.results is not None else reads.first_board)):
            overall_streak += 1
            if overall_streak >= 3:
                break
    return reads


def retry_result_gaps(
    timeline: VideoTimeline, *, progress=lambda timeline: None, cancelled=lambda: False, force: bool = False,
) -> None:
    """Scan bounded windows for pending gaps, without changing the correction file."""
    if not timeline.complete or cancelled():
        return
    try:
        corrections = load_player_corrections(timeline.player_corrections_path)
    except (OSError, ValueError):
        return
    pending = [race for race in recording_quality(timeline, corrections).races
               if not race.ready and (force or not race.attempted)]
    if not pending:
        return

    cap = cv2.VideoCapture(timeline.source)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {timeline.source}")
    dark = NameModelReader() if NameModelReader.available() else None
    color = NameModelReader(color=True) if NameModelReader.color_available() else None
    detector = RaceResultDetector()
    try:
        for report in pending:
            if cancelled():
                return
            race = timeline.races[report.number - 1]
            start, end = _result_window(timeline, report.number)
            reads = _read_window(cap, start, end, race, report, detector, dark, color, cancelled)
            if cancelled():
                return
            _merge_recovered(race, report, reads)
            updated = recording_quality(timeline, corrections).races[report.number - 1]
            race.result_retry = updated.retry_key
            timeline.save()
            progress(timeline)
    except pytesseract.TesseractNotFoundError:
        # Model-only reads remain usable where available. Leave this attempt
        # pending if the needed fallback reader is absent.
        return
    finally:
        cap.release()
        if dark is not None:
            dark.close()
        if color is not None:
            color.close()


def _unreported_board_windows(timeline: VideoTimeline) -> list[tuple[int, float, float]]:
    lengths = [race.finish - race.start for race in timeline.races
               if race.finish is not None and race.finish - race.start >= 45]
    if len(lengths) < 4:
        return []
    typical = median(lengths)
    return [(index, race.start + typical * .55, race.finish - 38)
            for index, race in enumerate(timeline.races)
            if race.finish is not None and race.results is not None
            and race.finish - race.start > typical * 1.55]


def _visible_course_after(cap, start: float, end: float, reader, cancelled):
    # A new course preview has both the roster panel and a catalog course.
    for seconds, frame in _sample_window(cap, start, end, interval=1, cancelled=cancelled):
        frame = _at_analysis_size(frame)
        if TrackSelectDetector.has_player_panel(frame) and (course := read_course(frame, reader)):
            return seconds, course
    return None


def _visible_finish_before(cap, start: float, end: float, cancelled):
    detector = RaceFinishDetector()
    return next((seconds for seconds, frame in _sample_window(cap, start, end, interval=.5, cancelled=cancelled)
                 if detector.is_active(_at_analysis_size(frame))), None)


def _find_unreported_board(cap, start, end, race, room_size, detector, dark, color, cancelled, *, source):
    attempted_until = start
    roster = {name_key(name) for name in race.preview_players}
    roster.update(name_key(name) for _, name in race.placements)
    report = RaceQuality(0, race.track, start, "", "", "", expected=room_size, board_issue=True)
    for seconds, frame in _sample_window(cap, start, end, interval=1, cancelled=cancelled):
        if seconds < attempted_until:
            continue
        frame = _at_analysis_size(frame)
        individual = race.result_format == "individual"
        if individual:
            is_board = detector.has_race_results(frame)
        else:
            bands = _bands(frame)
            is_board = len(bands) >= 8 and _plus_rows(frame, bands, _layout_shift(frame, bands)) >= 3
        if not is_board:
            continue
        attempted_until = seconds + 9
        found = VideoRace(race.start, race.track, preview_players=race.preview_players.copy(),
                          review_note="Recovered a result board between saved race boundaries.")
        # Use a separate capture. Reading the exact result window must not
        # reposition the coarse search while that search is still iterating.
        exact = cv2.VideoCapture(source)
        try:
            if not exact.isOpened():
                raise ValueError(f"Cannot open video: {source}")
            reads = _read_window(exact, max(start, seconds - 2), min(end + 8, seconds + 9),
                                 found, report, detector, dark, color, cancelled, interval=.125)
        finally:
            exact.release()
        if cancelled():
            return None
        _merge_recovered(found, report, reads, adjacent_roster=[name for _, name in race.placements])
        ranks = {rank for rank, _ in found.placements}
        keys = {name_key(name) for _, name in found.placements}
        same_format = (found.result_format == "individual" if individual else
                       len(found.team_colors) == room_size
                       and set(found.team_colors.values()) == set(race.team_colors.values()))
        if (found.results is not None and ranks == set(range(1, room_size + 1))
                and len(keys & roster) >= room_size // 2 and same_format):
            return found
    return None


def _missing_board_target(timeline: VideoTimeline) -> tuple[int, int] | None:
    boards = video_placement_races(timeline)
    sizes = {board.expected for board in boards if board.expected}
    if len(sizes) != 1:
        return None
    room_size, = sizes
    official = (score_total(timeline.final_card.standings) if timeline.final_card else
                sum(timeline.final_team_totals.values()))
    race_points = sum(points_for_place(rank, room_size) for rank in range(1, room_size + 1))
    remaining = ((timeline.rules_race_count - len(boards)) if timeline.rules_race_count is not None else
                 (official - len(boards) * race_points) // race_points)
    return (room_size, remaining) if remaining > 0 else None


def _missing_board_key(timeline: VideoTimeline) -> str:
    return str((3, timeline.rules_race_count, sorted(timeline.final_team_totals.items()),
                score_total(timeline.final_card.standings) if timeline.final_card else None,
                [(race.start, race.finish, race.results) for race in timeline.races]))


def needs_missing_board_scan(timeline: VideoTimeline) -> bool:
    return bool(timeline.complete and timeline.missing_board_scan_key != _missing_board_key(timeline)
                and _unreported_board_windows(timeline) and _missing_board_target(timeline))


def recover_missing_boards(
    timeline: VideoTimeline, *, progress=lambda timeline: None, cancelled=lambda: False, force: bool = False,
) -> None:
    """Search unusually long race intervals when rules or game scores imply missing boards."""
    if not timeline.complete or cancelled() or (target := _missing_board_target(timeline)) is None:
        return
    room_size, remaining = target
    key = _missing_board_key(timeline)
    if not force and timeline.missing_board_scan_key == key:
        return
    windows = _unreported_board_windows(timeline)
    if not windows:
        timeline.missing_board_scan_key = key
        timeline.save()
        return
    cap = cv2.VideoCapture(timeline.source)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {timeline.source}")
    dark = NameModelReader() if NameModelReader.available() else None
    color = NameModelReader(color=True) if NameModelReader.color_available() else None
    detector = RaceResultDetector()
    try:
        for index, start, end in reversed(windows):
            if cancelled() or remaining <= 0:
                break
            race = timeline.races[index]
            evidence_race = race
            if not race.team_colors and timeline.rules_teams == "No Teams":
                evidence_race = replace(race, result_format="individual")
            if not race.placements or (not race.team_colors and evidence_race.result_format != "individual"):
                continue
            found = _find_unreported_board(cap, start, end, evidence_race, room_size, detector, dark, color,
                                           cancelled, source=timeline.source)
            if found is None:
                continue
            found.finish = _visible_finish_before(cap, max(start, found.results - 18), found.results, cancelled)
            course = _visible_course_after(cap, found.results + 22, min(found.results + 88, race.finish - 10),
                                           dark, cancelled)
            if cancelled():
                return
            new_start, new_course = course or (found.results + 6, "Unknown course")
            timeline.races[index:index + 1] = [
                found, replace(race, start=new_start, track=new_course,
                               review_note="Course preview recovered." if course else
                               "The course preview was not confirmed after the recovered result board."),
            ]
            remaining -= 1
            starts = [entry.start for entry in timeline.races]
            for marker in timeline.lap_markers:
                marker["race_index"] = max(0, bisect_right(starts, marker["seconds"]) - 1)
            timeline.save()
            progress(timeline)
        if not cancelled():
            timeline.missing_board_scan_key = _missing_board_key(timeline)
            timeline.save()
    except pytesseract.TesseractNotFoundError:
        return
    finally:
        cap.release()
        if dark is not None:
            dark.close()
        if color is not None:
            color.close()
