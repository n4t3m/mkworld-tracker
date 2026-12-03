"""Discover recordings and reuse saved Video Review analysis."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from mktracker.detection.hit_events import HIT_SCAN_VERSION
from mktracker.player_placements import video_placement_races
from mktracker.recording_quality import RecordingQuality
from mktracker.video_analysis import analyze_video, finish_video_analysis, scan_team_layout
from mktracker.video_result_recovery import (
    needs_missing_board_scan, recover_missing_boards, retry_result_gaps, saved_recording_quality,
)
from mktracker.video_result_checks import scan_results_checks
from mktracker.video_roster_scores import scan_roster_scores
from mktracker.video_final_standings import scan_final_standings
from mktracker.video_timeline import VideoTimeline

VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".avi", ".mov", ".webm"})
VIDEO_FILTER = "Videos (" + " ".join(f"*{suffix}" for suffix in sorted(VIDEO_EXTENSIONS)) + ");;All files (*)"


@dataclass(frozen=True)
class LibraryRecording:
    path: Path
    modified_ns: int
    status: str
    results: str
    quality: RecordingQuality


def analysis_status(timeline: VideoTimeline) -> str:
    if not timeline.complete:
        return "Partial" if timeline.analyzed_until or timeline.races else "Not analyzed"
    if timeline.needs_team_scan or timeline.hit_scan_version < HIT_SCAN_VERSION:
        return "Follow-up needed"
    return "Analysis saved"


def results_coverage(timeline: VideoTimeline) -> str:
    races = video_placement_races(timeline)
    return f"{sum(race.complete for race in races)}/{len(races)} complete" if races else "—"


def discover_recordings(folders: list[Path], *, cancelled=lambda: False) -> tuple[list[LibraryRecording], list[Path]]:
    """Find supported videos in saved folders, without following directory links."""
    found: dict[Path, LibraryRecording] = {}
    unavailable: set[Path] = set()
    visited: set[Path] = set()
    for folder in folders:
        if cancelled():
            break

        def inaccessible(error: OSError) -> None:
            unavailable.add(Path(error.filename) if error.filename else folder)

        for directory, children, files in os.walk(folder, onerror=inaccessible):
            if cancelled():
                break
            directory_path = Path(directory)
            try:
                resolved = directory_path.resolve(strict=True)
            except (OSError, RuntimeError):
                unavailable.add(directory_path)
                children.clear()
                continue
            if resolved in visited or not resolved.is_relative_to(folder):
                children.clear()
                continue
            visited.add(resolved)
            for filename in files:
                if cancelled():
                    break
                path = directory_path / filename
                if path.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                try:
                    path = path.resolve(strict=True)
                    if path not in found and path.is_file():
                        timeline = VideoTimeline.load(str(path), 0)
                        found[path] = LibraryRecording(path, timeline.modified_ns, analysis_status(timeline),
                                                       results_coverage(timeline), saved_recording_quality(timeline))
                except (OSError, RuntimeError, TypeError, ValueError):
                    unavailable.add(path)
    recordings = sorted(found.values(), key=lambda item: (-item.modified_ns, str(item.path).casefold()))
    return recordings, sorted(unavailable, key=lambda path: str(path).casefold())


def analyze_library_recording(path: Path, *, progress=lambda timeline: None,
                              cancelled=lambda: False, force_retry: bool = False) -> VideoTimeline:
    """Analyze one queued source, resuming with any missing follow-up scans."""
    timeline = VideoTimeline.load(str(path), 0)
    if not timeline.complete and not cancelled():
        timeline = analyze_video(str(path), progress=progress, cancelled=cancelled)
    if timeline.complete and not cancelled():
        if scan_team_layout(timeline, cancelled=cancelled):
            progress(timeline)
        if scan_results_checks(timeline, cancelled=cancelled):
            progress(timeline)
        retry_result_gaps(timeline, progress=progress, cancelled=cancelled, force=force_retry)
        recover_missing_boards(timeline, progress=progress, cancelled=cancelled, force=force_retry)
        if scan_final_standings(timeline, cancelled=cancelled, force=force_retry):
            progress(timeline)
            if needs_missing_board_scan(timeline):
                recover_missing_boards(timeline, progress=progress, cancelled=cancelled)
        if scan_roster_scores(timeline, cancelled=cancelled, force=force_retry):
            progress(timeline)
    finish_video_analysis(timeline, progress=progress, cancelled=cancelled)
    return timeline
