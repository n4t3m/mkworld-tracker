"""Persistent video race timeline, independent of playback and match setup."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path

from mktracker.frame_geometry import FRAME_GEOMETRY_VERSION
from mktracker.json_storage import write_json
from mktracker.match_record import FinalStandings

TEAM_SCAN_VERSION = 1
FINAL_CARD_SCAN_VERSION = 2
ROSTER_SCORE_SCAN_VERSION = 2


def timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


@dataclass
class VideoRace:
    start: float
    track: str = "Unknown course"
    finish: float | None = None
    results: float | None = None
    placements: list[list] = field(default_factory=list)
    review_note: str = ""
    placement_evidence: dict[str, dict] = field(default_factory=dict)
    preview_players: list[str] = field(default_factory=list)
    highlighted_rank: int | None = None
    team_colors: dict[str, str] = field(default_factory=dict)
    result_format: str | None = None
    result_retry: str = ""


@dataclass
class VideoFinalCard:
    standings: FinalStandings
    seconds: float
    source: str
    frames: int


@dataclass
class VideoTimeline:
    source: str
    size: int
    modified_ns: int
    duration: float
    races: list[VideoRace] = field(default_factory=list)
    analyzed_until: float = 0.0
    complete: bool = False
    hit_events: list[dict] = field(default_factory=list)
    lap_markers: list[dict] = field(default_factory=list)
    hit_scan_version: int = 0
    hit_scanned_until: float = 0.0
    item_events: list[dict] = field(default_factory=list)
    item_spin_intervals: list[dict] = field(default_factory=list)
    item_held_intervals: list[dict] = field(default_factory=list)
    team_scan_version: int = 0
    rules_race_count: int | None = None
    rules_teams: str | None = None
    final_team_totals: dict[str, int] = field(default_factory=dict)
    final_result_at: float | None = None
    final_result_source: str = ""
    results_check_key: str = ""
    missing_board_scan_key: str = ""
    final_card: VideoFinalCard | None = None
    final_card_scan_version: int = 0
    final_card_status: str = ""
    roster_score_scan_key: str = ""
    roster_scores: dict[str, dict[str, dict]] = field(default_factory=dict)

    @property
    def needs_final_card_scan(self) -> bool:
        # Version 2 adds recovery from closing score panels. Already verified
        # cards remain valid evidence and do not need to be read again.
        return (self.complete and self.final_card_scan_version < FINAL_CARD_SCAN_VERSION
                and (self.final_card is None or self.final_card_scan_version == 0)
                and any(race.results is not None for race in self.races))

    @property
    def needs_team_scan(self) -> bool:
        return self.team_scan_version < TEAM_SCAN_VERSION and any(
            race.results is not None and race.placements for race in self.races
        )

    @classmethod
    def create(cls, source: str, duration: float) -> VideoTimeline:
        path = Path(source).resolve()
        stat = path.stat()
        return cls(str(path), stat.st_size, stat.st_mtime_ns, duration)

    @property
    def cache_path(self) -> Path:
        identity = f"{self.source}|{self.size}|{self.modified_ns}|geometry={FRAME_GEOMETRY_VERSION}"
        key = hashlib.sha256(identity.encode()).hexdigest()[:20]
        return Path("video_timelines") / f"{key}.json"

    @property
    def player_corrections_path(self) -> Path:
        # User edits belong to the recording, independent of detector versions.
        identity = f"{self.source}|{self.size}|{self.modified_ns}"
        key = hashlib.sha256(identity.encode()).hexdigest()[:20]
        return self.cache_path.parent / f"{key}.players.json"

    def save(self) -> None:
        write_json(self.cache_path, asdict(self))

    @classmethod
    def load(cls, source: str, duration: float) -> VideoTimeline:
        fresh = cls.create(source, duration)
        try:
            data = json.loads(fresh.cache_path.read_text(encoding="utf-8"))
            data["races"] = [VideoRace(**race) for race in data["races"]]
            if card := data.get("final_card"):
                data["final_card"] = VideoFinalCard(
                    FinalStandings.from_dict(card["standings"]), card["seconds"], card["source"], card["frames"],
                )
            return cls(**data)
        except (OSError, ValueError, TypeError, KeyError):
            return fresh
