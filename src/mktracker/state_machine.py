from __future__ import annotations

import collections
import dataclasses
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from datetime import datetime
from enum import Enum, auto
from itertools import count
from pathlib import Path
from queue import Empty, Queue
from threading import Event

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader

from mktracker.detection.cumulative_results import read_cumulative_rows
from mktracker.detection.match_results import MatchResultDetector
from mktracker.detection.match_results_model import reconcile_final_rows
from mktracker.detection.match_settings import MatchSettings, MatchSettingsDetector
from mktracker.detection.tracks import TRACK_ICONS_DIR, TRACK_IMAGES
from mktracker.detection.player_reader import PlayerReader
from mktracker.detection.race_finish import RaceFinishDetector
from mktracker.detection.hud_position import HudPositionReader
from mktracker.detection.hud_rank_model import read_finish_rank
from mktracker.detection.race_results import RaceResultDetector
from mktracker.detection.name_model import NameModelReader
from mktracker.detection.name_consensus import PlacementConsensus, name_key, similar_names
from mktracker.detection.preview_roster import PreviewRoster, preview_slot_count
from mktracker.detection.track_select import TrackSelectDetector
from mktracker.detection.vote_banner import VoteBannerDetector
from mktracker.debug_config import load_debug_mode
from mktracker.debug_frames import DebugFrameWriter
from mktracker.discord_webhook import (
    EVENT_MATCH_END,
    EVENT_MATCH_START,
    EVENT_RACE_RESULTS,
    load_event_enabled,
    load_webhook_url,
    send_message,
)
from mktracker.team_scoring import (
    MK_POINTS_11P, TEAM_COLOR_ORDER, MatchTeamProgress, local_final_standings, local_race_teams,
    match_team_progress, match_team_scores,
    name_without_team_tag, race_for_scoring, race_team_scores,
)
from mktracker.gemini_client import load_api_key
from mktracker.gemini_match_results import request_match_results
from mktracker.gemini_rank import request_race_rank
from mktracker.gemini_results import request_race_results
from mktracker.live_score_evidence import LiveScoreEvidence, live_score_evidence, reconcile_live_race_names
from mktracker.match_record import (
    FinalStandings,
    MatchRecord,
    MatchSettingsRecord,
    PlayerPlacement,
    RaceDisconnect,
    RaceRecord,
    TeamGroup,
    final_standings_from_gemini,
    race_fields_from_gemini,
)
from mktracker.results_table import (
    corrected_match_record, final_team_scores, match_table_record, match_team_tags, race_player_names,
)
from mktracker.player_placements import PLAYER_CORRECTIONS_FILE, load_player_corrections
from mktracker.table_generator import generate_table
from mktracker.team_tags import TeamColors

TABLE_FILE = "table.png"

logger = logging.getLogger(__name__)

# How long to wait after match settings are detected before looking for tracks.
_MATCH_START_DELAY = 5.0

# Directory where match records and per-match debug frames are saved.
_MATCHES_DIR = Path("matches")
_DEBUG_FINISH_DIR = Path("debug_finish")
_DEBUG_RANK_DIR = Path("debug_rank")

# Number of frames before/after the placement burst to save when debug mode
# is enabled. Saved into <race_dir>/debug_placements/.
_DEBUG_PLACEMENT_CONTEXT = 5

# Cap on the rolling pre-track buffer.  Detection in
# WAITING_FOR_TRACK_PICK runs every ~500 ms, so 12 entries covers ~6 s
# of history — comfortably bracketing the voting-roulette window that
# precedes the track-name banner.  The buffer is always populated (not
# just in debug mode) because it backs the "race vote" snapshot feature:
# on track detection we scan the buffer for the oldest frame containing
# the yellow "The course has been selected!" banner and save it as
# ``<race_dir>/vote.png``.
_PRE_TRACK_BUFFER_MAX = 12
_FINAL_CARD_RETRY_SECONDS = 10.0
_FINAL_CARD_SAMPLE_INTERVAL = 2.0
_FINAL_CARD_MAX_FRAMES = 6
_FINAL_CARD_BANNER_GRACE = 1.0


def _create_match_dir(started_at: datetime) -> Path:
    """Reserve a directory without reusing a match's callback destination."""
    timestamp = started_at.strftime("%Y%m%d_%H%M%S")
    for index in count(1):
        name = timestamp if index == 1 else f"{timestamp}_{index:04d}"
        folder = _MATCHES_DIR / name
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder


def _format_winner_line(standings: FinalStandings) -> str:
    """Summarise the winner of a finished match for a Discord embed.

    Prefers a team's ``winner=True`` flag, falling back to highest points
    in team matches. For FFA, returns the player with ``place=1``.
    """
    teams = standings.teams or []
    if teams:
        winners = [t for t in teams if t.winner]
        team = winners[0] if winners else max(
            teams, key=lambda t: t.points if t.points is not None else -1,
        )
        label = team.tag or team.name or "?"
        pts = f" — {team.points} pts" if team.points is not None else ""
        return f"🏅 {label}{pts}"
    if standings.players:
        top = min(standings.players, key=lambda p: p.place)
        score = f" — {top.score} pts" if top.score is not None else ""
        return f"🏅 {top.name}{score}"
    return "—"


def _team_lead(ranked: list[tuple[str, int]], *, final: bool = False) -> str:
    leaders = [name for name, points in ranked if points == ranked[0][1]]
    if len(leaders) > 1:
        teams = " and ".join(leaders) if len(leaders) == 2 else ", ".join(leaders)
        status = "finish tied" if final else "tied for the lead"
        return f"🤝 {teams} {status}"
    margin = ranked[0][1] - ranked[1][1]
    unit = "point" if margin == 1 else "points"
    verb = "wins" if final else "leads"
    return f"🏆 {leaders[0]} {verb} by {margin} {unit}"


def _team_score_lines(ranked: list[tuple[str, int]]) -> str:
    return "\n".join(f"**{name}** — {points} pts" for name, points in ranked)


def _add_race_history(
    embed: dict, progress: MatchTeamProgress, courses: dict[int, str | None], through: int,
) -> None:
    """List completed races from Red's perspective, with gaps for pending boards."""
    heading = f"Race history · {progress.labels['red']}"[:256]
    fields = embed["fields"]
    remaining = 6000 - (
        len(embed["title"]) + len(embed["description"]) + len(embed["footer"]["text"])
        + sum(len(field["name"]) + len(field["value"]) for field in fields)
    )

    def add_field(rows: list[str]) -> None:
        fields.insert(-1, {"name": heading, "value": "```\n" + "\n".join(rows) + "\n```", "inline": False})

    rows: list[str] = []
    size = 8  # Opening and closing code fences, each with a newline.
    for number in range(1, through + 1):
        if race := progress.races.get(number):
            red, blue = race.teams["red"], race.teams["blue"]
            positions = ",".join(map(str, red.positions))
            row = f"{number:>2}: {red.points - blue.points:+3d} | {positions}"
            course = race.course
        else:
            row = f"{number:>2}: Pending"
            course = courses.get(number)
        if course:
            course = " ".join(course.replace("`", "'").split())
            row += f"\n    ({course[:40]})"

        if rows and size + 1 + len(row) > min(1024, remaining - len(heading)):
            add_field(rows)
            remaining -= len(heading) + size
            heading = "Race history (continued)"
            rows = []
            size = 8
        if len(fields) >= 25 or size + len(row) > remaining - len(heading):
            break
        size += len(row) + bool(rows)
        rows.append(row)

    if rows:
        add_field(rows)


def _load_track_icon_bytes(track_name: str | None) -> tuple[str, bytes] | None:
    """Return ``(filename, png_bytes)`` for *track_name*'s icon, or ``None``.

    Mirrors the lookup used by the match-history UI (``TRACK_IMAGES`` +
    ``TRACK_ICONS_DIR``) so the webhook embeds the same art.
    """
    if not track_name:
        return None
    filename = TRACK_IMAGES.get(track_name)
    if not filename:
        return None
    path = TRACK_ICONS_DIR / filename
    if not path.exists():
        return None
    try:
        return filename, path.read_bytes()
    except OSError:
        return None


def _build_team_placement_fields(
    race: "RaceRecord",
    ranked: list[tuple[str, int]],
    team_labels: dict[str, str] | None = None,
    player_names: dict[int, str] | None = None,
) -> list[dict]:
    """Return one Discord embed field per team listing its player placements.

    *ranked* is ``[(team_name, points), ...]`` sorted by points desc (the
    same list used for the winner line). Teams are rendered in that order
    so the winner's column appears first.

    When ``race.teams`` is populated (Gemini structured results) each field
    lists the team's players with their finishing position. When it's
    absent (prefix-inference fallback), players are bucketed by matching
    the team tag against the start of each placement's name.

    Falls back to an empty list if neither source yields a usable mapping —
    the embed still shows the winner and timestamp.
    """
    team_labels = team_labels or {}
    player_names = player_names or {}

    def placement_lines(players: list[PlayerPlacement], old_tag: str | None) -> str:
        lines = []
        for player in players:
            name = name_without_team_tag(player_names.get(player.place, player.name), old_tag)
            dc = " (DC)" if race.disconnect and player.place == 12 else ""
            lines.append(f"`{player.place:>2}.` {name}{dc}")
        return "\n".join(lines)

    # Prefer structured data when available.
    if race.teams and len(race.teams) >= 2:
        by_name: dict[str, "TeamGroup"] = {
            (t.name or ""): t for t in race.teams
        }
        fields: list[dict] = []
        for name, pts in ranked:
            team = by_name.get(name)
            if team is None:
                continue
            players = sorted(team.players, key=lambda p: p.place)
            if not players:
                continue
            value = placement_lines(players, team.tag if name in team_labels else None)
            fields.append({
                "name": f"{team_labels.get(name, name)} — {pts} pts",
                "value": value,
                "inline": True,
            })
        if fields:
            return fields

    # Fallback: bucket the flat placement list by tag prefix.
    if not race.placements:
        return []
    from mktracker.team_scoring import assign_tag
    tags = {name for name, _ in ranked}
    buckets: dict[str, list["PlayerPlacement"]] = {t: [] for t in tags}
    for p in race.placements:
        tag = assign_tag(p.name, tags)
        if tag is not None:
            buckets[tag].append(p)
    fields = []
    for name, pts in ranked:
        players = sorted(buckets.get(name, []), key=lambda p: p.place)
        if not players:
            continue
        value = placement_lines(players, name if name in team_labels else None)
        fields.append({
            "name": f"{team_labels.get(name, name)} — {pts} pts",
            "value": value,
            "inline": True,
        })
    return fields


class GameState(Enum):
    WAITING_FOR_MATCH = auto()
    MATCH_STARTED = auto()
    WAITING_FOR_TRACK_PICK = auto()
    READING_PLAYERS_IN_RACE = auto()
    WAITING_FOR_RACE_END = auto()
    DETECTING_RACE_RANK = auto()
    READING_RACE_RESULTS = auto()
    FINALIZING_MATCH = auto()


@dataclasses.dataclass(frozen=True)
class RaceInfo:
    track_name: str
    players: tuple[str, ...]
    placements: tuple[tuple[int, str], ...] = ()
    race_rank: int | None = None
    gemini_results: dict | None = None
    local_results: dict | None = None
    expected_players: int | None = None
    result_evidence: dict[str, dict] = dataclasses.field(default_factory=dict)
    disconnect: RaceDisconnect | None = None


@dataclasses.dataclass
class _FinalCardRead:
    started_at: float
    last_sample_at: float
    last_visible_at: float
    fingerprints: set[int]
    frames: Queue[np.ndarray | None] = dataclasses.field(default_factory=Queue)
    done: Event = dataclasses.field(default_factory=Event)


@dataclasses.dataclass
class _RaceResultPrefetch:
    rank_only: bool = False
    prefetched: dict[int, tuple[dict, dict | None]] = dataclasses.field(default_factory=dict)
    grace_started: bool = False
    busy: Event = dataclasses.field(default_factory=Event)


class GameStateMachine:
    """Orchestrates detection across game states.

    Call ``update(frame)`` on each detection cycle.
    """

    def __init__(self) -> None:
        self._state = GameState.WAITING_FOR_MATCH
        self._state_entered_at = time.monotonic()

        self._match_settings: MatchSettings | None = None
        self._races: list[RaceInfo] = []
        self._current_race: int = 0
        self._match_dir: Path | None = None
        self._match_started_at: datetime | None = None
        self._match_completed_at: datetime | None = None
        # Monotonic counter that uniquely identifies the current match.
        # Bumped on every new match start AND on reset(), so any in-flight
        # Gemini callback can detect that it has been orphaned and re-route
        # itself to the original match's on-disk record.
        self._match_seq: int = 0
        self._pending_track: str | None = None
        self._pending_team_preview: np.ndarray | None = None
        self._preview_slots: int | None = None
        self._last_local_results_job: threading.Thread | None = None
        self._cumulative_frames: collections.deque[np.ndarray] = collections.deque(maxlen=10)
        self._last_cumulative_sample = float("-inf")

        self._name_model = NameModelReader() if NameModelReader.available() else None
        self._color_name_model = (NameModelReader(color=True)
                                  if NameModelReader.color_available() else None)
        # Race-result OCR runs after the board closes on a background thread.
        # Give it a separate persistent worker so Live View's preview and
        # settings reads cannot interleave requests on one Paddle process.
        self._race_result_model = (NameModelReader(color=True)
                                   if NameModelReader.color_available() else None)
        self._race_result_model_lock = threading.Lock()
        self._dark_race_result_model = (NameModelReader()
                                        if NameModelReader.available() else None)
        self._dark_race_result_model_lock = threading.Lock()
        self._match_detector = MatchSettingsDetector(self._name_model)
        self._track_detector = TrackSelectDetector(self._name_model)
        self._player_reader = PlayerReader(self._name_model)
        self._preview_roster = PreviewRoster(self._color_name_model)
        self._finish_detector = RaceFinishDetector()
        self._hud_rank_reader = HudPositionReader()
        self._result_detector = RaceResultDetector()
        self._match_result_detector = MatchResultDetector(
            self._name_model, self._color_name_model)
        self._vote_banner_detector = VoteBannerDetector()

        # Lock protecting _races from concurrent writes by Gemini callbacks.
        self._races_lock = threading.Lock()

        self._race_placements: dict[int, str] = {}
        self._race_placement_quality: dict[int, int] = {}
        self._race_name_votes = PlacementConsensus()
        self._race_team_color_votes: dict[int, collections.Counter[str]] = {}
        self._race_overall_frames = 0
        self._race_result_notified: set[int] = set()
        self._match_end_notified = False
        self._webhook_queue: collections.deque[Callable[[], None]] = collections.deque()
        self._webhook_lock = threading.Lock()
        self._webhook_running = False
        self._local_result_streak = 0
        self._result_reader_mode: str | None = None
        self._seen_race_results = False
        self._colored_results_seen = False
        self._colored_result_absent_since: float | None = None
        self._result_frames: list[np.ndarray] = []
        self._race_result_prefetch: _RaceResultPrefetch | None = None
        self._model_pre_result_frames: collections.deque[np.ndarray] = collections.deque(
            maxlen=20,
        )
        # Debug-mode rolling buffer of frames seen *before* the first
        # placement frame, plus counters for the post-burst capture window.
        self._pre_results_buffer: collections.deque[np.ndarray] = collections.deque(
            maxlen=_DEBUG_PLACEMENT_CONTEXT,
        )
        self._pre_results_dumped: bool = False
        self._post_results_count: int = 0
        self._post_results_dir: Path | None = None
        self._debug_frames = DebugFrameWriter()
        self._match_final_results: list[tuple[str, int]] | None = None
        self._gemini_match_results: dict | None = None
        self._local_final_standings: FinalStandings | None = None
        self._match_banner_seen_at: float | None = None
        self._final_card_read: _FinalCardRead | None = None

        # Rolling buffer of (timestamp, frame) tuples seen during
        # WAITING_FOR_TRACK_PICK.  Used to (a) recover the "course has
        # been selected" banner frame for the per-race "vote" snapshot
        # (always-on feature), and (b) dump every pre-track frame to
        # ``debug_votes/`` when debug mode is enabled.
        self._pre_track_buffer: collections.deque[tuple[float, np.ndarray]] = (
            collections.deque(maxlen=_PRE_TRACK_BUFFER_MAX)
        )

        self.debug_mode: bool = load_debug_mode()

        logger.info(
            "State: WAITING_FOR_MATCH (debug_mode=%s)", self.debug_mode,
        )

    # -- public properties -------------------------------------------------

    @property
    def state(self) -> GameState:
        return self._state

    @property
    def match_settings(self) -> MatchSettings | None:
        return self._match_settings

    @match_settings.setter
    def match_settings(self, value: MatchSettings | None) -> None:
        self._match_settings = value

    @property
    def current_race(self) -> int:
        """Current race number (1-based), or 0 if no match is active."""
        return self._current_race

    @property
    def current_match_id(self) -> str | None:
        """ID of the currently-tracked match (its on-disk folder name), or
        ``None`` if no match folder has been created yet."""
        return self._match_dir.name if self._match_dir is not None else None

    @property
    def current_match_dir(self) -> Path | None:
        """The persisted live match, including results after its last race."""
        return self._match_dir if self._match_started_at is not None else None

    @property
    def is_match_active(self) -> bool:
        """``True`` while a match is in progress (between leaving
        ``WAITING_FOR_MATCH`` and returning to it)."""
        return (
            self._state is not GameState.WAITING_FOR_MATCH
            and self._match_started_at is not None
        )

    @property
    def player_count(self) -> int | None:
        """Number of players in the most recent race, or ``None`` if unknown."""
        if self._races:
            return len(self._races[-1].players)
        return None

    @property
    def match_final_results(self) -> list[tuple[str, int]] | None:
        """Final match results as ``[(name, points), ...]``, or ``None``."""
        return self._match_final_results

    @property
    def gemini_match_results(self) -> dict | None:
        """Full structured Gemini match results, or ``None``."""
        return self._gemini_match_results

    @property
    def races(self) -> list[RaceInfo]:
        return list(self._races)

    def _clear_match_data(self) -> None:
        """Reset all per-match transient state.

        Why: shared by :meth:`reset` and the auto-detect path in
        :meth:`_handle_waiting` so a new match never inherits stale fields
        (race placements, final standings, Gemini callbacks-in-flight markers)
        from the prior one.  Previously these two paths drifted, causing the
        previous match's ``final_standings`` to be written into the new
        match's ``match.json`` and rendered into its ``table.png``.
        """
        self._races = []
        self._current_race = 0
        self._match_completed_at = None
        self._pending_track = None
        self._pending_team_preview = None
        self._preview_slots = None
        self._last_local_results_job = None
        self._cumulative_frames.clear()
        self._last_cumulative_sample = float("-inf")
        self._preview_roster = PreviewRoster(self._color_name_model)
        self._race_placements = {}
        self._race_placement_quality = {}
        self._race_name_votes = PlacementConsensus()
        self._race_team_color_votes = {}
        self._race_overall_frames = 0
        self._race_result_notified.clear()
        self._match_end_notified = False
        self._local_result_streak = 0
        self._result_reader_mode = None
        self._seen_race_results = False
        self._colored_results_seen = False
        self._colored_result_absent_since = None
        self._result_frames = []
        self._race_result_prefetch = None
        self._model_pre_result_frames.clear()
        self._pre_results_buffer.clear()
        self._pre_results_dumped = False
        self._post_results_count = 0
        self._post_results_dir = None
        self._match_final_results = None
        self._gemini_match_results = None
        self._local_final_standings = None
        self._match_banner_seen_at = None
        self._stop_final_card_capture()
        self._pre_track_buffer.clear()

    def reset(self) -> None:
        """Reset to WAITING_FOR_MATCH, clearing all match data."""
        with self._races_lock:
            # Late results route to their saved match after this reset.
            self._match_seq += 1
            self._clear_match_data()
            self._match_settings = None
            self._match_started_at = None
            self._match_dir = None
        self._track_detector._last_match_time = 0.0
        self._transition(GameState.WAITING_FOR_MATCH)

    def refresh_ocr_models(self) -> None:
        """Attach newly installed readers on the live tracking runner."""
        if self._name_model is None and NameModelReader.available():
            self._name_model = NameModelReader()
            self._match_detector._name_reader = self._name_model
            self._track_detector._name_reader = self._name_model
            self._player_reader._name_reader = self._name_model
            self._match_result_detector.dark_model = self._name_model
            self._dark_race_result_model = NameModelReader()
        if self._color_name_model is None and NameModelReader.color_available():
            self._color_name_model = NameModelReader(color=True)
            self._preview_roster._reader = self._color_name_model
            self._match_result_detector.color_model = self._color_name_model
            self._race_result_model = NameModelReader(color=True)

    def close(self) -> None:
        """Release persistent local OCR workers when Live View shuts down."""
        self._stop_final_card_capture()
        self._race_result_prefetch = None
        self._post_results_dir = None
        self._debug_frames.close()
        if self._name_model is not None:
            self._name_model.close()
        if self._color_name_model is not None:
            self._color_name_model.close()
        if self._race_result_model is not None:
            with self._race_result_model_lock:
                self._race_result_model.close()
        if self._dark_race_result_model is not None:
            with self._dark_race_result_model_lock:
                self._dark_race_result_model.close()

    def start_manual_match(self) -> bool:
        """Mark the current state machine as the start of a manual match
        session, so subsequent meaningful state changes get persisted to
        ``matches/<timestamp>/match.json``.

        This is the explicit opt-in for users who advance past
        ``WAITING_FOR_MATCH`` manually and bypass real settings detection.
        Without this call, ``_save_match_record`` refuses to write because
        ``_match_started_at`` stays ``None`` — preventing accidental
        "ghost match" pollution of the history store.

        Returns ``True`` if a manual match was actually started, ``False``
        if it was a no-op (already in progress, or no settings configured).

        No-op when a match is already in progress; call :meth:`reset` first
        to start over.
        """
        if self._match_started_at is not None:
            logger.info(
                "start_manual_match: ignored — match already in progress",
            )
            return False
        if self._match_settings is None:
            logger.warning(
                "start_manual_match: ignored — no match settings configured",
            )
            return False
        now = datetime.now()
        match_dir = _create_match_dir(now)
        self._match_seq += 1
        self._match_started_at = now
        self._match_dir = match_dir
        s = self._match_settings
        logger.info(
            "Manual match started — %s, %s, %s, %s, %d races, %s",
            s.cc_class, s.teams, s.items, s.com_difficulty,
            s.race_count, s.intermission,
        )
        self._save_match_record()
        self._notify_match_started(manual=True)
        return True

    _ADVANCE_ORDER = {
        GameState.WAITING_FOR_MATCH: GameState.MATCH_STARTED,
        GameState.MATCH_STARTED: GameState.WAITING_FOR_TRACK_PICK,
        GameState.WAITING_FOR_TRACK_PICK: GameState.READING_PLAYERS_IN_RACE,
        GameState.READING_PLAYERS_IN_RACE: GameState.WAITING_FOR_RACE_END,
        GameState.WAITING_FOR_RACE_END: GameState.DETECTING_RACE_RANK,
        GameState.DETECTING_RACE_RANK: GameState.READING_RACE_RESULTS,
        GameState.READING_RACE_RESULTS: GameState.WAITING_FOR_TRACK_PICK,
        GameState.FINALIZING_MATCH: GameState.WAITING_FOR_MATCH,
    }

    def advance(self) -> None:
        """Manually advance to the next logical state."""
        if self._state is GameState.READING_RACE_RESULTS and self._races:
            self._finish_race_results(local_only=True, confirmed_only=True)
            return
        next_state = self._ADVANCE_ORDER.get(self._state)
        if next_state is None:
            return
        self._transition(next_state)

    # -- main update -------------------------------------------------------

    @screen_reader
    def update(self, frame: np.ndarray) -> None:
        if self._post_results_dir is not None:
            self._capture_post_placement_frame(frame)
        if self._state is GameState.WAITING_FOR_MATCH:
            self._handle_waiting(frame)
        elif self._state is GameState.MATCH_STARTED:
            self._handle_match_started()
        elif self._state is GameState.WAITING_FOR_TRACK_PICK:
            self._handle_racing(frame)
        elif self._state is GameState.READING_PLAYERS_IN_RACE:
            self._handle_reading_players(frame)
        elif self._state is GameState.WAITING_FOR_RACE_END:
            self._handle_race_ending(frame)
        elif self._state is GameState.DETECTING_RACE_RANK:
            self._handle_detecting_rank(frame)
        elif self._state is GameState.READING_RACE_RESULTS:
            self._handle_reading_results(frame)
        elif self._state is GameState.FINALIZING_MATCH:
            self._handle_finalizing_match(frame)

    def set_debug_mode(self, enabled: bool) -> None:
        self.debug_mode = enabled
        if not enabled:
            self._pre_results_buffer.clear()
            self._post_results_dir = None

    # -- state handlers ----------------------------------------------------

    def _handle_waiting(self, frame: np.ndarray) -> None:
        settings = self._match_detector.detect(frame)
        if settings is None:
            return
        now = datetime.now()
        match_dir = _create_match_dir(now)
        with self._races_lock:
            self._match_seq += 1
            self._clear_match_data()
            self._match_settings = settings
            self._match_started_at = now
            self._match_dir = match_dir
        self._save_frame(frame, "match_settings")
        logger.info(
            "Match detected — %s, %s, %s, %s, %d races, %s",
            settings.cc_class,
            settings.teams,
            settings.items,
            settings.com_difficulty,
            settings.race_count,
            settings.intermission,
        )
        self._save_match_record()
        self._notify_match_started(manual=False, frame=frame)
        self._transition(GameState.MATCH_STARTED)

    def _handle_match_started(self) -> None:
        elapsed = time.monotonic() - self._state_entered_at
        if elapsed >= _MATCH_START_DELAY:
            self._transition(GameState.WAITING_FOR_TRACK_PICK)

    def _handle_racing(self, frame: np.ndarray) -> None:
        # Always buffer pre-track frames so we can find the "course has
        # been selected" banner for the per-race vote snapshot.
        self._pre_track_buffer.append((time.monotonic(), frame.copy()))
        result = self._track_detector.detect(frame)
        if result is None:
            return
        self._pending_track = result["track_name"]
        self._preview_roster = PreviewRoster(self._color_name_model)
        self._preview_slots = None
        if (self._match_settings is not None and self._match_settings.teams == "Two Teams"
                and self._race_result_model is not None and not self._race_result_model.disabled):
            self._pending_team_preview = frame.copy()
        else:
            self._preview_roster.add(frame)
        race_num = len(self._races) + 1
        self._save_race_frame(frame, race_num, "track")
        # Dispatch vote-banner search asynchronously — it must not block
        # the state machine.  Snapshot the buffer here on the main thread
        # so worker can iterate safely without holding the GIL on a deque
        # being mutated.
        self._dispatch_vote_save(race_num, list(self._pre_track_buffer))
        if self.debug_mode:
            self._save_votes_frames(race_num)
        logger.info("Track detected: %s — reading players on next frame", self._pending_track)
        self._transition(GameState.READING_PLAYERS_IN_RACE)

    def _handle_reading_players(self, frame: np.ndarray) -> None:
        if self._pending_team_preview is not None:
            elapsed = time.monotonic() - self._state_entered_at
            if not self._track_detector.has_player_panel(frame):
                if elapsed < 1.5:
                    return
                frame = self._pending_team_preview
            first = self._pending_team_preview
            first_slots = preview_slot_count(first)
            second_slots = preview_slot_count(frame)
            if elapsed < 1.5 and (first_slots != second_slots or not second_slots):
                # Course text can appear before its roster animates in.
                # Compare two settled counts before selecting a room reader.
                if second_slots >= first_slots:
                    self._pending_team_preview = frame.copy()
                return
            self._pending_team_preview = None
            if first_slots == second_slots and first_slots > 0:
                self._preview_slots = first_slots
            race_index = len(self._races)
            self._begin_race(frame, ())
            threading.Thread(
                target=self._read_team_preview,
                args=(first, frame.copy(), race_index, self._match_seq, self._match_dir),
                name=f"race-{race_index + 1}-preview", daemon=True,
            ).start()
            return
        use_teams = (
            self._match_settings is not None
            and self._match_settings.teams != "No Teams"
        )
        if use_teams:
            self._preview_roster.add(frame)
            preview_names = self._preview_roster.names()
            if len(preview_names) < 3 and time.monotonic() - self._state_entered_at < 1.5:
                return
        else:
            preview_names = []
        player_names = tuple(
            p.name for p in self._player_reader.read_players(
                frame, teams=use_teams)
        )
        if preview_names and len(preview_names) >= len(player_names):
            player_names = tuple(preview_names)
        self._begin_race(frame, player_names)

    def _begin_race(self, frame: np.ndarray, player_names: tuple[str, ...]) -> None:
        race = RaceInfo(track_name=self._pending_track, players=player_names)
        self._races.append(race)
        self._save_race_frame(frame, len(self._races), "players")

        total = self._match_settings.race_count if self._match_settings else "?"
        logger.info("Race %d/%s: %s", len(self._races), total, self._pending_track)
        for name in player_names:
            logger.info("  - %s", name)

        self._pending_track = None
        self._save_match_record()
        self._transition(GameState.WAITING_FOR_RACE_END)

    def _read_team_preview(
        self, first: np.ndarray, second: np.ndarray, race_index: int,
        match_seq: int, match_dir: Path | None,
    ) -> None:
        roster = PreviewRoster(self._race_result_model)
        with self._race_result_model_lock:
            roster.add(first)
            roster.add(second)
        names = tuple(roster.names())
        with self._dark_race_result_model_lock:
            fallback = PlayerReader(self._dark_race_result_model).read_players(second, teams=True)
        if len(fallback) > len(names):
            names = tuple(player.name for player in fallback)
        if not names:
            return
        with self._races_lock:
            if match_seq != self._match_seq:
                record = self._load_stale_record(match_dir)
                if record is not None and match_dir is not None and race_index < len(record.races):
                    record.races[race_index].players = list(names)
                    self._save_stale_record(match_dir, record)
                return
            old = self._races[race_index]
            self._races[race_index] = dataclasses.replace(old, players=names)
            if race_index == len(self._races) - 1 and self._pending_track is None:
                self._preview_roster = roster
            self._save_match_record()
        logger.info("Race %d: read %d preview players", race_index + 1, len(names))

    def _handle_race_ending(self, frame: np.ndarray) -> None:
        if not self._finish_detector.is_active(frame):
            return

        if self.debug_mode:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._debug_frames.submit(_DEBUG_FINISH_DIR / f"{ts}.png", frame.copy())
        self._save_race_frame(frame, len(self._races), "finish")
        logger.info("Race finished — FINISH! detected")
        self._track_detector._last_match_time = time.monotonic()
        self._race_placements = {}
        self._race_placement_quality = {}
        self._race_name_votes = PlacementConsensus(self._preview_roster.names()
            or (list(self._races[-1].players) if self._races else []))
        self._race_team_color_votes = {}
        self._race_overall_frames = 0
        self._local_result_streak = 0
        self._result_reader_mode = None
        self._seen_race_results = False
        self._colored_results_seen = False
        self._colored_result_absent_since = None
        self._result_frames = []
        self._race_result_prefetch = None
        self._model_pre_result_frames.clear()
        self._pre_results_buffer.clear()
        self._pre_results_dumped = False
        self._post_results_count = 0
        self._post_results_dir = None
        self._transition(GameState.DETECTING_RACE_RANK)

    def _handle_detecting_rank(self, frame: np.ndarray) -> None:
        elapsed = time.monotonic() - self._state_entered_at

        if elapsed < 2.0:
            return

        if self.debug_mode:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._debug_frames.submit(_DEBUG_RANK_DIR / f"{ts}.png", frame.copy())
        self._save_race_frame(frame, len(self._races), "rank")
        logger.info("Race rank frame captured %.1fs after FINISH", elapsed)

        # Read the finish HUD on a background thread. The callback keeps a
        # late result attached to the match that produced this frame.
        race_index = len(self._races) - 1
        race_num = race_index + 1
        race_log_dir = self._race_dir(race_num)
        threading.Thread(
            target=self._read_rank_local_then_fallback,
            args=(frame.copy(), race_num, race_index,
                  self._match_seq, self._match_dir, race_log_dir),
            daemon=True,
        ).start()

        self._transition(GameState.READING_RACE_RESULTS)

    def _read_rank_local_then_fallback(
        self, frame: np.ndarray, race_num: int, race_index: int,
        match_seq: int, match_dir: Path | None, log_dir: Path | None,
    ) -> None:
        callback = self._make_rank_callback(race_index, match_seq, match_dir)
        try:
            reader = self._dark_race_result_model
            if reader is not None and not reader.disabled:
                with self._dark_race_result_model_lock:
                    rank = read_finish_rank(frame, reader, self._hud_rank_reader)
            else:
                rank = read_finish_rank(frame, None, self._hud_rank_reader)
            if rank is not None:
                logger.info("Race %d: local finish rank %d", race_num, rank)
                callback(rank)
                return
        except Exception:
            logger.exception("Race %d: local finish-rank read failed", race_num)
        request_race_rank(frame, race_num, callback, log_dir=log_dir)

    def _make_rank_callback(
        self,
        race_index: int,
        match_seq: int,
        match_dir: Path | None,
    ):
        """Return a callback that stores a Gemini rank result into the
        correct ``RaceInfo``, or routes it to disk if the match is stale.

        Runs on a background thread."""
        def _on_rank(rank: int | None) -> None:
            with self._races_lock:
                if match_seq != self._match_seq:
                    self._apply_stale_rank(match_dir, race_index, rank)
                    return
                if race_index < 0 or race_index >= len(self._races):
                    logger.warning(
                        "Rank callback: race index %d out of range "
                        "(have %d races)", race_index, len(self._races),
                    )
                    return
                old = self._races[race_index]
                self._races[race_index] = dataclasses.replace(old, race_rank=rank)
                logger.info(
                    "Race %d rank set to %s (track: %s)",
                    race_index + 1, rank, old.track_name,
                )
                self._save_match_record()
        return _on_rank

    def _handle_reading_results(self, frame: np.ndarray) -> None:
        elapsed = time.monotonic() - self._state_entered_at
        # A late preview callback may fill the race roster mid-board. Keep
        # using the collection method selected at the start of this board.
        if self._result_reader_mode is None:
            expected = self._expected_result_size()
            if self._races and expected:
                with self._races_lock:
                    self._races[-1] = dataclasses.replace(self._races[-1], expected_players=expected)
            if load_api_key():
                self._result_reader_mode = "gemini"
            elif self._can_buffer_local_results(expected):
                self._result_reader_mode = "local"
            else:
                self._result_reader_mode = "ocr"
        if (self._result_reader_mode == "ocr" and not self._seen_race_results
                and self._expected_result_size() == 24 and self._match_settings is not None
                and self._match_settings.teams in TEAM_COLOR_ORDER
                and self._race_result_model is not None and not self._race_result_model.disabled
                and self._result_detector.has_colored_race_results(frame)):
            self._result_reader_mode = "local"
        local_only = self._result_reader_mode == "local"

        if elapsed > 30.0:
            logger.warning(
                "Race results reading timed out after %.0fs", elapsed,
            )
            self._finish_race_results(local_only=local_only)
            return

        if self._result_reader_mode != "ocr":
            self._handle_reading_results_gemini(frame, local_only=local_only)
        else:
            self._handle_reading_results_ocr(frame)

    def _expected_result_size(self) -> int | None:
        slots = self._preview_slots or self._preview_roster.visible_slot_count()
        if slots == 24 or self.player_count == 24:
            return 24
        last = self._races[-2] if len(self._races) >= 2 else None
        if last and last.expected_players in (12, 24):
            return last.expected_players
        return 12 if slots == 12 or self.player_count == 12 else None

    def _can_buffer_local_results(self, expected: int | None) -> bool:
        teams = self._match_settings.teams if self._match_settings else None
        if teams == "No Teams" and expected == 24:
            reader = self._dark_race_result_model
        elif teams == "Two Teams" and expected == 12:
            reader = self._race_result_model
        else:
            return False
        return reader is not None and not reader.disabled

    def _handle_reading_results_gemini(self, frame: np.ndarray, *,
                                       local_only: bool = False) -> None:
        """Collect result frames using a lightweight bar and +points check."""
        teams = self._match_settings.teams if self._match_settings else None
        colored_local = local_only and teams in TEAM_COLOR_ORDER
        expected = self._expected_result_size()
        small_team_board = colored_local and expected == 12
        if small_team_board:
            has_results = self._result_detector.has_colored_race_results(
                frame, min_rows=3 if self._seen_race_results else 6,
            )
            if not self._seen_race_results:
                self._local_result_streak = self._local_result_streak + 1 if has_results else 0
                if self._local_result_streak < 2:
                    return
        else:
            has_results = self._result_detector.has_race_results(frame)

        if has_results:
            from mktracker.detection.team_results import _bands
            self._colored_results_seen |= colored_local or len(_bands(frame)) >= 3
            self._colored_result_absent_since = None
            if self.debug_mode and not self._pre_results_dumped:
                self._dump_pre_placement_buffer()
                self._pre_results_dumped = True
            self._seen_race_results = True
            self._result_frames.append(frame.copy())
            frame_num = len(self._result_frames)
            if frame_num == 1 and self._colored_results_seen and teams in TEAM_COLOR_ORDER:
                if expected == 24:
                    self._start_first_result_read(self._result_frames[0], rank_only=True)
                elif expected == 12 and teams == "Two Teams":
                    self._start_first_result_read(self._result_frames[0])
            if not local_only:
                self._save_race_frame(frame, len(self._races), f"placement_{frame_num:02d}")
            logger.debug(
                "Collected race result frame %d for Gemini", frame_num,
            )
        elif self._seen_race_results:
            if (colored_local and self._match_settings is not None
                    and self._current_race >= self._match_settings.race_count):
                self._remember_cumulative_board(frame)
            if self._colored_results_seen or self._expected_result_size() == 24:
                now = time.monotonic()
                if self._colored_result_absent_since is None:
                    self._colored_result_absent_since = now
                # Colored +points briefly vanish mid-animation on the local
                # 12p VOD, then return 2.5 seconds later. Wait for a sustained
                # absence before finalizing the board.
                if now - self._colored_result_absent_since < 3.0:
                    self._start_grace_result_read(local_only)
                    return
            if self.debug_mode:
                self._post_results_dir = self._debug_placements_dir()
                self._capture_post_placement_frame(frame)
            logger.info("Overall standings detected — reading %d buffered frames",
                        len(self._result_frames))
            self._finish_race_results(local_only=local_only)
        elif self.debug_mode:
            # Pre-placement window: keep a rolling buffer of the most recent
            # frames so we can dump them once placements first appear.
            self._pre_results_buffer.append(frame.copy())
        if (not has_results and not self._seen_race_results and
                self._match_settings is not None and
                self._expected_result_size() == 24 and
                ((teams == "No Teams" and self._dark_race_result_model is not None)
                 or (teams in TEAM_COLOR_ORDER and self._race_result_model is not None))):
            # The high-rank rows on a scrolling 24p board can appear before
            # the generic +point signal first fires. Keep up to two seconds
            # solely for the local model; Gemini still receives its original
            # result-frame list.
            self._model_pre_result_frames.append(frame.copy())

    def _start_first_result_read(self, frame: np.ndarray, *, rank_only: bool = False) -> None:
        """Read the first buffered board in parallel with frame collection."""
        reader = self._race_result_model
        if reader is None or reader.disabled:
            return
        read = self._race_result_prefetch = _RaceResultPrefetch(rank_only)
        self._dispatch_result_prefetch(read, (frame,))

    def _start_grace_result_read(self, local_only: bool) -> None:
        """Use the board-close grace period to read the likely first samples."""
        read = self._race_result_prefetch
        if read is None or read.grace_started or read.busy.is_set():
            return
        read.grace_started = True
        self._dispatch_result_prefetch(read, tuple(self._result_frames), grace_local=local_only)

    def _dispatch_result_prefetch(
        self, read: _RaceResultPrefetch, frames: tuple[np.ndarray, ...], *, grace_local: bool | None = None,
    ) -> None:
        read.busy.set()
        threading.Thread(
            target=self._prefetch_result_frames, args=(read, frames, grace_local),
            name=f"race-{len(self._races)}-prefetch-results", daemon=True,
        ).start()

    def _prefetch_result_frames(
        self, read: _RaceResultPrefetch, frames: tuple[np.ndarray, ...], grace_local: bool | None = None,
    ) -> None:
        try:
            if grace_local is not None:
                selected = self._select_result_frames(
                    frames, None, 20 if read.rank_only else 12, preserve_start=read.rank_only,
                )
                if grace_local and not read.rank_only:
                    selected = self._prefer_full_team_frames(selected)
                # Limit work while the final frame selection is still unknown.
                limit = 4 if read.rank_only else 2
                frames = tuple(frame for _, frame in selected[:limit])
            for frame in frames:
                if self._race_result_prefetch is not read:
                    break
                if id(frame) not in read.prefetched and not self._prefetch_result_frame(read, frame):
                    break
        finally:
            read.busy.clear()

    def _prefetch_result_frame(self, read: _RaceResultPrefetch, frame: np.ndarray) -> bool:
        reader = self._race_result_model
        if reader is None or not self._race_result_model_lock.acquire(blocking=False):
            return False
        try:
            if reader.disabled or self._race_result_prefetch is not read:
                return False
            try:
                if read.rank_only:
                    from mktracker.detection.team_results import _bands
                    if len(_bands(frame)) < 3:
                        return True
                grid = self._result_detector.detect(
                    frame, teams=True, model_only=True, color_model=reader, rank_only=read.rank_only,
                )
                if grid and grid.get("type") == "race":
                    result = None if read.rank_only else reader.read(frame, grid)
                    if not reader.disabled:
                        read.prefetched[id(frame)] = grid, result
                return not reader.disabled
            except Exception:
                logger.debug("Early race result read failed", exc_info=True)
                return False
            finally:
                # A failed speculative request cannot disable the regular reader.
                reader.disabled = False
        finally:
            self._race_result_model_lock.release()

    def _handle_reading_results_ocr(self, frame: np.ndarray) -> None:
        """Original OCR-based race results reading."""
        use_teams = (
            self._match_settings is not None
            and self._match_settings.teams != "No Teams"
        )
        from mktracker.detection.team_results import _bands

        colored_frame = use_teams and len(_bands(frame)) >= 3
        reader = self._color_name_model if colored_frame else self._name_model
        model_only = reader is not None and not reader.disabled
        result = self._result_detector.detect(
            frame, teams=use_teams, model_only=model_only,
            dark_model=self._name_model, color_model=self._color_name_model,
        )
        if result is None and model_only:
            # Preserve the older layout detector on rooms the trained grid
            # locator has not yet seen. The model remains the primary reader.
            result = self._result_detector.detect(frame, teams=use_teams)
            model_only = False
        if result is None:
            return
        if model_only and result["type"] == "race":
            active_reader = (self._color_name_model if "name_crop_x" in result
                             else self._name_model)
            if active_reader is not None and not active_reader.disabled:
                result = active_reader.read(frame, result)
            if not result["results"]:
                legacy = self._result_detector.detect(frame, teams=use_teams)
                if legacy is not None:
                    result = legacy

        if result["type"] == "race":
            self._race_overall_frames = 0
            results = result["results"]
            self._add_result_observation(self._race_name_votes, self._race_team_color_votes,
                                         result, frame)
            consensus = "confidences" in result
            if consensus:
                results = self._race_name_votes.placements()
            self._seen_race_results = True
            frame_quality = len(results)
            new_count = 0
            for placement, name in results:
                if not placement:
                    continue
                prev_quality = self._race_placement_quality.get(placement, 0)
                if placement not in self._race_placements:
                    # New placement — always store.
                    self._race_placements[placement] = name
                    self._race_placement_quality[placement] = frame_quality
                    new_count += 1
                elif (consensus and name != self._race_placements[placement]) or frame_quality > prev_quality:
                    # This frame detected more rows overall, so its OCR is
                    # likely more reliable.  Overwrite the earlier value.
                    self._race_placements[placement] = name
                    self._race_placement_quality[placement] = frame_quality
                    new_count += 1
            if new_count:
                self._save_race_frame(frame, len(self._races), f"placement_{len(self._race_placements):02d}")
            logger.debug(
                "Race results so far: %d placements", len(self._race_placements),
            )
        elif result["type"] == "overall" and self._seen_race_results:
            if "confidences" in result or self._expected_result_size() == 24:
                self._race_overall_frames += 1
                if self._race_overall_frames < 3:
                    return
            logger.info("Overall standings detected — race results complete")
            self._finish_race_results()

    def _handle_finalizing_match(self, frame: np.ndarray) -> None:
        if self._final_card_read is not None:
            self._continue_final_card_capture(frame)
            return
        if self._match_final_results is not None:
            return  # Already captured.

        if load_api_key():
            teams = self._match_settings.teams if self._match_settings else "No Teams"
            latest_placements = len(self._races[-1].placements) if self._races else 0
            player_count = max(self.player_count or 0, latest_placements) or 12
            # A complete prior race roster can corroborate a model-read
            # final card. Obscured or incomplete cards use the API path.
            reader = (self._name_model if teams == "No Teams"
                      else self._color_name_model)
            roster = self._latest_final_roster(player_count)
            # A full 24p card takes several seconds to read on the M3 Pro.
            # Use the separate result worker so capture can continue while
            # the model tries all verified team and no-team layouts.
            worker = (self._dark_race_result_model if teams == "No Teams"
                      else self._race_result_model)
            if (player_count == 24 and teams in
                    ("No Teams", "Two Teams", "Three Teams", "Four Teams") and
                    worker is not None and not worker.disabled and roster):
                self._handle_finalizing_match_model_async(frame, teams, roster)
                return
            model_layout = ((teams == "Two Teams" and player_count == 12) or
                            (teams == "No Teams" and 1 <= player_count <= 24))
            if model_layout and worker is not None and not worker.disabled and roster:
                self._handle_finalizing_match_model_async(frame, teams, roster)
                return
            if (model_layout and reader is not None and not reader.disabled
                    and roster):
                local = self._match_result_detector.detect(
                    frame, teams=teams, player_count=player_count,
                    model_only=True,
                )
                if local is not None:
                    rows = local.get("model_rows", [])
                    reconciled = reconcile_final_rows(rows, roster)
                    if (teams != "No Teams" or
                            {name for _, _, name, _ in reconciled} == set(roster)):
                        if local_final_standings(reconciled, teams, player_count) is not None:
                            self._handle_finalizing_match_ocr(frame, result=local)
                            return
            self._handle_finalizing_match_gemini(frame)
        else:
            teams = self._match_settings.teams if self._match_settings else "No Teams"
            player_count = self._expected_result_size() or self.player_count or 12
            worker = self._dark_race_result_model if teams == "No Teams" else self._race_result_model
            small_team_card = teams == "Two Teams" and player_count == 12
            supported = (small_team_card or teams == "No Teams"
                         or player_count == 24 and teams in TEAM_COLOR_ORDER)
            if supported and worker is not None and not worker.disabled:
                roster = self._latest_final_roster(player_count)
                self._handle_finalizing_match_model_async(
                    frame, teams, roster, local_only=True, player_count=player_count,
                )
                if small_team_card and self._match_banner_seen_at is None:
                    self._remember_cumulative_board(frame)
                    if self._cumulative_frames and time.monotonic() - self._state_entered_at >= 20:
                        self._start_cumulative_read(roster)
                return
            self._handle_finalizing_match_ocr(frame)

    def _remember_cumulative_board(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        if now - self._last_cumulative_sample < .2:
            return
        from mktracker.detection.team_results import _bands
        if len(_bands(frame)) == 12:
            self._cumulative_frames.append(frame.copy())
            self._last_cumulative_sample = now

    def _start_cumulative_read(self, roster: list[str]) -> None:
        assert self._match_settings is not None
        frames = list(self._cumulative_frames)
        self._cumulative_frames.clear()
        self._match_final_results = []
        self._transition(GameState.WAITING_FOR_MATCH)
        threading.Thread(
            target=self._read_cumulative_standings,
            args=(frames, roster, self._match_settings.race_count, self._match_seq,
                  self._match_dir, self._last_local_results_job),
            name="match-cumulative-results", daemon=True,
        ).start()

    def _read_cumulative_standings(
        self, frames: list[np.ndarray], roster: list[str], race_count: int,
        match_seq: int, match_dir: Path | None, race_job: threading.Thread | None,
    ) -> None:
        if race_job is not None:
            race_job.join()
        roster = self._completed_final_roster(12, roster, match_seq, match_dir)
        reader = self._race_result_model
        assert reader is not None
        seen_scores = {}
        seen_frames = set()
        for frame in reversed(frames):
            frame_id = hash(frame.tobytes())
            if frame_id in seen_frames:
                continue
            seen_frames.add(frame_id)
            with self._race_result_model_lock:
                rows = read_cumulative_rows(frame, reader, race_count)
            if not rows:
                continue
            scores = tuple((team, score) for team, _, _, score in rows)
            if scores not in seen_scores:
                seen_scores[scores] = rows, frame
                continue
            rows, evidence_frame = seen_scores[scores]
            rows = reconcile_final_rows(rows, roster)
            standings = local_final_standings(rows, "Two Teams", 12)
            if standings is not None:
                if match_dir is not None:
                    cv2.imwrite(str(match_dir / "cumulative_results.png"), evidence_frame)
                self._store_local_final_card(rows, standings, match_seq, match_dir)
                logger.info("Final standings read from two settled cumulative scoreboards")
                return
        logger.info("The last cumulative scoreboard could not be verified")

    def _handle_finalizing_match_model_async(
        self, frame: np.ndarray, teams: str, roster: list[str],
        *, local_only: bool = False, player_count: int | None = None,
    ) -> None:
        """Capture a loaded card, then read it off the capture thread."""
        if not self._match_result_detector._has_result_banner(frame, teams=teams):
            return
        if self._match_banner_seen_at is None:
            self._match_banner_seen_at = time.monotonic()
            self._save_frame(frame, "match_banner")
            return
        now = time.monotonic()
        if now - self._match_banner_seen_at < 1.0:
            return
        self._save_frame(frame, "match_results")
        attempt = _FinalCardRead(now, now, now, {hash(frame.tobytes())})
        self._final_card_read = attempt
        threading.Thread(
            target=self._read_keyed_final_card_model,
            args=(frame.copy(), teams, list(roster), self._match_seq,
                  self._match_dir),
            kwargs={"local_only": local_only, "race_job": self._last_local_results_job,
                    "attempt": attempt, "player_count": player_count},
            name="match-final-model-results", daemon=True,
        ).start()

    def _stop_final_card_capture(self) -> None:
        if self._final_card_read is not None:
            self._final_card_read.frames.put_nowait(None)
            self._final_card_read = None

    def _continue_final_card_capture(self, frame: np.ndarray) -> None:
        attempt = self._final_card_read
        assert attempt is not None
        now = time.monotonic()
        teams = self._match_settings.teams if self._match_settings else "No Teams"
        visible = self._match_result_detector._has_result_banner(frame, teams=teams)
        if visible:
            attempt.last_visible_at = now
        if (attempt.done.is_set() or now - attempt.started_at > _FINAL_CARD_RETRY_SECONDS
                or now - attempt.last_visible_at > _FINAL_CARD_BANNER_GRACE):
            self._stop_final_card_capture()
            self._transition(GameState.WAITING_FOR_MATCH)
            return
        if (not visible or now - attempt.last_sample_at < _FINAL_CARD_SAMPLE_INTERVAL
                or len(attempt.fingerprints) >= _FINAL_CARD_MAX_FRAMES):
            return
        attempt.last_sample_at = now
        fingerprint = hash(frame.tobytes())
        if fingerprint not in attempt.fingerprints:
            attempt.fingerprints.add(fingerprint)
            attempt.frames.put_nowait(frame.copy())

    def _read_keyed_final_card_model(
        self, frame: np.ndarray, teams: str, roster: list[str],
        match_seq: int, match_dir: Path | None,
        *, local_only: bool = False, race_job: threading.Thread | None = None,
        attempt: _FinalCardRead | None = None,
        player_count: int | None = None,
    ) -> None:
        """Try a complete model card, falling back to the existing API."""
        reader = (self._dark_race_result_model if teams == "No Teams"
                  else self._race_result_model)
        lock = (self._dark_race_result_model_lock if teams == "No Teams"
                else self._race_result_model_lock)
        player_count = player_count or (12 if local_only else len(roster))
        fallback_frame = frame
        score_evidence = None
        checked_score_evidence = False
        unresolved_score_match = False
        try:
            if race_job is not None:
                # The official card can arrive while the final race worker is
                # still reading names. Let the better roster finish first.
                race_job.join()
                roster = self._completed_final_roster(player_count, roster, match_seq, match_dir)
            assert reader is not None
            detector = MatchResultDetector(
                dark_model=reader if teams == "No Teams" else None,
                color_model=reader if teams != "No Teams" else None,
            )
            candidate = frame
            tries = 0
            while candidate is not None and not reader.disabled:
                tries += 1
                fallback_frame = candidate
                with lock:
                    local = detector.detect(
                        candidate, teams=teams, player_count=player_count,
                        model_only=True, allow_missing_names=len(roster) == player_count,
                    )
                if local is not None and not reader.disabled:
                    observed = local.get("model_rows", [])
                    rows = reconcile_final_rows(observed, roster, fill_blank_name=True)
                    needs_identity_check = (
                        unresolved_score_match or any(not name for _, _, name, _ in observed)
                        or (len(roster) == player_count
                            and {name for _, _, name, _ in observed} != set(roster))
                    )
                    names_verified_by_scores = False
                    if teams == "Two Teams" and len(rows) == player_count == 12 and needs_identity_check:
                        if not checked_score_evidence:
                            score_evidence = self._final_card_score_evidence(match_dir)
                            checked_score_evidence = True
                        if score_evidence is not None:
                            rows = score_evidence.identify_final_rows(observed)
                            names_verified_by_scores = rows is not None
                            if rows is None:
                                unresolved_score_match = True
                                logger.info("Final-card scores do not uniquely identify the recorded players")
                    if rows is not None and (local_only or names_verified_by_scores
                                             or {name for _, _, name, _ in rows} == set(roster)):
                        standings = local_final_standings(rows, teams, player_count)
                        if standings is not None:
                            if attempt is not None and match_dir is not None:
                                cv2.imwrite(str(match_dir / "match_results.png"), candidate)
                            self._store_local_final_card(rows, standings, match_seq, match_dir)
                            logger.info("Trained model resolved all %d final scores on frame %d", len(rows), tries)
                            return
                if attempt is None:
                    break
                try:
                    candidate = attempt.frames.get(timeout=_FINAL_CARD_RETRY_SECONDS + 2)
                except Empty:
                    break
            logger.info("Trained final card incomplete after %d frame(s)", tries)
        except Exception:
            logger.exception("Trained final-card read failed")
        finally:
            if attempt is not None:
                attempt.done.set()
        if not local_only and not unresolved_score_match:
            request_match_results(
                fallback_frame,
                self._make_match_results_callback(match_seq, match_dir),
                log_dir=match_dir,
            )

    @staticmethod
    def _final_card_score_evidence(match_dir: Path | None) -> LiveScoreEvidence | None:
        if match_dir is None:
            return None
        try:
            record = MatchRecord.load(match_dir)
            corrections = load_player_corrections(match_dir / PLAYER_CORRECTIONS_FILE)
        except (OSError, ValueError, KeyError):
            logger.debug("Final-card race evidence unavailable", exc_info=True)
            return None
        return live_score_evidence(record, corrections)

    def _completed_final_roster(
        self, player_count: int, fallback: list[str], match_seq: int, match_dir: Path | None,
    ) -> list[str]:
        with self._races_lock:
            if match_seq == self._match_seq:
                return self._latest_final_roster(player_count) or fallback
            record = self._load_stale_record(match_dir)
            if record is not None and record.races:
                races = [RaceInfo(
                    race.track_name, tuple(race.players),
                    tuple((row.place, row.name) for row in race.placements),
                ) for race in record.races]
                return self._latest_final_roster(player_count, races=races) or fallback
        return fallback

    def _store_local_final_card(
        self, rows: list[tuple[int, int, str, int]],
        standings: FinalStandings, match_seq: int, match_dir: Path | None,
    ) -> None:
        with self._races_lock:
            if match_seq != self._match_seq:
                self._apply_stale_local_final_card(match_dir, standings)
                return
            self._match_final_results = [(name, score) for _, _, name, score in rows]
            self._local_final_standings = standings
            self._match_completed_at = datetime.now()
            self._dump_match_summary()
            self._save_match_record()
            self._notify_match_ended()

    def _apply_stale_local_final_card(
        self, match_dir: Path | None, standings: FinalStandings,
    ) -> None:
        record = self._load_stale_record(match_dir)
        if record is None:
            return
        record.final_standings = standings
        if record.completed_at is None:
            record.completed_at = datetime.now().isoformat()
        record = reconcile_live_race_names(record)
        assert match_dir is not None
        self._save_match_table(match_dir, record)
        self._save_stale_record(match_dir, record)

    def _latest_final_roster(self, player_count: int, *, races: list[RaceInfo] | None = None) -> list[str]:
        """Corroborate the latest roster using repeated preview and result reads."""
        from mktracker.detection.session_names import reconcile_names
        from mktracker.video_timeline import VideoRace

        races = self._races if races is None else races
        observed = [VideoRace(
            start=0., placements=[[rank, name] for rank, name in race.placements],
            preview_players=list(race.players),
        ) for race in races]
        reconcile_names(observed)
        for race, corroborated in zip(reversed(races), reversed(observed)):
            names = [name for _, name in corroborated.placements]
            if len(names) == player_count and len(set(names)) == player_count:
                return names
            for names in ([name for _, name in race.placements], list(race.players)):
                if len(names) == player_count and len(set(names)) == player_count:
                    return names
        return []

    def _handle_finalizing_match_gemini(self, frame: np.ndarray) -> None:
        """Two-phase detection: spot the banner first, then wait 1s for
        results to load before capturing the frame for Gemini."""
        teams = self._match_settings.teams if self._match_settings else "No Teams"
        if not self._match_result_detector._has_result_banner(frame, teams=teams):
            return

        if self._match_banner_seen_at is None:
            # First frame with banner — save it and start the delay.
            self._match_banner_seen_at = time.monotonic()
            self._save_frame(frame, "match_banner")
            logger.info("Match results banner detected — waiting for results to load")
            return

        if time.monotonic() - self._match_banner_seen_at < 1.0:
            return

        # 1s has passed since banner appeared — capture and send.
        self._save_frame(frame, "match_results")
        log_dir = self._match_dir
        request_match_results(
            frame.copy(),
            self._make_match_results_callback(self._match_seq, self._match_dir),
            log_dir=log_dir,
        )
        # Mark as captured so we don't fire again, and transition.
        self._match_final_results = []
        logger.info("Match results frame sent to Gemini")
        self._transition(GameState.WAITING_FOR_MATCH)

    def _handle_finalizing_match_ocr(self, frame: np.ndarray,
                                     result: dict | None = None) -> None:
        """Original OCR-based match results reading."""
        teams = self._match_settings.teams if self._match_settings else "No Teams"
        player_count = self.player_count or 12

        if result is None:
            result = self._match_result_detector.detect(
                frame, teams=teams, player_count=player_count,
            )
        if result is None:
            return

        model_rows = result.get("model_rows")
        if model_rows:
            roster = self._latest_final_roster(len(model_rows))
            if roster:
                model_rows = reconcile_final_rows(model_rows, roster)
            result = {**result,
                      "results": [(name, score) for _, _, name, score in model_rows],
                      "model_rows": model_rows}
        standings = local_final_standings(
            result.get("model_rows", []), teams, player_count,
        )
        if len(result["results"]) != player_count or (model_rows and standings is None):
            return
        self._match_final_results = result["results"]
        self._local_final_standings = standings
        self._match_completed_at = datetime.now()
        self._save_frame(frame, "match_results")
        logger.info("Match final results:")
        for name, points in result["results"]:
            logger.info("  %s: %d pts", name, points)
        self._dump_match_summary()
        self._save_match_record()
        self._notify_match_ended()
        self._transition(GameState.WAITING_FOR_MATCH)

    def _make_match_results_callback(
        self,
        match_seq: int,
        match_dir: Path | None,
    ):
        """Return a callback that stores Gemini match results, or routes
        them to disk if the match is stale.

        Runs on a background thread."""
        def _on_results(parsed: dict | None, results: list[tuple[str, int]]) -> None:
            with self._races_lock:
                if match_seq != self._match_seq:
                    self._apply_stale_match_results(match_dir, parsed, results)
                    return
                self._gemini_match_results = parsed
                if results:
                    self._match_final_results = results
                    self._match_completed_at = datetime.now()
                    logger.info("Match final results from Gemini (%d players):", len(results))
                    for name, points in results:
                        logger.info("  %s: %d pts", name, points)
                else:
                    logger.warning("Gemini returned no match results")
                self._dump_match_summary()
                self._save_match_record()
                self._notify_match_ended()
        return _on_results

    def _dump_match_summary(self) -> None:
        """Log a full match summary using the configured logging handlers."""
        sep = "=" * 60
        lines = [sep, "MATCH SUMMARY", sep]

        if self._match_settings:
            s = self._match_settings
            lines.append(
                f"Settings: {s.cc_class}, {s.teams}, {s.items}, "
                f"{s.com_difficulty}, {s.race_count} races, {s.intermission}"
            )
        lines.append("")

        for i, race in enumerate(self._races, 1):
            rank_str = f"  (Your rank: {race.race_rank})" if race.race_rank else ""
            lines.append(f"Race {i}: {race.track_name}{rank_str}")
            if race.placements:
                lines.extend(f"  {place:>2}. {name}" for place, name in race.placements)
            else:
                lines.append("  (no placements)")
            lines.append("")

        if self._match_final_results:
            lines.append("Final Standings:")
            lines.extend(f"  {name}: {score} pts" for name, score in self._match_final_results)
        else:
            lines.append("Final Standings: (not available)")

        lines.append(sep)
        logger.info("\n%s", "\n".join(lines))

    def _state_after_race_results(self) -> GameState:
        """Return the next state after race results are finalised."""
        if (
            self._match_settings is not None
            and self._current_race >= self._match_settings.race_count
        ):
            logger.info("Final race completed (%d/%d)", self._current_race, self._match_settings.race_count)
            return GameState.FINALIZING_MATCH
        return GameState.WAITING_FOR_TRACK_PICK

    def _finish_race_results(self, *, local_only: bool = False, confirmed_only: bool = False) -> None:
        self._finalise_race_placements(local_only=local_only, confirmed_only=confirmed_only)
        self._transition(self._state_after_race_results())

    def _finalise_race_placements(self, *, local_only: bool = False, confirmed_only: bool = False) -> None:
        """Log and store accumulated race placements.

        Collected keyed frames go through the trained team reader in a
        background thread when supported; incomplete reads fall back to the
        existing async Gemini request.
        """
        if self._result_frames or (local_only and self._model_pre_result_frames):
            frames = self._result_frames
            self._result_frames = []
            prefetch = self._race_result_prefetch
            self._race_result_prefetch = None
            pre_frames = list(self._model_pre_result_frames)
            self._model_pre_result_frames.clear()
            race_index = len(self._races) - 1
            race_num = race_index + 1
            race_log_dir = self._race_dir(race_num)
            teams_setting = (
                self._match_settings.teams if self._match_settings else None
            )
            player_count = self.player_count or 0
            expected = (24 if teams_setting == "No Teams" else
                        self._expected_result_size() or player_count)
            manual_options = {"confirmed_only": True} if confirmed_only else {}
            if confirmed_only:
                recorded = self._races[race_index].expected_players
                expected = recorded or self._expected_result_size() or 24
            previous_teams = self._previous_result_teams(race_index, expected)
            preview = self._preview_roster.names()
            roster = (preview if len(preview) == expected else
                      list(self._races[race_index].players)
                      if race_index >= 0 else [])
            if len(roster) != expected and previous_teams:
                roster = list(previous_teams)
            reader = self._race_result_model
            team_model_size = ((local_only and teams_setting in TEAM_COLOR_ORDER)
                               or (teams_setting == "Two Teams" and len(roster) == 12)
                               or (teams_setting in TEAM_COLOR_ORDER and
                                   len(roster) == 24))
            if (team_model_size and
                    reader is not None and not reader.disabled):
                job = threading.Thread(
                    target=self._read_keyed_race_results_model,
                    args=(frames, race_index, self._match_seq,
                          self._match_dir, race_log_dir, roster, teams_setting),
                    kwargs={"local_only": local_only, "pre_frames": pre_frames,
                            "previous_teams": previous_teams, "expected_players": expected,
                            "prefetch": prefetch, **manual_options},
                    name=f"race-{race_num}-model-results", daemon=True,
                )
                if local_only:
                    self._last_local_results_job = job
                job.start()
                return
            dark_reader = self._dark_race_result_model
            if (teams_setting == "No Teams" and (len(roster) == 24 or local_only) and
                    dark_reader is not None and not dark_reader.disabled):
                options = {"local_only": True, **manual_options} if local_only else {}
                if confirmed_only:
                    options["expected_players"] = expected
                job = threading.Thread(
                    target=self._read_keyed_dark_race_results_model,
                    args=(frames, pre_frames, race_index, self._match_seq,
                          self._match_dir, race_log_dir, roster),
                    kwargs=options,
                    name=f"race-{race_num}-dark-model-results", daemon=True,
                )
                if confirmed_only:
                    self._last_local_results_job = job
                job.start()
                return
            if not local_only:
                request_race_results(
                    frames, race_num,
                    self._make_results_callback(
                        race_index, self._match_seq, self._match_dir,
                    ),
                    log_dir=race_log_dir,
                    teams_setting=teams_setting,
                )
                return
            if not confirmed_only:
                return

        # OCR path — use accumulated placements.
        placements = (self._race_name_votes.placements() if confirmed_only else
                      sorted(self._race_placements.items()))
        if not placements:
            logger.info("No race placements captured")
            self._save_match_record()
            return

        logger.info("Race placements collected (%d):", len(placements))
        for place, name in placements:
            logger.info("  %2d. %s", place, name)

        if self._races:
            teams_setting = self._match_settings.teams if self._match_settings else "No Teams"
            expected = self._races[-1].expected_players
            evidence = self._result_evidence(self._race_name_votes, self._race_team_color_votes)
            colors = (self._confirmed_colors(evidence) if expected else
                      {place: votes.most_common(1)[0][0]
                       for place, votes in self._race_team_color_votes.items() if votes})
            structured = local_race_teams(placements, colors, teams_setting) if (
                len(placements) == expected or not (expected or confirmed_only)) else None
            self._store_local_keyed_race_results(
                len(self._races) - 1, self._match_seq, self._match_dir, structured, placements,
                evidence=evidence, notify=False, confirmed_only=confirmed_only,
            )

    def _read_keyed_race_results_model(
        self, frames: list[np.ndarray], race_index: int, match_seq: int,
        match_dir: Path | None, log_dir: Path | None, roster: list[str],
        teams_setting: str = "Two Teams",
        *, local_only: bool = False, pre_frames: list[np.ndarray] | None = None,
        previous_teams: dict[str, str] | None = None, expected_players: int | None = None,
        prefetch: _RaceResultPrefetch | None = None, confirmed_only: bool = False,
    ) -> None:
        """Read collected team frames without blocking Live View."""
        race_num = race_index + 1
        reader = self._race_result_model
        votes = PlacementConsensus(roster)
        color_votes: dict[int, collections.Counter[str]] = {}
        player_count = expected_players or (12 if local_only else len(roster))
        short = False
        try:
            assert reader is not None
            frame_budget = 20 if player_count == 24 else 12
            selected = self._select_result_frames(frames, pre_frames if player_count == 24 else None,
                                                  frame_budget, preserve_start=player_count == 24)
            resolved = None
            with self._race_result_model_lock:
                if player_count == 24:
                    from mktracker.detection.team_results import _bands
                    candidates = []
                    for frame_id, frame in selected:
                        # Dark multi-team boards have no visible team-color
                        # partition. Leave those to Gemini rather than
                        # assigning teams from names or invoking legacy OCR.
                        if len(_bands(frame)) < 3:
                            continue
                        cached = prefetch.prefetched.get(id(frame)) if prefetch and prefetch.rank_only else None
                        if cached is None:
                            grid = self._result_detector.detect(
                                frame, teams=True, model_only=True,
                                color_model=reader, rank_only=True,
                            )
                        else:
                            grid, _ = cached
                        if grid and grid.get("type") == "race":
                            candidates.append((frame_id, frame, grid))
                    remaining = {rank: 2 for rank in range(1, 25)}
                    ordered = []
                    pending = list(candidates)
                    while pending and any(remaining.values()):
                        best = max(pending, key=lambda item:
                                   sum(remaining.get(rank, 0) > 0
                                       for rank in item[2]["row_centers"]))
                        if not any(remaining.get(rank, 0) > 0
                                   for rank in best[2]["row_centers"]):
                            break
                        ordered.append(best)
                        pending.remove(best)
                        for rank in best[2]["row_centers"]:
                            if rank in remaining:
                                remaining[rank] = max(0, remaining[rank] - 1)
                    if not local_only and any(remaining.values()):
                        ordered = []
                elif local_only:
                    ordered = [(frame_id, frame, None)
                               for frame_id, frame in self._prefer_full_team_frames(selected)]
                else:
                    ordered = [(frame_id, frame, None)
                               for frame_id, frame in selected]
                full_reads = 0
                short_candidates = []
                missing = set(range(1, player_count + 1))
                for frame_id, frame, grid in ordered:
                    recover_missing = local_only and player_count == 12 and full_reads >= 4
                    cached_result = None
                    if prefetch is not None and not prefetch.rank_only and not recover_missing and grid is None:
                        cached = prefetch.prefetched.get(id(frame))
                        if cached is not None:
                            grid, cached_result = cached
                    if grid is None:
                        grid = self._result_detector.detect(
                            frame, teams=True, model_only=True,
                            color_model=reader, rank_only=recover_missing,
                        )
                        if not grid or grid.get("type") != "race":
                            continue
                    if (expected_players == 12 and teams_setting == "Two Teams" and previous_teams
                            and set(grid.get("row_centers", ())) == set(range(1, 12))):
                        short_candidates.append((frame, grid))
                    if recover_missing:
                        centers = {rank: center for rank, center in grid.get("row_centers", {}).items()
                                   if rank in missing}
                        if not centers:
                            continue
                        grid = {**grid, "row_centers": centers}
                    else:
                        full_reads += 1
                    result = reader.read(frame, grid) if cached_result is None else cached_result
                    if local_only:
                        result = {**result, "results": [(place, name) for place, name in result["results"]
                                                        if 1 <= place <= player_count]}
                    self._add_result_observation(votes, color_votes, result, frame)
                    if local_only:
                        if log_dir is not None:
                            cv2.imwrite(str(log_dir / f"placement_{frame_id + 1:03d}.png"), frame)
                        evidence = votes.evidence()
                        missing = {rank for rank in range(1, player_count + 1)
                                   if evidence.get(str(rank), {}).get("frames", 0) < 2}
                        if color_votes and teams_setting in TEAM_COLOR_ORDER:
                            colored = self._confirmed_colors(self._result_evidence(votes, color_votes))
                            missing.update(set(range(1, player_count + 1)) - colored.keys())
                        if not missing:
                            break
                    else:
                        resolved = self._resolve_keyed_race_votes(
                            votes, color_votes, roster, teams_setting)
                    if resolved is not None:
                        break
                if resolved is None and player_count == 24 and ordered:
                    used_frames = {frame_id for frame_id, _, _ in ordered}
                    spare = [item for item in candidates if item[0] not in used_frames]
                    for _ in range(4):
                        evidence = votes.evidence()
                        missing = {rank for rank in range(1, 25)
                                   if evidence.get(str(rank), {}).get("frames", 0) < 2}
                        if not missing or not spare:
                            break
                        best = max(spare, key=lambda item:
                                   len(missing.intersection(item[2]["row_centers"])))
                        if not missing.intersection(best[2]["row_centers"]):
                            break
                        spare.remove(best)
                        frame_id, frame, grid = best
                        result = reader.read(frame, grid)
                        self._add_result_observation(votes, color_votes, result, frame)
                        resolved = self._resolve_keyed_race_votes(
                            votes, color_votes, roster, teams_setting)
                        if resolved is not None:
                            break
                if reader.disabled:
                    raise RuntimeError("trained result reader became unavailable")
                if resolved is None and short_candidates:
                    short = self._verify_short_team_board(short_candidates, reader)
            if resolved is None and previous_teams:
                resolved = self._resolve_changed_team_roster(
                    votes, color_votes, player_count, teams_setting, previous_teams)
            if resolved is not None:
                structured, placements = resolved
                self._store_local_keyed_race_results(
                    race_index, match_seq, match_dir, structured, placements,
                    evidence=self._result_evidence(votes, color_votes),
                    confirmed_only=confirmed_only,
                )
                logger.info("Race %d: trained model resolved all %d team placements",
                            race_num, len(placements))
                return
            if not local_only:
                logger.info("Race %d: trained result incomplete; using Gemini fallback", race_num)
        except Exception:
            logger.exception("Race %d: trained result read failed", race_num)
        if short:
            placements = votes.placements()
            evidence = self._result_evidence(votes, color_votes)
            if 8 <= len(placements) < 11:
                placements, evidence = self._recover_missing_live_rows(
                    selected, placements, evidence, expected=11,
                )
            disconnect = self._identify_race_disconnect(placements, evidence, previous_teams)
            if disconnect:
                self._store_local_keyed_race_results(
                    race_index, match_seq, match_dir, None, placements,
                    evidence=evidence, disconnect=disconnect, confirmed_only=confirmed_only,
                )
                logger.info("Race %d: scored a confirmed 11-player board with %s disconnected",
                            race_num, disconnect.name)
                return
        if local_only:
            placements = votes.placements()
            evidence = self._result_evidence(votes, color_votes)
            if player_count == 12 and 8 <= len(placements) < player_count:
                placements, evidence = self._recover_missing_live_rows(selected, placements, evidence)
            structured = None
            if len(placements) == player_count:
                colors = self._confirmed_colors(evidence)
                structured = local_race_teams(placements, colors, teams_setting)
                if structured is None and previous_teams:
                    structured = self._teams_from_same_roster(placements, colors, teams_setting, previous_teams)
            self._store_local_keyed_race_results(race_index, match_seq, match_dir, structured, placements,
                                                 evidence=evidence, confirmed_only=confirmed_only)
            logger.info("Race %d: local model read %d placements", race_num, len(placements))
            return
        request_race_results(
            frames, race_num,
            self._make_results_callback(race_index, match_seq, match_dir,
                                        evidence=self._result_evidence(votes, color_votes),
                                        draft=votes.placements()),
            log_dir=log_dir, teams_setting=teams_setting,
        )

    @staticmethod
    def _prefer_full_team_frames(selected: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
        from mktracker.detection.team_results import _bands
        return sorted(selected, key=lambda item: len(_bands(item[1])), reverse=True)

    @staticmethod
    def _select_result_frames(
        frames: list[np.ndarray] | tuple[np.ndarray, ...], pre_frames: list[np.ndarray] | None,
        budget: int, *, preserve_start: bool,
    ) -> list[tuple[int, np.ndarray]]:
        # The leading rows of the scroll may appear only briefly. Keep the
        # first samples at capture cadence before subsampling the long hold.
        leading = min(len(frames), 12) if preserve_start else 0
        stride = max(1, (len(frames) - leading + budget - 1) // budget)
        selected = [*frames[:leading], *frames[leading::stride]]
        if frames and selected[-1] is not frames[-1]:
            selected.append(frames[-1])
        return list(enumerate([*(pre_frames or []), *selected]))

    @staticmethod
    def _add_result_observation(votes, color_votes, result, frame) -> None:
        if votes.add(result, frame_id=hash(frame.tobytes())):
            for place, color in result.get("team_colors", {}).items():
                if color in ("red", "blue", "yellow", "green"):
                    color_votes.setdefault(int(place), collections.Counter())[color] += 1

    @staticmethod
    def _result_evidence(
        votes: PlacementConsensus, color_votes: dict[int, collections.Counter[str]] | None = None,
    ) -> dict[str, dict]:
        evidence = votes.evidence(include_spellings=True)
        for rank, name in votes.placements():
            row = evidence[str(rank)]
            row["ocr_name"] = name
            counts = color_votes.get(rank) if color_votes else None
            if counts and len(counts) == 1:
                color, support = counts.most_common(1)[0]
                # The colour belongs to the ranked row. A corroborated name
                # can be normalized against the roster and have no exact
                # spelling votes even when its bar was read consistently.
                if support >= 2 and row["frames"] >= 2:
                    row["team_color"] = color
        return evidence

    @staticmethod
    def _confirmed_colors(evidence: dict[str, dict]) -> dict[int, str]:
        return {int(rank): row["team_color"] for rank, row in evidence.items() if "team_color" in row}

    @staticmethod
    def _verify_short_team_board(candidates, reader) -> bool:
        """Check the characteristic +12/+10 awards on distinct 11-row boards."""
        seen = set()
        verified = 0
        for frame, grid in candidates:
            fingerprint = hash(frame.tobytes())
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            if "name_crop_x" not in grid:
                continue
            h, w = frame.shape[:2]
            left = grid["name_crop_x"][1]
            centers = grid["row_centers"]
            crops = [frame[max(0, round(centers[rank] - h * 22 / 1080)):
                           round(centers[rank] + h * 22 / 1080),
                           round(w * left):round(w * (left + .054))]
                     for rank in (1, 2)]
            if any(not crop.size for crop in crops):
                continue
            awards = reader.predict_crops(crops, width=64)
            if (len(awards) == 2 and all(confidence >= .8 and text.strip().lstrip("+") == str(points)
                                         for (text, confidence), points in zip(awards, MK_POINTS_11P[:2]))):
                verified += 1
                if verified >= 2:
                    return True
        return False

    @staticmethod
    def _identify_race_disconnect(placements, evidence, previous_teams) -> RaceDisconnect | None:
        if (not previous_teams or collections.Counter(previous_teams.values()) != {"red": 6, "blue": 6}
                or sorted(rank for rank, _ in placements) != list(range(1, 12))
                or len({name_key(name) for _, name in placements}) != 11):
            return None
        colors = GameStateMachine._confirmed_colors(evidence)
        observed = collections.Counter(colors.get(rank) for rank, _ in placements)
        if sorted((observed["red"], observed["blue"])) != [5, 6]:
            return None
        short_color = "red" if observed["red"] == 5 else "blue"
        prior = {name_key(name): (name, color) for name, color in previous_teams.items()}
        if len(prior) != 12:
            return None
        remaining = {key for key, (_, color) in prior.items() if color == short_color}
        for rank, name in placements:
            key = name_key(name)
            if key in prior and prior[key][1] != colors[rank]:
                return None
            if colors[rank] != short_color:
                continue
            matches = {candidate for candidate in remaining if similar_names(key, candidate)}
            if len(matches) != 1:
                return None
            remaining.difference_update(matches)
        missing, = remaining
        return RaceDisconnect(prior[missing][0], short_color)

    def _recover_missing_live_rows(self, selected, placements, evidence, *, expected: int = 12):
        """Use a second local reader on the current scoreboard when a rank is missing."""
        from mktracker.detection.team_results import _bands, _layout_shift, _plus_rows, read_team_results

        known = {rank: name_key(name) for rank, name in placements}
        missing = set(range(1, expected + 1)) - known.keys()
        recovery = PlacementConsensus()
        colors = {}
        read_count = 0
        recovered = []
        for _, frame in selected:
            bands = _bands(frame)
            if len(bands) < 10 or _plus_rows(frame, bands, _layout_shift(frame, bands)) < 3:
                continue
            result = read_team_results(frame)
            read_count += 1
            if result and result["type"] == "race":
                rows = {rank: name_key(name) for rank, name in result["results"]}
                matches = sum(similar_names(name, rows.get(rank, "")) for rank, name in known.items())
                moved = sum(name in rows.values() and rows.get(rank) != name for rank, name in known.items())
                if matches * 2 >= len(known) and moved < 2:
                    self._add_result_observation(
                        recovery, colors, {**result, "results": [(rank, name) for rank, name in result["results"]
                                                                 if rank in missing]}, frame,
                    )
                    observed = recovery.evidence()
                    recovered = [(rank, name) for rank, name in recovery.placements()
                                 if observed[str(rank)]["frames"] >= 2
                                 and observed[str(rank)]["agreement"] >= .8
                                 and name_key(name) not in known.values()]
                    if len(recovered) == len(missing):
                        break
            if read_count >= 4:
                break
        if not recovered:
            return placements, evidence
        updates = self._result_evidence(recovery, colors)
        merged = {rank: row.copy() for rank, row in evidence.items()}
        merged.update({str(rank): updates[str(rank)] for rank, _ in recovered})
        for rank, choices in colors.items():
            if str(rank) in merged and len(choices) == 1 and choices.total() >= 2:
                merged[str(rank)].setdefault("team_color", next(iter(choices)))
        return sorted([*placements, *recovered], key=lambda row: row[0]), merged

    @staticmethod
    def _teams_from_same_roster(placements, observed, teams_setting, previous_teams):
        # Use prior colors only for exact identities. An isolated spelling
        # variation may remain in the display if its current bar agrees with
        # the only unmatched prior player's color.
        colors = TEAM_COLOR_ORDER.get(teams_setting)
        if not colors or set(observed.values()) != set(colors):
            return None

        def key(name):
            return "".join(char for char in name_key(name) if char.isalnum())

        previous = {key(name): color for name, color in previous_teams.items()}
        current = {key(name): rank for rank, name in placements}
        if (len(previous) != len(previous_teams) or len(current) != len(placements)
                or "" in current or "" in previous or len(current) != len(previous)):
            return None
        old_names = previous.keys() - current.keys()
        new_names = current.keys() - previous.keys()
        known = {rank: previous[name] for name, rank in current.items() if name in previous}
        if old_names:
            if len(old_names) != 1:
                return None
            old, = old_names
            new, = new_names
            rank = current[new]
            color = observed.get(rank)
            if color != previous[old] or not similar_names(old, new):
                return None
            known[rank] = color
        if any(known.get(rank) != color for rank, color in observed.items()):
            return None
        return local_race_teams(placements, known, teams_setting)

    @staticmethod
    def _resolve_changed_team_roster(votes, color_votes, expected, teams, previous_teams):
        placements = votes.placements()
        if [rank for rank, _ in placements] != list(range(1, expected + 1)):
            return None
        observed = {name_key(name) for _, name in placements}
        previous_teams = {name_key(name): color for name, color in previous_teams.items()}
        prior = set(previous_teams)
        # A corroborated substitution can change one name without changing
        # the room size. Larger mismatches need review or the existing fallback.
        if len(prior) != expected or len(observed - prior) != 1 or len(prior - observed) != 1:
            return None
        colors = GameStateMachine._confirmed_colors(GameStateMachine._result_evidence(votes, color_votes))
        current = {name_key(name): colors.get(rank) for rank, name in placements}
        departed = next(iter(prior - observed))
        arrived = next(iter(observed - prior))
        if (any(previous_teams[name] != current[name] for name in prior & observed)
                or previous_teams[departed] != current[arrived]):
            return None
        structured = local_race_teams(placements, colors, teams)
        return (structured, placements) if structured is not None else None

    def _previous_result_teams(self, race_index: int, expected: int) -> dict[str, str]:
        for index in range(race_index - 1, -1, -1):
            previous = self._build_race_record(index + 1, self._races[index])
            if len(previous.placements) != expected:
                continue
            teams = {player.name: team.color
                     for team in previous.teams or [] if team.color
                     for player in team.players
                     if previous.result_evidence.get(str(player.place), {}).get("team_color") == team.color}
            if len({name_key(name) for name in teams}) == expected:
                return teams
        return {}

    @staticmethod
    def _resolve_keyed_race_votes(
        votes: PlacementConsensus,
        color_votes: dict[int, collections.Counter[str]],
        roster: list[str],
        teams_setting: str = "Two Teams",
    ) -> tuple[dict, list[tuple[int, str]]] | None:
        placements = [(int(place), name) for place, name in votes.placements()]
        expected = len(roster)
        if (expected not in (12, 24) or
                [place for place, _ in placements] != list(range(1, expected + 1)) or
                len(set(roster)) != expected):
            return None
        evidence = votes.evidence()
        if any(evidence.get(str(place), {}).get("frames", 0) < 2
               for place in range(1, expected + 1)):
            return None
        rows = [(0, place, name, 0) for place, name in placements]
        reconciled = reconcile_final_rows(rows, roster, min_similarity=.75)

        def digits(value: str) -> str:
            return "".join(char for char in unicodedata.normalize("NFKC", value)
                           if char.isdecimal())

        if (any(digits(old[2]) and digits(new[2]) and
                digits(old[2]) != digits(new[2])
                for old, new in zip(rows, reconciled)) or
                {name for _, _, name, _ in reconciled} != set(roster)):
            return None
        placements = [(place, name) for _, place, name, _ in reconciled]
        colors = {}
        for place, counts in color_votes.items():
            ranked = counts.most_common()
            if ranked and len(ranked) == 1 and ranked[0][1] >= 2:
                colors[place] = ranked[0][0]
        structured = local_race_teams(placements, colors, teams_setting)
        return (structured, placements) if structured is not None else None

    def _read_keyed_dark_race_results_model(
        self, frames: list[np.ndarray], pre_frames: list[np.ndarray],
        race_index: int, match_seq: int, match_dir: Path | None,
        log_dir: Path | None, roster: list[str], *, local_only: bool = False,
        confirmed_only: bool = False, expected_players: int = 24,
    ) -> None:
        """Read a scrolling 24p no-team board, including its leading tail."""
        race_num = race_index + 1
        reader = self._dark_race_result_model
        votes = PlacementConsensus(roster)
        try:
            assert reader is not None
            selected = self._select_result_frames(frames, pre_frames, 12, preserve_start=True)
            resolved = None
            with self._dark_race_result_model_lock:
                candidates = []
                for frame_id, frame in selected:
                    grid = self._result_detector.detect(
                        frame, teams=True, model_only=True,
                        dark_model=reader, rank_only=True,
                    )
                    if grid and grid.get("type") == "race":
                        candidates.append((frame_id, frame, grid))
                # A fast rank-only pass can reject an incomplete scroll
                # before spending time on 320px name inference.
                covered = set().union(*(set(grid["row_centers"])
                                        for _, _, grid in candidates))
                if expected_players == 24 and set(range(1, 25)) <= covered:
                    remaining = set(range(1, 25))
                    pending = list(candidates)
                    ordered = []
                    while remaining:
                        best = max(pending, key=lambda item:
                                   len(set(item[2]["row_centers"]) & remaining))
                        ordered.append(best)
                        pending.remove(best)
                        remaining -= set(best[2]["row_centers"])
                    for frame_id, frame, grid in ordered + pending:
                        accepted = votes.add(reader.read(frame, grid), frame_id=hash(frame.tobytes()))
                        if accepted and local_only and log_dir is not None:
                            cv2.imwrite(str(log_dir / f"placement_{frame_id + 1:03d}.png"), frame)
                        resolved = self._resolve_keyed_dark_race_votes(votes, roster)
                        if local_only:
                            raw = votes.placements()
                            repeated = ([rank for rank, _ in raw] == list(range(1, 25)) and
                                        all(row.get("spelling_frames", 0) >= 2 and row["agreement"] >= .8
                                            for row in votes.evidence(include_spellings=True).values()))
                            resolved = (resolved or raw) if repeated else None
                        if resolved is not None:
                            break
                elif local_only:
                    for frame_id, frame, grid in candidates:
                        accepted = votes.add(reader.read(frame, grid), frame_id=hash(frame.tobytes()))
                        if accepted and log_dir is not None:
                            cv2.imwrite(str(log_dir / f"placement_{frame_id + 1:03d}.png"), frame)
                if reader.disabled:
                    raise RuntimeError("trained dark result reader became unavailable")
            if resolved is not None:
                placements = resolved
                structured = {
                    "mode": "no_teams",
                    "teams": [{
                        "name": None, "tag": None,
                        "race_points": None, "race_winner": None,
                        "players": [{"place": place, "name": name}
                                    for place, name in placements],
                    }],
                }
                self._store_local_keyed_race_results(
                    race_index, match_seq, match_dir, structured, placements,
                    evidence=self._result_evidence(votes),
                    confirmed_only=confirmed_only,
                )
                logger.info("Race %d: trained model resolved all 24 placements", race_num)
                return
            logger.info("Race %d: trained dark result incomplete", race_num)
        except Exception:
            logger.exception("Race %d: trained dark result failed", race_num)
        if local_only:
            placements = [(place, name) for place, name in votes.placements()
                          if 1 <= place <= expected_players]
            self._store_local_keyed_race_results(
                race_index, match_seq, match_dir, None, placements,
                evidence=self._result_evidence(votes), confirmed_only=confirmed_only,
            )
            return
        request_race_results(
            frames, race_num,
            self._make_results_callback(race_index, match_seq, match_dir,
                                        evidence=self._result_evidence(votes), draft=votes.placements()),
            log_dir=log_dir, teams_setting="No Teams",
        )

    @staticmethod
    def _resolve_keyed_dark_race_votes(
        votes: PlacementConsensus, roster: list[str],
    ) -> list[tuple[int, str]] | None:
        placements = [(int(place), name) for place, name in votes.placements()]
        if ([place for place, _ in placements] != list(range(1, 25)) or
                len(set(roster)) != 24):
            return None
        rows = [(0, place, name, 0) for place, name in placements]
        reconciled = reconcile_final_rows(rows, roster, min_similarity=.75)

        def digits(value: str) -> str:
            return "".join(char for char in unicodedata.normalize("NFKC", value)
                           if char.isdecimal())

        if (any(digits(old[2]) and digits(new[2]) and
                digits(old[2]) != digits(new[2])
                for old, new in zip(rows, reconciled)) or
                {name for _, _, name, _ in reconciled} != set(roster)):
            return None
        return [(place, name) for _, place, name, _ in reconciled]

    def _store_local_keyed_race_results(
        self, race_index: int, match_seq: int, match_dir: Path | None,
        structured: dict | None, placements: list[tuple[int, str]], *,
        evidence: dict[str, dict] | None = None, disconnect: RaceDisconnect | None = None,
        notify: bool = True, confirmed_only: bool = False,
    ) -> None:
        if confirmed_only:
            notify = False
            evidence = evidence or {}
            confirmed = [(place, name) for place, name in placements
                         if evidence.get(str(place), {}).get("status") == "confirmed"]
            if len(confirmed) != len(placements):
                structured = None
                disconnect = None
            placements = confirmed
        self._store_race_results(race_index, match_seq, match_dir, structured,
                                 placements, local=True, notify=notify, evidence=evidence, disconnect=disconnect)

    def _store_race_results(
        self, race_index: int, match_seq: int, match_dir: Path | None,
        structured: dict | None, placements: list[tuple[int, str]], *,
        local: bool, notify: bool = True, evidence: dict[str, dict] | None = None,
        disconnect: RaceDisconnect | None = None,
    ) -> None:
        with self._races_lock:
            if match_seq != self._match_seq:
                self._apply_stale_results(match_dir, race_index, structured, placements,
                                          evidence=evidence, disconnect=disconnect)
                return
            if not 0 <= race_index < len(self._races):
                logger.warning("Results callback: race index %d out of range", race_index)
                return
            old = self._races[race_index]
            updated = dataclasses.replace(
                old, placements=tuple((place, name) for place, name in placements),
                local_results=structured if local else None,
                gemini_results=None if local else structured,
                result_evidence=evidence or old.result_evidence,
                disconnect=disconnect,
            )
            previous = self._build_race_record(race_index + 1, old)
            candidate = self._build_race_record(race_index + 1, updated)
            if candidate == previous or not previous.accepts_result(candidate):
                if previous.expected_players and not previous.placements:
                    self._save_match_record()
                return
            self._races[race_index] = updated
            self._save_match_record()
            if notify:
                self._notify_race_results(race_index)

    def _make_results_callback(
        self,
        race_index: int,
        match_seq: int,
        match_dir: Path | None,
        *, evidence: dict[str, dict] | None = None,
        draft: list[tuple[int, str]] | None = None,
    ):
        """Return a callback that stores Gemini race results into the
        correct ``RaceInfo``, or routes them to disk if the match is stale.

        Runs on a background thread."""
        def _on_results(parsed: dict | None, placements: list[tuple[int, str]]) -> None:
            if not parsed and not placements and draft:
                self._store_race_results(race_index, match_seq, match_dir, None, draft,
                                         local=True, notify=False, evidence=evidence)
                return
            self._store_race_results(race_index, match_seq, match_dir, parsed,
                                     placements, local=False, evidence=evidence)
        return _on_results

    # -- match record persistence -----------------------------------------

    def _save_match_record(self) -> None:
        """Snapshot current match state and write ``match.json`` to the
        match folder.  Cheap and idempotent — call freely whenever match
        data changes.

        **Strict opt-in rule**: persistence is gated on
        ``_match_started_at`` being set.  That field is only populated by
        either real settings detection in :meth:`_handle_waiting` or an
        explicit :meth:`start_manual_match` call.  This prevents "ghost
        matches" — folders created lazily by frame-saving handlers after
        a manual ``advance()`` — from polluting the history store with
        empty or partial records.

        Callers may optionally hold ``_races_lock``; this method does not
        acquire it.  Reads of ``self._races`` are safe under the GIL because
        the only mutation by background threads is single-index assignment
        via :func:`dataclasses.replace`.
        """
        if self._match_dir is None or self._match_settings is None:
            return
        if self._match_started_at is None:
            return  # strict rule: never persist a match that wasn't started
        try:
            record = self._build_match_record()
        except Exception:
            logger.exception("Failed to build match record")
            return
        if record.final_standings is not None:
            self._save_match_table(self._match_dir, record)
        try:
            record.save(self._match_dir)
        except Exception:
            logger.exception("Failed to save match record")

    @staticmethod
    def _save_match_table(match_dir: Path, record: MatchRecord) -> None:
        """Render the Lorenzi-style results table and save it to
        ``match_dir/table.png``. Safe to call whenever final standings are
        present; logs and swallows any rendering error."""
        try:
            png = generate_table(match_table_record(record, match_dir))
            (match_dir / TABLE_FILE).write_bytes(png)
        except Exception:
            logger.exception("Failed to generate match table for %s", match_dir.name)

    def refresh_match_table(self, match_dir: Path) -> None:
        """Refresh the saved table after a placement name correction."""
        with self._races_lock:
            record = self._load_stale_record(match_dir)
            if record is not None and record.final_standings is not None:
                self._save_match_table(match_dir, record)

    def _build_match_record(self) -> MatchRecord:
        """Build a :class:`MatchRecord` snapshot of the current match."""
        assert self._match_settings is not None
        settings = MatchSettingsRecord(
            cc_class=self._match_settings.cc_class,
            teams=self._match_settings.teams,
            items=self._match_settings.items,
            com_difficulty=self._match_settings.com_difficulty,
            race_count=self._match_settings.race_count,
            intermission=self._match_settings.intermission,
        )
        races = [
            self._build_race_record(i + 1, race)
            for i, race in enumerate(self._races)
        ]
        record = MatchRecord(
            match_id=self._match_dir.name if self._match_dir else "",
            started_at=(self._match_started_at or datetime.now()).isoformat(),
            completed_at=(
                self._match_completed_at.isoformat()
                if self._match_completed_at else None
            ),
            settings=settings,
            races=races,
            final_standings=self._build_final_standings(),
        )
        return reconcile_live_race_names(record) if self._local_final_standings is not None else record

    _race_fields_from_gemini = staticmethod(race_fields_from_gemini)

    _final_standings_from_gemini = staticmethod(final_standings_from_gemini)

    @classmethod
    def _build_race_record(cls, race_number: int, race: RaceInfo) -> RaceRecord:
        """Convert a :class:`RaceInfo` into a serialisable :class:`RaceRecord`.

        Structured Gemini or local colour-group data preserves team scores;
        otherwise flat placements are retained without team fields.
        """
        structured = race.gemini_results or race.local_results
        if structured:
            mode, teams, placements = cls._race_fields_from_gemini(structured)
            teams_field: list[TeamGroup] | None = teams
        else:
            mode = None
            teams_field = None
            placements = [
                PlayerPlacement(place=int(p), name=str(n))
                for p, n in race.placements
            ]

        return RaceRecord(
            race_number=race_number,
            track_name=race.track_name,
            players=list(race.players),
            user_rank=race.race_rank,
            mode=mode,
            placements=placements,
            teams=teams_field,
            expected_players=race.expected_players,
            result_evidence=race.result_evidence,
            disconnect=race.disconnect,
        )

    def _build_final_standings(self) -> FinalStandings | None:
        """Build :class:`FinalStandings` from Gemini structured results when
        available, otherwise from the flat OCR ``(name, score)`` list."""
        gemini = self._gemini_match_results
        if gemini:
            return self._final_standings_from_gemini(gemini)

        if self._local_final_standings is not None:
            return self._local_final_standings

        flat = self._match_final_results
        if flat:
            # OCR path: ordered list of (name, score) — derive place from index.
            return FinalStandings(
                mode=None,
                players=[
                    PlayerPlacement(place=i + 1, name=name, score=score)
                    for i, (name, score) in enumerate(flat)
                ],
                teams=None,
            )

        return None

    # -- stale-callback writes --------------------------------------------

    def _load_stale_record(self, match_dir: Path | None) -> MatchRecord | None:
        """Load the on-disk ``match.json`` for an orphaned in-flight callback.

        Returns ``None`` (and logs a warning) if the file is missing or
        unreadable — the callback then silently drops its result, which is
        the right thing to do for an orphaned write.
        """
        if match_dir is None:
            return None
        try:
            return MatchRecord.load(match_dir)
        except Exception:
            logger.warning(
                "Stale callback: failed to load match %s",
                match_dir.name, exc_info=True,
            )
            return None

    def _save_stale_record(self, match_dir: Path, record: MatchRecord) -> None:
        try:
            record.save(match_dir)
        except OSError:
            logger.exception("Failed to save stale match %s", match_dir.name)

    def _apply_stale_rank(
        self, match_dir: Path | None, race_index: int, rank: int | None,
    ) -> None:
        """Persist a Gemini rank result whose match has already been
        replaced in the live state machine."""
        record = self._load_stale_record(match_dir)
        if record is None:
            return
        if not (0 <= race_index < len(record.races)):
            logger.warning(
                "Stale match %s: race index %d out of range (have %d races)",
                match_dir.name if match_dir else "?", race_index, len(record.races),
            )
            return
        record.races[race_index].user_rank = rank
        assert match_dir is not None  # _load_stale_record returned non-None
        self._save_stale_record(match_dir, record)
        logger.info(
            "Stale match %s: race %d rank set to %s",
            match_dir.name, race_index + 1, rank,
        )

    def _apply_stale_results(
        self,
        match_dir: Path | None,
        race_index: int,
        parsed: dict | None,
        placements: list[tuple[int, str]],
        *, evidence: dict[str, dict] | None = None, disconnect: RaceDisconnect | None = None,
    ) -> None:
        """Persist Gemini race results whose match has already been replaced."""
        record = self._load_stale_record(match_dir)
        if record is None:
            return
        if not (0 <= race_index < len(record.races)):
            logger.warning(
                "Stale match %s: race index %d out of range (have %d races)",
                match_dir.name if match_dir else "?", race_index, len(record.races),
            )
            return
        target = record.races[race_index]
        if parsed:
            mode, teams, places = self._race_fields_from_gemini(parsed)
            candidate = dataclasses.replace(target, mode=mode, teams=teams, placements=places)
        elif placements:
            candidate = dataclasses.replace(target, mode=None, teams=None, placements=[
                PlayerPlacement(place=int(p), name=str(n)) for p, n in placements])
        else:
            return  # nothing to write
        if evidence:
            candidate.result_evidence = evidence
        candidate.disconnect = disconnect
        if target == candidate or not target.accepts_result(candidate):
            return
        record.races[race_index] = candidate
        assert match_dir is not None
        self._save_stale_record(match_dir, record)
        logger.info(
            "Stale match %s: race %d results set (%d placements)",
            match_dir.name, race_index + 1, len(candidate.placements),
        )

    def _apply_stale_match_results(
        self,
        match_dir: Path | None,
        parsed: dict | None,
        results: list[tuple[str, int]],
    ) -> None:
        """Persist Gemini final-standings whose match has already been replaced."""
        record = self._load_stale_record(match_dir)
        if record is None:
            return
        if parsed:
            record.final_standings = self._final_standings_from_gemini(parsed)
        elif results:
            record.final_standings = FinalStandings(
                mode=None,
                players=[
                    PlayerPlacement(place=i + 1, name=name, score=score)
                    for i, (name, score) in enumerate(results)
                ],
                teams=None,
            )
        else:
            return  # nothing to write
        if record.completed_at is None:
            record.completed_at = datetime.now().isoformat()
        assert match_dir is not None
        if record.final_standings is not None:
            self._save_match_table(match_dir, record)
        self._save_stale_record(match_dir, record)
        player_count = (
            len(record.final_standings.players)
            if record.final_standings else 0
        )
        logger.info(
            "Stale match %s: final standings set (%d players)",
            match_dir.name, player_count,
        )

    # -- debug helpers -----------------------------------------------------

    def _race_dir(self, race_num: int) -> Path:
        """Return the debug directory for a given race, creating it if needed."""
        if self._match_dir is None:
            self._match_dir = _create_match_dir(datetime.now())
        race_dir = self._match_dir / f"race_{race_num:02d}"
        race_dir.mkdir(exist_ok=True)
        return race_dir

    def _debug_placements_dir(self) -> Path | None:
        if self._match_dir is None or not self._races:
            return None
        return self._match_dir / f"race_{len(self._races):02d}" / "debug_placements"

    def _dump_pre_placement_buffer(self) -> None:
        """Write the rolling pre-placement frame buffer to
        ``<race_dir>/debug_placements/pre_NN.png``. Called when the first
        placement frame arrives in debug mode."""
        if not self._pre_results_buffer:
            return
        out_dir = self._debug_placements_dir()
        if out_dir is not None:
            for i, buf in enumerate(self._pre_results_buffer, 1):
                self._debug_frames.submit(out_dir / f"pre_{i:02d}.png", buf)
        self._pre_results_buffer.clear()

    def _capture_post_placement_frame(self, frame: np.ndarray) -> None:
        if self._post_results_dir is None:
            return
        self._post_results_count += 1
        path = self._post_results_dir / f"post_{self._post_results_count:02d}.png"
        self._debug_frames.submit(path, frame.copy())
        if self._post_results_count >= _DEBUG_PLACEMENT_CONTEXT:
            self._post_results_dir = None

    def _save_race_frame(self, frame: np.ndarray, race_num: int, label: str) -> None:
        race_dir = self._race_dir(race_num)
        safe = re.sub(r"[^\w\-]", "_", label)
        path = race_dir / f"{safe}.png"
        cv2.imwrite(str(path), frame)
        logger.debug("Saved debug frame: %s", path)

    def _dispatch_vote_save(
        self,
        race_num: int,
        buffered: list[tuple[float, np.ndarray]],
    ) -> None:
        """Find the oldest buffered frame containing the
        "course has been selected" yellow banner and save it as
        ``<race_dir>/vote.png``.

        Runs on a daemon thread so banner detection (HSV mask + row
        density on up to 12 frames) never blocks the state machine.
        Silently no-ops if no buffered frame contains the banner — that
        match's race just won't have a vote snapshot, which the UI
        handles gracefully.
        """
        if not buffered or self._match_dir is None:
            return
        race_dir = self._race_dir(race_num)

        def _worker() -> None:
            try:
                for _ts, vote_frame in buffered:
                    if self._vote_banner_detector.is_active(vote_frame):
                        path = race_dir / "vote.png"
                        cv2.imwrite(str(path), vote_frame)
                        logger.info(
                            "Race %d: saved vote frame to %s", race_num, path,
                        )
                        return
                logger.debug(
                    "Race %d: no vote banner found in %d buffered frames",
                    race_num, len(buffered),
                )
            except Exception:
                logger.exception("Vote-frame save failed for race %d", race_num)

        threading.Thread(target=_worker, daemon=True).start()

    def _save_votes_frames(self, race_num: int) -> None:
        """Dump the entire rolling pre-track buffer to
        ``<race_dir>/debug_votes/vote_NN.png``.

        The voting roulette appears briefly before the track-name banner;
        rather than detect it we just keep every frame sampled during
        ``WAITING_FOR_TRACK_PICK``.  Frames are saved in chronological
        order (oldest first), so ``vote_01.png`` is the earliest
        buffered frame and the highest-numbered file is the frame just
        before track detection fired.  No-op if the buffer is empty
        (e.g. debug mode was toggled on partway through the state).
        """
        if not self._pre_track_buffer or self._match_dir is None:
            return
        out_dir = self._match_dir / f"race_{race_num:02d}" / "debug_votes"
        for i, (_ts, vote_frame) in enumerate(self._pre_track_buffer, start=1):
            self._debug_frames.submit(out_dir / f"vote_{i:02d}.png", vote_frame)

    def _save_frame(self, frame: np.ndarray, label: str) -> None:
        if self._match_dir is None:
            self._match_dir = _create_match_dir(datetime.now())
        safe = re.sub(r"[^\w\-]", "_", label)
        path = self._match_dir / f"{safe}.png"
        cv2.imwrite(str(path), frame)
        logger.debug("Saved debug frame: %s", path)

    # -- discord webhook notifications ------------------------------------

    def _enqueue_webhook(self, post: Callable[[], None]) -> None:
        """Send snapshots in order without holding up frame processing."""
        with self._webhook_lock:
            self._webhook_queue.append(post)
            if self._webhook_running:
                return
            self._webhook_running = True

        def drain() -> None:
            while True:
                with self._webhook_lock:
                    if not self._webhook_queue:
                        self._webhook_running = False
                        return
                    next_post = self._webhook_queue.popleft()
                try:
                    next_post()
                except Exception:
                    logger.exception("Discord webhook worker failed")

        threading.Thread(target=drain, daemon=True).start()

    def _notify_match_started(
        self, *, manual: bool, frame: np.ndarray | None = None,
    ) -> None:
        """Post a match-start embed to the configured Discord webhook.

        If *frame* is given, the settings screenshot is attached to the
        message and displayed inside the embed. No-op if no webhook URL
        is configured. Runs on a daemon thread so network failures never
        stall the state machine. Post failures are logged but not surfaced
        to the UI.
        """
        url = load_webhook_url()
        if not url or self._match_settings is None:
            return
        if not load_event_enabled(EVENT_MATCH_START):
            return

        s = self._match_settings
        unix_ts = int(time.time())
        title = "🏁 Manual Match Started" if manual else "🏁 Match Started"
        match_id = self.current_match_id or ""

        embed: dict = {
            "title": title,
            "color": 0x2ECC71,
            "fields": [
                {"name": "Class", "value": s.cc_class, "inline": True},
                {"name": "Teams", "value": s.teams, "inline": True},
                {"name": "Items", "value": s.items, "inline": True},
                {"name": "COM", "value": s.com_difficulty, "inline": True},
                {"name": "Races", "value": str(s.race_count), "inline": True},
                {"name": "Intermission", "value": s.intermission, "inline": True},
                {
                    "name": "Started",
                    "value": f"<t:{unix_ts}:F> (<t:{unix_ts}:R>)",
                    "inline": False,
                },
            ],
            "footer": {
                "text": f"MKWorld Tracker · {match_id}" if match_id else "MKWorld Tracker",
            },
        }

        files: list[tuple[str, bytes]] | None = None
        if frame is not None:
            ok, buf = cv2.imencode(".png", frame)
            if ok:
                filename = "match_settings.png"
                files = [(filename, buf.tobytes())]
                embed["image"] = {"url": f"attachment://{filename}"}
            else:
                logger.warning(
                    "Discord webhook: failed to PNG-encode match_settings frame",
                )

        def _post() -> None:
            ok, msg = send_message(
                url, embeds=[embed], username="MKWorld Tracker", files=files,
            )
            if ok:
                logger.info("Discord webhook: match-start message delivered")
            else:
                logger.warning(
                    "Discord webhook: match-start post failed: %s", msg,
                )

        self._enqueue_webhook(_post)

    def _notify_race_results(self, race_index: int) -> None:
        """Post a race-results embed to the webhook when *team mode* is
        active and scores could be computed from the just-written results.

        Fires once per race after a Gemini or local model callback has stored
        placements + team groups into the on-disk record. No-op for FFA
        (no team mode), for OCR-only data without team structure, or when
        the event toggle is off. Runs on a daemon thread.
        """
        url = load_webhook_url()
        if not url:
            return
        if not load_event_enabled(EVENT_RACE_RESULTS):
            return
        try:
            record = self._build_match_record()
        except Exception:
            logger.exception(
                "webhook: failed to build match record for race-results embed",
            )
            return
        if not (0 <= race_index < len(record.races)):
            return
        settings = record.settings
        observed_race = record.races[race_index]
        race = race_for_scoring(observed_race, settings)

        scores = race_team_scores(race, settings)
        if scores is None or len(scores) < 2:
            return  # not team mode or couldn't score
        if race_index in self._race_result_notified:
            return
        self._race_result_notified.add(race_index)

        ranked = sorted(scores, key=lambda kv: kv[1], reverse=True)
        winner_name, winner_pts = ranked[0]
        runner_pts = ranked[1][1]
        delta = winner_pts - runner_pts
        total_races = settings.race_count
        race_number = race.race_number
        track = race.track_name or "Unknown track"
        match_id = self.current_match_id or ""
        match_dir = self.current_match_dir
        team_tags = match_team_tags(record, match_dir)
        team_labels = {}
        if team_tags:
            identities = TeamColors(record)
            groups = {team.name or f"Team {index}": team
                      for index, team in enumerate(race.teams or [], 1)}
            for name, _ in ranked:
                color = identities.group_color(groups[name]) if name in groups else identities.label_color(name)
                if color in team_tags:
                    team_labels[name] = team_tags[color]
        team_progress = match_team_progress(record, team_tags)
        cumulative, counted = team_progress.scores, set(team_progress.races)
        two_team_history = set(team_progress.totals) == {"red", "blue"}
        latest_result = max((item.race_number for item in record.races if item.placements), default=race_number)
        finished = len(record.races) - (self._state is GameState.WAITING_FOR_RACE_END)
        through = min(total_races, max(latest_result, finished))
        courses = {item.race_number: item.track_name for item in record.races}
        missing = through - len(counted)
        progress = f"**Match standings · {len(counted)} / {total_races} races scored**"
        if cumulative:
            title = _team_lead(cumulative, final=len(counted) == total_races)
            if missing:
                title += " on recorded results"
                progress += f"\nThrough race {through} · {missing} pending or unverified"
            elif len(counted) == total_races:
                progress = f"**Recorded race totals · {total_races} / {total_races} races scored**"
                if cumulative[0][1] > cumulative[1][1]:
                    title = f"🏆 {cumulative[0][0]} wins"
            description = f"{progress}\n{_team_score_lines(cumulative)}"
            if two_team_history:
                difference = team_progress.totals["red"] - team_progress.totals["blue"]
                description += f"\n**Difference · {team_progress.labels['red']}** — {difference:+} pts"
        else:
            title = "Match standings pending"
            description = f"{progress}\nWaiting for comparable team results."
        if self._match_end_notified:
            final_record = corrected_match_record(record, match_dir, team_tags=team_tags)
            if official := final_team_scores(final_record):
                description += f"\n\n**Final results**\n{_team_score_lines(official)}"

        winner_label = team_labels.get(winner_name, winner_name)
        if delta > 0:
            unit = "point" if delta == 1 else "points"
            race_line = f"{winner_label} won the race by {delta} {unit}"
        else:
            race_winners = ", ".join(team_labels.get(name, name) for name, points in ranked
                                     if points == winner_pts)
            race_line = f"{race_winners} tied this race at {winner_pts} pts"

        unix_ts = int(time.time())
        embed: dict = {
            "title": title[:256],
            "description": description,
            "color": 0x3498DB,
            "fields": [
                {"name": f"Race {race_number} / {total_races} — {track}", "value": race_line, "inline": False},
                {
                    "name": "Finished",
                    "value": f"<t:{unix_ts}:F> (<t:{unix_ts}:R>)",
                    "inline": False,
                },
            ],
            "footer": {
                "text": (
                    f"MKWorld Tracker · {match_id} · race {race_number}"
                    if match_id else f"MKWorld Tracker · race {race_number}"
                ),
            },
        }

        files: list[tuple[str, bytes]] | None = None
        icon = _load_track_icon_bytes(race.track_name)
        if icon is not None:
            filename, data = icon
            files = [(filename, data)]
            embed["image"] = {"url": f"attachment://{filename}"}

        def _post() -> None:
            player_names = race_player_names(record, match_dir, race_number, counted=counted)
            embed["fields"][1:1] = _build_team_placement_fields(race, ranked, team_labels, player_names)
            if race is not observed_race and race.disconnect:
                name = player_names.get(12, race.disconnect.name)
                embed["description"] += f"\n\nIncluding DC points for {name} · 1 point"
            if two_team_history:
                _add_race_history(embed, team_progress, courses, through)
            ok, msg = send_message(
                url, embeds=[embed], username="MKWorld Tracker", files=files,
            )
            if ok:
                logger.info(
                    "Discord webhook: race %d results delivered (%s)",
                    race_number, winner_label,
                )
            else:
                logger.warning(
                    "Discord webhook: race-results post failed: %s", msg,
                )

        self._enqueue_webhook(_post)

    def _notify_match_ended(self) -> None:
        """Post a match-complete embed (with rendered results table) to the
        configured Discord webhook.

        Snapshots the current match into a :class:`MatchRecord` on the
        state-machine thread, then hands table rendering + the HTTP POST
        off to a daemon thread. No-op if no URL is configured, the event
        is disabled, or final standings aren't set yet. Post failures are
        logged, never surfaced to the UI.
        """
        url = load_webhook_url()
        if not url:
            return
        if not load_event_enabled(EVENT_MATCH_END):
            return
        try:
            raw = self._build_match_record()
            team_tags = match_team_tags(raw, self.current_match_dir)
            record = corrected_match_record(raw, self.current_match_dir, team_tags=team_tags)
            table_record = match_table_record(raw, self.current_match_dir, team_tags=team_tags)
        except Exception:
            logger.exception("webhook: failed to build match record for match-end embed")
            return
        if record.final_standings is None:
            return
        if self._match_end_notified:
            return
        self._match_end_notified = True

        match_id = self.current_match_id or ""
        completed_races = len(self._races)
        total_races = (
            self._match_settings.race_count if self._match_settings else completed_races
        )
        winner_line = _format_winner_line(record.final_standings)
        colors = TEAM_COLOR_ORDER.get(record.settings.teams)
        description = None
        if colors:
            if ranked := final_team_scores(record):
                winner_line = _team_lead(ranked, final=True)
                description = f"**Final results**\n{_team_score_lines(ranked)}"
            else:
                recorded, counted = match_team_scores(raw, team_tags)
                winner_line = "Final results unavailable"
                if recorded:
                    description = (
                        f"**Recorded race totals · {len(counted)} / {total_races} races scored**\n"
                        f"{_team_lead(recorded, final=len(counted) == total_races)} on recorded results\n"
                        f"{_team_score_lines(recorded)}"
                    )

        def _post() -> None:
            try:
                png = generate_table(table_record)
            except Exception:
                logger.exception(
                    "webhook: failed to render table for match-end embed",
                )
                png = None

            unix_ts = int(time.time())
            embed: dict = {
                "title": "🏆 Match Complete",
                "color": 0xF1C40F,
                "fields": [
                    {"name": "Winner", "value": winner_line, "inline": False},
                    {
                        "name": "Races",
                        "value": f"{completed_races} / {total_races}",
                        "inline": True,
                    },
                    {
                        "name": "Completed",
                        "value": f"<t:{unix_ts}:F> (<t:{unix_ts}:R>)",
                        "inline": False,
                    },
                ],
                "footer": {
                    "text": f"MKWorld Tracker · {match_id}" if match_id else "MKWorld Tracker",
                },
            }
            if description:
                embed["description"] = description
            if table_record.final_standings != record.final_standings:
                adjusted = final_team_scores(table_record)
                if adjusted:
                    embed["description"] += f"\n\n**Table · 12-player scoring**\n{_team_score_lines(adjusted)}"
            files: list[tuple[str, bytes]] | None = None
            if png:
                files = [("table.png", png)]
                embed["image"] = {"url": "attachment://table.png"}

            ok, msg = send_message(
                url, embeds=[embed], username="MKWorld Tracker", files=files,
            )
            if ok:
                logger.info("Discord webhook: match-end message delivered")
            else:
                logger.warning(
                    "Discord webhook: match-end post failed: %s", msg,
                )

        self._enqueue_webhook(_post)

    # -- transitions -------------------------------------------------------

    def _transition(self, new_state: GameState) -> None:
        logger.info("State: %s -> %s", self._state.name, new_state.name)
        if new_state is GameState.WAITING_FOR_TRACK_PICK:
            self._current_race += 1
            self._pre_track_buffer.clear()
        elif new_state is GameState.WAITING_FOR_MATCH:
            self._current_race = 0
        self._state = new_state
        self._state_entered_at = time.monotonic()
