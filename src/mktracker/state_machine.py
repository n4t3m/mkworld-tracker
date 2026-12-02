from __future__ import annotations

import collections
import dataclasses
import logging
import re
import threading
import time
import unicodedata
from datetime import datetime
from enum import Enum, auto
from pathlib import Path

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
from mktracker.detection.name_consensus import PlacementConsensus
from mktracker.detection.preview_roster import PreviewRoster, preview_slot_count
from mktracker.detection.track_select import TrackSelectDetector
from mktracker.detection.vote_banner import VoteBannerDetector
from mktracker.debug_config import load_debug_mode
from mktracker.discord_webhook import (
    EVENT_MATCH_END,
    EVENT_MATCH_START,
    EVENT_RACE_RESULTS,
    load_event_enabled,
    load_webhook_url,
    send_message,
)
from mktracker.team_scoring import (
    TEAM_COLOR_ORDER, local_final_standings, local_race_teams, race_team_scores,
)
from mktracker.gemini_client import load_api_key
from mktracker.gemini_match_results import request_match_results
from mktracker.gemini_rank import request_race_rank
from mktracker.gemini_results import request_race_results
from mktracker.match_record import (
    FinalStandings,
    MatchRecord,
    MatchSettingsRecord,
    PlayerPlacement,
    RaceRecord,
    TeamGroup,
    final_standings_from_gemini,
    race_fields_from_gemini,
)
from mktracker.table_generator import generate_table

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
    # Prefer Gemini structured data when available.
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
            value = "\n".join(f"`{p.place:>2}.` {p.name}" for p in players)
            fields.append({
                "name": f"{name} — {pts} pts",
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
        value = "\n".join(f"`{p.place:>2}.` {p.name}" for p in players)
        fields.append({
            "name": f"{name} — {pts} pts",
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
        self._local_result_streak = 0
        self._result_reader_mode: str | None = None
        self._seen_race_results = False
        self._colored_results_seen = False
        self._colored_result_absent_since: float | None = None
        self._result_frames: list[np.ndarray] = []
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
        self._match_final_results: list[tuple[str, int]] | None = None
        self._gemini_match_results: dict | None = None
        self._local_final_standings: FinalStandings | None = None
        self._match_banner_seen_at: float | None = None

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
        self._local_result_streak = 0
        self._result_reader_mode = None
        self._seen_race_results = False
        self._colored_results_seen = False
        self._colored_result_absent_since = None
        self._result_frames = []
        self._model_pre_result_frames.clear()
        self._pre_results_buffer.clear()
        self._pre_results_dumped = False
        self._post_results_count = 0
        self._match_final_results = None
        self._gemini_match_results = None
        self._local_final_standings = None
        self._match_banner_seen_at = None
        self._pre_track_buffer.clear()

    def reset(self) -> None:
        """Reset to WAITING_FOR_MATCH, clearing all match data."""
        self._clear_match_data()
        self._match_settings = None
        self._match_started_at = None
        # Drop the match folder pointer so the next real or manual match
        # gets a fresh timestamped directory rather than reusing the old one.
        self._match_dir = None
        # Invalidate any in-flight Gemini callbacks for the prior match —
        # they will route their result to the on-disk match record instead
        # of writing into the (now-cleared) live state.
        self._match_seq += 1
        self._track_detector._last_match_time = 0.0
        self._transition(GameState.WAITING_FOR_MATCH)

    def close(self) -> None:
        """Release persistent local OCR workers when Live View shuts down."""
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
        self._match_seq += 1
        now = datetime.now()
        self._match_started_at = now
        self._match_dir = _MATCHES_DIR / now.strftime("%Y%m%d_%H%M%S")
        self._match_dir.mkdir(parents=True, exist_ok=True)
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
        next_state = self._ADVANCE_ORDER.get(self._state)
        if next_state is None:
            return
        self._transition(next_state)

    # -- main update -------------------------------------------------------

    @screen_reader
    def update(self, frame: np.ndarray) -> None:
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

    # -- state handlers ----------------------------------------------------

    def _handle_waiting(self, frame: np.ndarray) -> None:
        settings = self._match_detector.detect(frame)
        if settings is None:
            return
        self._clear_match_data()
        self._match_settings = settings
        # Invalidate any in-flight Gemini callbacks for the prior match.
        self._match_seq += 1
        now = datetime.now()
        self._match_started_at = now
        self._match_dir = _MATCHES_DIR / now.strftime("%Y%m%d_%H%M%S")
        self._match_dir.mkdir(parents=True, exist_ok=True)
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

        # Temporary debugging: log the frame that triggered FINISH detection.
        _DEBUG_FINISH_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cv2.imwrite(str(_DEBUG_FINISH_DIR / f"{ts}.png"), frame)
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
        self._model_pre_result_frames.clear()
        self._pre_results_buffer.clear()
        self._pre_results_dumped = False
        self._post_results_count = 0
        self._transition(GameState.DETECTING_RACE_RANK)

    def _handle_detecting_rank(self, frame: np.ndarray) -> None:
        elapsed = time.monotonic() - self._state_entered_at

        if elapsed < 2.0:
            return

        # Save the full frame to debug_rank/ for LLM experimentation.
        _DEBUG_RANK_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cv2.imwrite(str(_DEBUG_RANK_DIR / f"{ts}.png"), frame)
        self._save_race_frame(frame, len(self._races), "rank")
        logger.info("Race rank frame captured (1s after FINISH)")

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
            if load_api_key():
                self._result_reader_mode = "gemini"
            elif (self._match_settings is not None and self._match_settings.teams == "Two Teams"
                  and self._is_twelve_player_preview() and self._race_result_model is not None
                  and not self._race_result_model.disabled):
                self._result_reader_mode = "local"
            else:
                self._result_reader_mode = "ocr"
        local_only = self._result_reader_mode == "local"

        if elapsed > 30.0:
            logger.warning(
                "Race results reading timed out after %.0fs", elapsed,
            )
            self._finalise_race_placements(local_only=local_only)
            self._transition(self._state_after_race_results())
            return

        if self._result_reader_mode != "ocr":
            self._handle_reading_results_gemini(frame, local_only=local_only)
        else:
            self._handle_reading_results_ocr(frame)

    def _is_twelve_player_preview(self) -> bool:
        slots = self._preview_slots or self._preview_roster.visible_slot_count()
        return slots == 12 if slots is not None else self.player_count == 12

    def _handle_reading_results_gemini(self, frame: np.ndarray, *,
                                       local_only: bool = False) -> None:
        """Collect result frames using a lightweight bar and +points check."""
        if local_only:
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
            self._colored_results_seen |= local_only or len(_bands(frame)) >= 3
            self._colored_result_absent_since = None
            if self.debug_mode and not self._pre_results_dumped:
                self._dump_pre_placement_buffer()
                self._pre_results_dumped = True
            self._seen_race_results = True
            self._result_frames.append(frame.copy())
            frame_num = len(self._result_frames)
            if not local_only:
                self._save_race_frame(frame, len(self._races), f"placement_{frame_num:02d}")
            logger.debug(
                "Collected race result frame %d for Gemini", frame_num,
            )
        elif self._seen_race_results:
            if (local_only and self._match_settings is not None
                    and self._current_race >= self._match_settings.race_count):
                self._remember_cumulative_board(frame)
            if self._colored_results_seen:
                now = time.monotonic()
                if self._colored_result_absent_since is None:
                    self._colored_result_absent_since = now
                # Colored +points briefly vanish mid-animation on the local
                # 12p VOD, then return 2.5 seconds later. Wait for a sustained
                # absence before finalizing the board.
                if now - self._colored_result_absent_since < 3.0:
                    return
            if self.debug_mode and self._post_results_count < _DEBUG_PLACEMENT_CONTEXT:
                self._post_results_count += 1
                self._save_post_placement_frame(frame, self._post_results_count)
                if self._post_results_count < _DEBUG_PLACEMENT_CONTEXT:
                    return  # keep sampling for the rest of the post-burst window
            logger.info("Overall standings detected — reading %d buffered frames",
                        len(self._result_frames))
            self._finalise_race_placements(local_only=local_only)
            self._transition(self._state_after_race_results())
        elif self.debug_mode:
            # Pre-placement window: keep a rolling buffer of the most recent
            # frames so we can dump them once placements first appear.
            self._pre_results_buffer.append(frame.copy())
        if (not has_results and not self._seen_race_results and
                self._match_settings is not None and
                self._match_settings.teams == "No Teams" and
                self.player_count == 24 and
                self._dark_race_result_model is not None):
            # The high-rank rows on a scrolling 24p board can appear before
            # the generic +point signal first fires. Keep up to two seconds
            # solely for the local model; Gemini still receives its original
            # result-frame list.
            self._model_pre_result_frames.append(frame.copy())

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
            for place, color in result.get("team_colors", {}).items():
                if color in ("red", "blue", "yellow", "green"):
                    self._race_team_color_votes.setdefault(
                        int(place), collections.Counter())[color] += 1
            consensus = "confidences" in result
            if consensus:
                self._race_name_votes.add(result, frame_id=hash(frame.tobytes()))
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
            if "confidences" in result:
                self._race_overall_frames += 1
                if self._race_overall_frames < 3:
                    return
            logger.info("Overall standings detected — race results complete")
            self._finalise_race_placements()
            self._transition(self._state_after_race_results())

    def _handle_finalizing_match(self, frame: np.ndarray) -> None:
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
            worker = self._race_result_model
            if (teams == "Two Teams" and self._is_twelve_player_preview()
                    and worker is not None and not worker.disabled):
                roster = self._latest_final_roster(12)
                self._handle_finalizing_match_model_async(frame, teams, roster, local_only=True)
                if (self.state is GameState.FINALIZING_MATCH
                        and self._match_banner_seen_at is None):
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
        *, local_only: bool = False,
    ) -> None:
        """Capture a loaded card, then read it off the capture thread."""
        if not self._match_result_detector._has_result_banner(frame, teams=teams):
            return
        if self._match_banner_seen_at is None:
            self._match_banner_seen_at = time.monotonic()
            self._save_frame(frame, "match_banner")
            return
        if time.monotonic() - self._match_banner_seen_at < 1.0:
            return
        self._save_frame(frame, "match_results")
        # The snapshot is claimed exactly once. A late result is routed to
        # this match's on-disk record if another match starts meanwhile.
        self._match_final_results = []
        self._transition(GameState.WAITING_FOR_MATCH)
        threading.Thread(
            target=self._read_keyed_final_card_model,
            args=(frame.copy(), teams, list(roster), self._match_seq,
                  self._match_dir),
            kwargs={"local_only": True, "race_job": self._last_local_results_job}
            if local_only else {},
            name="match-final-model-results", daemon=True,
        ).start()

    def _read_keyed_final_card_model(
        self, frame: np.ndarray, teams: str, roster: list[str],
        match_seq: int, match_dir: Path | None,
        *, local_only: bool = False, race_job: threading.Thread | None = None,
    ) -> None:
        """Try a complete model card, falling back to the existing API."""
        reader = (self._dark_race_result_model if teams == "No Teams"
                  else self._race_result_model)
        lock = (self._dark_race_result_model_lock if teams == "No Teams"
                else self._race_result_model_lock)
        player_count = 12 if local_only else len(roster)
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
            with lock:
                local = detector.detect(
                    frame, teams=teams, player_count=player_count,
                    model_only=True,
                )
            if local is not None and not reader.disabled:
                rows = reconcile_final_rows(local.get("model_rows", []), roster)
                if local_only or {name for _, _, name, _ in rows} == set(roster):
                    standings = local_final_standings(rows, teams, player_count)
                    if standings is not None:
                        self._store_local_final_card(
                            rows, standings, match_seq, match_dir,
                        )
                        logger.info("Trained model resolved all %d final scores", len(rows))
                        return
            logger.info("Trained final card incomplete")
        except Exception:
            logger.exception("Trained final-card read failed")
        if local_only:
            return
        request_match_results(
            frame,
            self._make_match_results_callback(match_seq, match_dir),
            log_dir=match_dir,
        )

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
        self._match_final_results = result["results"]
        self._local_final_standings = local_final_standings(
            result.get("model_rows", []), teams, player_count,
        )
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
        """Print a full match summary to the terminal."""
        sep = "=" * 60
        print(f"\n{sep}")
        print("MATCH SUMMARY")
        print(sep)

        if self._match_settings:
            s = self._match_settings
            print(f"Settings: {s.cc_class}, {s.teams}, {s.items}, "
                  f"{s.com_difficulty}, {s.race_count} races, {s.intermission}")
        print()

        for i, race in enumerate(self._races, 1):
            rank_str = f"  (Your rank: {race.race_rank})" if race.race_rank else ""
            print(f"Race {i}: {race.track_name}{rank_str}")
            if race.placements:
                for place, name in race.placements:
                    print(f"  {place:>2}. {name}")
            else:
                print("  (no placements)")
            print()

        if self._match_final_results:
            print("Final Standings:")
            for name, score in self._match_final_results:
                print(f"  {name}: {score} pts")
        else:
            print("Final Standings: (not available)")

        print(sep)

    def _state_after_race_results(self) -> GameState:
        """Return the next state after race results are finalised."""
        if (
            self._match_settings is not None
            and self._current_race >= self._match_settings.race_count
        ):
            logger.info("Final race completed (%d/%d)", self._current_race, self._match_settings.race_count)
            return GameState.FINALIZING_MATCH
        return GameState.WAITING_FOR_TRACK_PICK

    def _finalise_race_placements(self, *, local_only: bool = False) -> None:
        """Log and store accumulated race placements.

        Collected keyed frames go through the trained team reader in a
        background thread when supported; incomplete reads fall back to the
        existing async Gemini request.
        """
        if self._result_frames:
            frames = self._result_frames
            self._result_frames = []
            pre_frames = list(self._model_pre_result_frames)
            self._model_pre_result_frames.clear()
            race_index = len(self._races) - 1
            race_num = race_index + 1
            race_log_dir = self._race_dir(race_num)
            teams_setting = (
                self._match_settings.teams if self._match_settings else None
            )
            player_count = self.player_count or 0
            expected = (12 if local_only else 24 if teams_setting == "No Teams" else
                        player_count if teams_setting in TEAM_COLOR_ORDER
                        and player_count in (12, 24) else 0)
            preview = self._preview_roster.names()
            roster = (preview if len(preview) == expected else
                      list(self._races[race_index].players)
                      if race_index >= 0 else [])
            reader = self._race_result_model
            team_model_size = (local_only or (teams_setting == "Two Teams" and len(roster) == 12)
                               or (teams_setting in TEAM_COLOR_ORDER and
                                   len(roster) == 24))
            if (team_model_size and
                    reader is not None and not reader.disabled):
                job = threading.Thread(
                    target=self._read_keyed_race_results_model,
                    args=(frames, race_index, self._match_seq,
                          self._match_dir, race_log_dir, roster, teams_setting),
                    kwargs={"local_only": True} if local_only else {},
                    name=f"race-{race_num}-model-results", daemon=True,
                )
                if local_only:
                    self._last_local_results_job = job
                job.start()
                return
            dark_reader = self._dark_race_result_model
            if (teams_setting == "No Teams" and len(roster) == 24 and
                    dark_reader is not None and not dark_reader.disabled):
                threading.Thread(
                    target=self._read_keyed_dark_race_results_model,
                    args=(frames, pre_frames, race_index, self._match_seq,
                          self._match_dir, race_log_dir, roster),
                    name=f"race-{race_num}-dark-model-results", daemon=True,
                ).start()
                return
            request_race_results(
                frames, race_num,
                self._make_results_callback(
                    race_index, self._match_seq, self._match_dir,
                ),
                log_dir=race_log_dir,
                teams_setting=teams_setting,
            )
            return

        # OCR path — use accumulated placements.
        if not self._race_placements:
            logger.info("No race placements captured")
            return

        logger.info("Race placements collected (%d):", len(self._race_placements))
        for p in sorted(self._race_placements):
            logger.info("  %2d. %s", p, self._race_placements[p])

        # Update the most recent RaceInfo with placements.
        if self._races:
            placements = sorted(self._race_placements.items())
            colors = {place: votes.most_common(1)[0][0]
                      for place, votes in self._race_team_color_votes.items() if votes}
            teams_setting = self._match_settings.teams if self._match_settings else "No Teams"
            structured = local_race_teams(placements, colors, teams_setting)
            with self._races_lock:
                old = self._races[-1]
                self._races[-1] = dataclasses.replace(
                    old,
                    placements=tuple(placements), local_results=structured,
                )
                self._save_match_record()

    def _read_keyed_race_results_model(
        self, frames: list[np.ndarray], race_index: int, match_seq: int,
        match_dir: Path | None, log_dir: Path | None, roster: list[str],
        teams_setting: str = "Two Teams",
        *, local_only: bool = False,
    ) -> None:
        """Read collected team frames without blocking Live View."""
        race_num = race_index + 1
        reader = self._race_result_model
        votes = PlacementConsensus(roster)
        color_votes: dict[int, collections.Counter[str]] = {}
        player_count = 12 if local_only else len(roster)
        try:
            assert reader is not None
            frame_budget = 20 if player_count == 24 else 12
            stride = max(1, (len(frames) + frame_budget - 1) // frame_budget)
            selected = list(enumerate(frames))[::stride]
            if selected and selected[-1][0] != len(frames) - 1:
                selected.append((len(frames) - 1, frames[-1]))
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
                        grid = self._result_detector.detect(
                            frame, teams=True, model_only=True,
                            color_model=reader, rank_only=True,
                        )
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
                    if any(remaining.values()):
                        ordered = []
                elif local_only:
                    from mktracker.detection.team_results import _bands
                    ordered = [(frame_id, frame, None)
                               for frame_id, frame in sorted(
                                   selected, key=lambda item: len(_bands(item[1])), reverse=True)]
                else:
                    ordered = [(frame_id, frame, None)
                               for frame_id, frame in selected]
                full_reads = 0
                missing = set(range(1, player_count + 1))
                for frame_id, frame, grid in ordered:
                    recover_missing = local_only and full_reads >= 4
                    if grid is None:
                        grid = self._result_detector.detect(
                            frame, teams=True, model_only=True,
                            color_model=reader, rank_only=recover_missing,
                        )
                        if not grid or grid.get("type") != "race":
                            continue
                    if recover_missing:
                        centers = {rank: center for rank, center in grid.get("row_centers", {}).items()
                                   if rank in missing}
                        if not centers:
                            continue
                        grid = {**grid, "row_centers": centers}
                    else:
                        full_reads += 1
                    result = reader.read(frame, grid)
                    if local_only:
                        result = {**result, "results": [(place, name) for place, name in result["results"]
                                                        if 1 <= place <= player_count]}
                    votes.add(result, frame_id=frame_id)
                    for place, color in result.get("team_colors", {}).items():
                        if color in TEAM_COLOR_ORDER.get(teams_setting, ()):
                            color_votes.setdefault(int(place), collections.Counter())[color] += 1
                    if local_only:
                        if log_dir is not None:
                            cv2.imwrite(str(log_dir / f"placement_{frame_id + 1:03d}.png"), frame)
                        evidence = votes.evidence()
                        missing = {rank for rank in range(1, player_count + 1)
                                   if evidence.get(str(rank), {}).get("frames", 0) < 2}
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
                        votes.add(result, frame_id=frame_id)
                        for place, color in result.get("team_colors", {}).items():
                            if color in TEAM_COLOR_ORDER.get(teams_setting, ()):
                                color_votes.setdefault(int(place), collections.Counter())[color] += 1
                        resolved = self._resolve_keyed_race_votes(
                            votes, color_votes, roster, teams_setting)
                        if resolved is not None:
                            break
                if reader.disabled:
                    raise RuntimeError("trained result reader became unavailable")
            if resolved is not None:
                structured, placements = resolved
                self._store_local_keyed_race_results(
                    race_index, match_seq, match_dir, structured, placements,
                )
                logger.info("Race %d: trained model resolved all %d team placements",
                            race_num, len(placements))
                return
            if not local_only:
                logger.info("Race %d: trained result incomplete; using Gemini fallback", race_num)
        except Exception:
            logger.exception("Race %d: trained result read failed", race_num)
        if local_only:
            placements = [(place, name) for place, name in votes.placements()]
            colors = {place: counts.most_common(1)[0][0] for place, counts in color_votes.items()}
            structured = local_race_teams(placements, colors, teams_setting)
            self._store_local_keyed_race_results(race_index, match_seq, match_dir, structured, placements)
            logger.info("Race %d: local model read %d placements", race_num, len(placements))
            return
        request_race_results(
            frames, race_num,
            self._make_results_callback(race_index, match_seq, match_dir),
            log_dir=log_dir, teams_setting=teams_setting,
        )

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
            if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
                colors[place] = ranked[0][0]
        structured = local_race_teams(placements, colors, teams_setting)
        return (structured, placements) if structured is not None else None

    def _read_keyed_dark_race_results_model(
        self, frames: list[np.ndarray], pre_frames: list[np.ndarray],
        race_index: int, match_seq: int, match_dir: Path | None,
        log_dir: Path | None, roster: list[str],
    ) -> None:
        """Read a scrolling 24p no-team board, including its leading tail."""
        race_num = race_index + 1
        reader = self._dark_race_result_model
        try:
            assert reader is not None
            votes = PlacementConsensus(roster)
            stride = max(1, (len(frames) + 11) // 12)
            selected = list(pre_frames) + frames[::stride]
            if frames and selected[-1] is not frames[-1]:
                selected.append(frames[-1])
            resolved = None
            with self._dark_race_result_model_lock:
                candidates = []
                for frame_id, frame in enumerate(selected):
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
                if set(range(1, 25)) <= covered:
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
                        votes.add(reader.read(frame, grid), frame_id=frame_id)
                        resolved = self._resolve_keyed_dark_race_votes(votes, roster)
                        if resolved is not None:
                            break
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
                )
                logger.info("Race %d: trained model resolved all 24 placements", race_num)
                return
            logger.info("Race %d: trained 24p result incomplete; using Gemini", race_num)
        except Exception:
            logger.exception("Race %d: trained 24p result failed; using Gemini", race_num)
        request_race_results(
            frames, race_num,
            self._make_results_callback(race_index, match_seq, match_dir),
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
        structured: dict | None, placements: list[tuple[int, str]],
    ) -> None:
        with self._races_lock:
            if match_seq != self._match_seq:
                self._apply_stale_results(match_dir, race_index, structured, placements)
                return
            if not 0 <= race_index < len(self._races):
                logger.warning("Local results callback: race index %d out of range", race_index)
                return
            old = self._races[race_index]
            self._races[race_index] = dataclasses.replace(
                old, placements=tuple(placements), local_results=structured,
            )
            self._save_match_record()
            self._notify_race_results(race_index)

    def _make_results_callback(
        self,
        race_index: int,
        match_seq: int,
        match_dir: Path | None,
    ):
        """Return a callback that stores Gemini race results into the
        correct ``RaceInfo``, or routes them to disk if the match is stale.

        Runs on a background thread."""
        def _on_results(parsed: dict | None, placements: list[tuple[int, str]]) -> None:
            with self._races_lock:
                if match_seq != self._match_seq:
                    self._apply_stale_results(
                        match_dir, race_index, parsed, placements,
                    )
                    return
                if race_index < 0 or race_index >= len(self._races):
                    logger.warning(
                        "Gemini results callback: race index %d out of range "
                        "(have %d races)", race_index, len(self._races),
                    )
                    return
                old = self._races[race_index]
                self._races[race_index] = dataclasses.replace(
                    old,
                    placements=tuple(placements),
                    gemini_results=parsed,
                )
                if placements:
                    logger.info("Race %d results set (%d placements, track: %s)",
                                race_index + 1, len(placements), old.track_name)
                    for p, name in placements:
                        logger.info("  %2d. %s", p, name)
                else:
                    logger.warning("Race %d: Gemini returned no placements", race_index + 1)
                self._save_match_record()
                self._notify_race_results(race_index)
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
            png = generate_table(record)
            (match_dir / TABLE_FILE).write_bytes(png)
        except Exception:
            logger.exception("Failed to generate match table for %s", match_dir.name)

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
        return MatchRecord(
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
            target.mode = mode
            target.teams = teams
            target.placements = places
        elif placements:
            target.placements = [
                PlayerPlacement(place=int(p), name=str(n)) for p, n in placements
            ]
        else:
            return  # nothing to write
        assert match_dir is not None
        self._save_stale_record(match_dir, record)
        logger.info(
            "Stale match %s: race %d results set (%d placements)",
            match_dir.name, race_index + 1, len(target.placements),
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
            self._match_dir = _MATCHES_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
            self._match_dir.mkdir(parents=True, exist_ok=True)
        race_dir = self._match_dir / f"race_{race_num:02d}"
        race_dir.mkdir(exist_ok=True)
        return race_dir

    def _debug_placements_dir(self, race_num: int) -> Path:
        d = self._race_dir(race_num) / "debug_placements"
        d.mkdir(exist_ok=True)
        return d

    def _dump_pre_placement_buffer(self) -> None:
        """Write the rolling pre-placement frame buffer to
        ``<race_dir>/debug_placements/pre_NN.png``. Called when the first
        placement frame arrives in debug mode."""
        if not self._pre_results_buffer:
            return
        race_num = len(self._races)
        out_dir = self._debug_placements_dir(race_num)
        for i, buf in enumerate(self._pre_results_buffer, 1):
            cv2.imwrite(str(out_dir / f"pre_{i:02d}.png"), buf)
        logger.info(
            "Debug: saved %d pre-placement frames for race %d",
            len(self._pre_results_buffer), race_num,
        )
        self._pre_results_buffer.clear()

    def _save_post_placement_frame(self, frame: np.ndarray, n: int) -> None:
        race_num = len(self._races)
        out_dir = self._debug_placements_dir(race_num)
        cv2.imwrite(str(out_dir / f"post_{n:02d}.png"), frame)
        logger.debug(
            "Debug: saved post-placement frame %d for race %d", n, race_num,
        )

    def _save_race_frame(self, frame: np.ndarray, race_num: int, label: str) -> None:
        race_dir = self._race_dir(race_num)
        safe = re.sub(r"[^\w\-]", "_", label)
        path = race_dir / f"{safe}.png"
        cv2.imwrite(str(path), frame)
        logger.debug("Saved debug frame: %s", path)

    def _debug_votes_dir(self, race_num: int) -> Path:
        d = self._race_dir(race_num) / "debug_votes"
        d.mkdir(exist_ok=True)
        return d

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
        if not self._pre_track_buffer:
            return
        out_dir = self._debug_votes_dir(race_num)
        now = time.monotonic()
        for i, (ts, vote_frame) in enumerate(self._pre_track_buffer, start=1):
            path = out_dir / f"vote_{i:02d}.png"
            cv2.imwrite(str(path), vote_frame)
            logger.debug(
                "Debug: saved votes frame %d (%.2fs before track detection): %s",
                i, now - ts, path,
            )

    def _save_frame(self, frame: np.ndarray, label: str) -> None:
        if self._match_dir is None:
            self._match_dir = _MATCHES_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
            self._match_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w\-]", "_", label)
        path = self._match_dir / f"{safe}.png"
        cv2.imwrite(str(path), frame)
        logger.debug("Saved debug frame: %s", path)

    # -- discord webhook notifications ------------------------------------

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

        threading.Thread(target=_post, daemon=True).start()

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
        race = record.races[race_index]
        settings = record.settings

        scores = race_team_scores(race, settings)
        if scores is None or len(scores) < 2:
            return  # not team mode or couldn't score

        ranked = sorted(scores, key=lambda kv: kv[1], reverse=True)
        winner_name, winner_pts = ranked[0]
        runner_pts = ranked[1][1]
        delta = winner_pts - runner_pts
        total_races = settings.race_count
        race_number = race.race_number
        track = race.track_name or "Unknown track"
        match_id = self.current_match_id or ""

        if delta > 0:
            winner_line = f"🏆 {winner_name}  +{delta} ({winner_pts} pts)"
            title = f"🏁 Race {race_number} / {total_races} — {track}"
        else:
            winner_line = f"🤝 Tied at {winner_pts} pts"
            title = f"🏁 Race {race_number} / {total_races} — {track} (tie)"

        team_fields = _build_team_placement_fields(race, ranked)

        unix_ts = int(time.time())
        embed: dict = {
            "title": title,
            "color": 0x3498DB,
            "fields": [
                {"name": "Winner", "value": winner_line, "inline": False},
                *team_fields,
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
            ok, msg = send_message(
                url, embeds=[embed], username="MKWorld Tracker", files=files,
            )
            if ok:
                logger.info(
                    "Discord webhook: race %d results delivered (%s)",
                    race_number, winner_name,
                )
            else:
                logger.warning(
                    "Discord webhook: race-results post failed: %s", msg,
                )

        threading.Thread(target=_post, daemon=True).start()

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
            record = self._build_match_record()
        except Exception:
            logger.exception("webhook: failed to build match record for match-end embed")
            return
        if record.final_standings is None:
            return

        match_id = self.current_match_id or ""
        completed_races = len(self._races)
        total_races = (
            self._match_settings.race_count if self._match_settings else completed_races
        )
        winner_line = _format_winner_line(record.final_standings)

        def _post() -> None:
            try:
                png = generate_table(record)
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

        threading.Thread(target=_post, daemon=True).start()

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
