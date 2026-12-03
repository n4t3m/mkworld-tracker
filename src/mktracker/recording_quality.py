"""Explain which saved race results still lack evidence for a shareable table."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from mktracker.detection.name_consensus import name_key
from mktracker.player_placements import PlayerCorrection, placement_players, video_placement_races
from mktracker.recording_score import score_recording
from mktracker.team_scoring import TEAM_COLOR_ORDER, points_for_place, team_format_from_colors
from mktracker.video_timeline import VideoTimeline


@dataclass(frozen=True)
class RaceQuality:
    number: int
    course: str
    seconds: float
    board: str
    teams: str
    identities: str
    missing_ranks: tuple[int, ...] = ()
    unresolved_ranks: tuple[int, ...] = ()
    missing_colors: tuple[int, ...] = ()
    expected: int | None = None
    format_issue: bool = False
    board_issue: bool = False
    team_issue: bool = False
    attempted: bool = False

    @property
    def ready(self) -> bool:
        return not (self.board_issue or self.team_issue or self.format_issue or self.unresolved_ranks)

    @property
    def retry_key(self) -> str:
        # Bump the version when the recovery rules or sampling change.
        return str((1, self.expected, self.board_issue, self.missing_ranks, self.unresolved_ranks,
                    self.team_issue, self.missing_colors, self.format_issue))


@dataclass(frozen=True)
class RecordingQuality:
    races: tuple[RaceQuality, ...]
    complete: bool
    format_conflict: bool = False
    corrections_unreadable: bool = False
    count_note: str = ""
    score_note: str = ""
    final_check_pending: bool = False
    final_unverified: bool = False
    score_seconds: float | None = None
    verified_final: bool = False
    points_note: str = ""
    points_incomplete: bool = False
    points_recovered: bool = False

    @property
    def status(self) -> str:
        if not self.complete:
            return "Analysis incomplete" if self.races else "Not analyzed"
        if not self.races:
            return "No races detected"
        if self.format_conflict:
            return "Mixed race formats"
        if self.corrections_unreadable:
            return "Name corrections unreadable"
        if self.points_recovered:
            return "All points accounted for"
        if self.points_incomplete:
            return "Race points incomplete"
        if self.verified_final:
            return "Final standings verified"
        if self.count_note:
            return "Race count differs"
        if self.score_note:
            return "Final score differs"
        count = sum(not race.ready for race in self.races)
        if count:
            return f"{count} to check"
        if self.final_check_pending:
            return "Final check pending"
        return "Game final unavailable" if self.final_unverified else "Ready to share"


def _identity_confirmed(name: str, evidence: dict, observed_races: int) -> bool:
    if evidence.get("status") == "conflict":
        return False
    if evidence.get("status") == "confirmed":
        return True
    if evidence.get("session_match"):
        return True
    if (evidence.get("frames", 0) >= 3 and evidence.get("agreement", 0) >= .70
            and evidence.get("spelling_agreement", 0) >= .85 and not evidence.get("glyph_review")):
        # A substitute may only appear on one board. Repeated, clear reads
        # of that row can establish the name even without a preview match.
        return True
    if observed_races >= 3 and evidence.get("frames", 0) >= 1:
        # Repeated scoreboard and preview evidence can corroborate a board
        # whose alternate spelling was flagged by per-frame OCR.
        return True
    return (evidence.get("frames", 0) >= 2
            and evidence.get("agreement", 0) >= .65
            and evidence.get("spelling_agreement", 0) >= .6
            and not evidence.get("glyph_review")
            and bool(evidence.get("preview_match"))
            and name_key(name) == name_key(evidence["preview_match"]))


def recording_quality(
    timeline: VideoTimeline, corrections: dict[str, PlayerCorrection], *, corrections_unreadable: bool = False,
) -> RecordingQuality:
    races = video_placement_races(timeline)
    players = placement_players(races, corrections)
    identity_at = {(number, row.rank): player for player in players for number, row in player.results.items()}
    player_keys = {board.number: {identity_at[cell].identity for row in board.placements
                                 if (cell := (board.number, row.rank)) in identity_at}
                   for board in races}
    board_formats = {}
    for board in races:
        colors = dict(board.team_colors)
        if board.complete and set(colors) == {row.rank for row in board.placements}:
            if mode := team_format_from_colors(set(colors.values())):
                board_formats[board.number] = mode
    formats = set(board_formats.values())
    if timeline.rules_teams in TEAM_COLOR_ORDER:
        formats.add(timeline.rules_teams)
    reports = []
    for board, race in zip(races, timeline.races):
        ranks = {row.rank for row in board.placements}
        missing_ranks = tuple(sorted(set(range(1, (board.expected or 0) + 1)) - ranks))
        board_issue = not board.complete
        if not ranks:
            board_label = "No board read"
        elif board.expected is None:
            board_label = f"{len(ranks)} read · room size unknown"
        else:
            board_label = f"{len(ranks)}/{board.expected}" + (" · check ranks" if board_issue else " complete")

        mapped_format = board_formats.get(board.number)
        peer_formats = {mode for number, mode in board_formats.items()
                        if len(player_keys[board.number] & player_keys[number]) >= 6}
        expected_format = next(iter(peer_formats)) if len(peer_formats) == 1 else timeline.rules_teams
        colors = dict(board.team_colors)
        team_issue = format_issue = False
        missing_colors = ()
        if mapped_format:
            team_label = mapped_format
        elif race.result_format == "team" or colors or expected_format in TEAM_COLOR_ORDER:
            expected_ranks = set(range(1, board.expected + 1)) if board.expected else ranks
            compatible = TEAM_COLOR_ORDER.get(expected_format, ("red", "blue", "yellow", "green"))
            missing_colors = tuple(sorted(rank for rank in expected_ranks if colors.get(rank) not in compatible))
            team_issue = True
            team_label = (f"{len(expected_ranks) - len(missing_colors)}/{len(expected_ranks)} colors"
                          if missing_colors else "Team assignments unclear")
        elif race.result_format == "individual" or timeline.rules_teams == "No Teams":
            team_label = "Individual"
        else:
            format_issue = bool(ranks)
            team_label = "Format unclear" if ranks else "—"

        unresolved = []
        for row in board.placements:
            player = identity_at.get((board.number, row.rank))
            evidence = race.placement_evidence.get(str(row.rank), {})
            if (player is None or player.uncertain or
                    (player.identity not in corrections and
                     not _identity_confirmed(row.name, evidence, len(player.results)))):
                unresolved.append(row.rank)
        if not ranks:
            identity_label = "—"
        elif unresolved:
            identity_label = f"{len(unresolved)} to check"
        else:
            identity_label = "Corroborated"
        report = RaceQuality(
            board.number, race.track, race.results if race.results is not None else
            race.finish if race.finish is not None else race.start,
            board_label, team_label, identity_label, missing_ranks, tuple(unresolved), missing_colors,
            board.expected, format_issue, board_issue, team_issue,
        )
        if not report.ready and race.result_retry == report.retry_key:
            report = replace(report, attempted=True)
        reports.append(report)
    if any(race.result_format == "individual" for index, race in enumerate(timeline.races, 1)
           if index not in board_formats) or timeline.rules_teams == "No Teams":
        formats.add("Individual")
    count_note = score_note = ""
    expected_count = timeline.rules_race_count
    if expected_count is not None and expected_count != len(races):
        count_note = f"Game rules show {expected_count} races; {len(races)} were detected."
    game_totals = timeline.final_team_totals
    if timeline.final_card is not None and timeline.final_card.standings.teams:
        game_totals = {team.color: team.points for team in timeline.final_card.standings.teams}
    if game_totals and len(formats) == 1:
        totals = Counter()
        for board in races:
            if board.number in board_formats:
                for rank, color in board.team_colors:
                    totals[color] += points_for_place(rank, board.expected)
        if totals != game_totals:
            obtained = sum(totals.values())
            official = sum(game_totals.values())
            game_scores = ", ".join(f"{color.title()} {points}" for color, points in game_totals.items())
            scored = ", ".join(f"{color.title()} {totals[color]}" for color in game_totals)
            label = ("Last game score panel" if timeline.final_card is None
                     and timeline.final_result_source == "score panel" else "Game final")
            score_note = f"{label}: {game_scores}. From recorded race boards: {scored}."
            if official > obtained and all(board.number in board_formats for board in races):
                count_note = count_note or f"The game shows {official - obtained} more points than the detected races."
    score = score_recording(timeline, corrections) if timeline.complete else None
    points_note = ""
    if score:
        points_note = f"{score.points} of {score.expected_points} race points accounted for."
        if score.recovered_points:
            points_note += f" {score.recovered_points} came from verified scoreboard totals."
    return RecordingQuality(tuple(reports), timeline.complete, len(formats) > 1,
                            corrections_unreadable, count_note, score_note,
                            bool(board_formats and not timeline.results_check_key),
                            bool(board_formats and not timeline.final_team_totals
                                 and timeline.rules_race_count is None),
                            timeline.final_card.seconds if timeline.final_card is not None else timeline.final_result_at,
                            timeline.final_card is not None, points_note,
                            bool(score and score.points != score.expected_points),
                            bool(score and score.recovered_points))
