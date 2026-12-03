"""Account for the race-point budget independently of the game's final card."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from mktracker.match_record import FinalStandings
from mktracker.player_placements import PlacementRace, PlayerCorrection, _key, placement_players, video_placement_races
from mktracker.results_table import corrected_video_final, normalize_short_race, recording_standings, standings_with_departures
from mktracker.team_scoring import TEAM_COLOR_ORDER, points_for_place, team_format_from_colors
from mktracker.video_timeline import VideoTimeline


@dataclass(frozen=True)
class RecordingScore:
    recorded: FinalStandings
    standings: FinalStandings
    expected_points: int
    recorded_points: int
    recovered_points: int
    complete_boards: int
    expected_races: int
    normalized_short_board: bool = False

    @property
    def points(self) -> int:
        return self.recorded_points + self.recovered_points


def score_total(standings: FinalStandings) -> int:
    return sum(row.score or 0 for row in standings.players)


def recording_score_target(timeline: VideoTimeline, races: list[PlacementRace]) -> tuple[int, int] | None:
    sizes = {race.expected for race in races if race.expected}
    if len(sizes) != 1:
        return None
    room, = sizes
    if room not in (12, 24):
        return None
    expected = timeline.rules_race_count
    if expected is None:
        points = sum(points_for_place(rank, room) for rank in range(1, room + 1))
        reported = (score_total(timeline.final_card.standings) if timeline.final_card
                    else sum(timeline.final_team_totals.values()) if timeline.final_result_source else 0)
        if len(races) == 12 or reported == 12 * points:
            expected = 12
    if expected and 0 < len(races) <= expected:
        return room, expected
    return None


def _player_key(name: str) -> str:
    return _key(name).replace(" ", "")


def _points_by_player(standings: FinalStandings) -> dict[str, int] | None:
    rows = {_player_key(row.name): row.score for row in standings.players}
    if len(rows) != len(standings.players) or "" in rows or any(
        points is None or points < 0 for points in rows.values()
    ):
        return None
    return rows


def accounts_for_missing_points(
    races: list[PlacementRace], recorded: FinalStandings, official: FinalStandings, room: int, count: int,
    corrections: dict[str, PlayerCorrection] | None = None,
) -> bool:
    """Require a full, stable final roster and check every missing score against the rules."""
    awards = [points_for_place(rank, room) for rank in range(1, room + 1)]
    expected = count * sum(awards)
    if (len(races) > count or score_total(official) != expected or score_total(recorded) >= expected
            or len(official.players) != room):
        return False
    before, after = _points_by_player(recorded), _points_by_player(official)
    if before is None or after is None or not before.keys() <= after.keys():
        return False
    residuals = {key: points - before.get(key, 0) for key, points in after.items()}
    if official.teams:
        # Team changes, or contradictory colors on credited rows, make the
        # cumulative score unsafe as evidence for the missing awards.
        final_colors = {_player_key(row.name): team.color for team in official.teams for row in team.players}
        if len(final_colors) != room:
            return False
        colors = {race.number: dict(race.team_colors) for race in races}
    elif recorded.teams:
        return False
    players = placement_players(races, corrections or {})
    counts = {}
    for player in players:
        if not player.results:
            continue
        key = _player_key(player.name)
        if player.uncertain or key not in after or key in counts:
            return False
        if official.teams and any(
            (color := colors[number].get(row.rank)) is not None and color != final_colors[key]
            for number, row in player.results.items()
        ):
            return False
        counts[key] = len(player.results)

    possible = {0}
    for missing in range(count + 1):
        if any(points not in possible for key, points in residuals.items()
               if count - counts.get(key, 0) == missing):
            return False
        possible = {past + award for past in possible for award in awards}

    missing_boards = [race for race in races if not race.complete] + [None] * (count - len(races))
    if len(missing_boards) == 1:
        board = missing_boards[0]
        seen = {row.rank for row in board.placements} if board else set()
        unused = Counter(award for rank, award in enumerate(awards, 1) if rank not in seen)
        if unused != Counter(points for points in residuals.values() if points):
            return False
    return True


def _corroborated_team_colors(
    boards: list[PlacementRace], corrections: dict[str, PlayerCorrection], rule: str | None,
) -> list[PlacementRace]:
    if not rule or rule not in TEAM_COLOR_ORDER:
        return boards
    colors = {board.number: dict(board.team_colors) for board in boards}
    original = {number: assignments.copy() for number, assignments in colors.items()}
    for player in placement_players(boards, corrections):
        if player.uncertain:
            continue
        seen = Counter(original[number][row.rank] for number, row in player.results.items()
                       if row.rank in original[number])
        if len(seen) != 1:
            continue
        color, reads = seen.most_common(1)[0]
        if reads >= 2 and color in TEAM_COLOR_ORDER[rule]:
            for number, row in player.results.items():
                colors[number].setdefault(row.rank, color)
    return [replace(board, team_colors=tuple(sorted(colors[board.number].items()))) for board in boards]


def _recover_with_departures(
    boards: list[PlacementRace], recorded: FinalStandings, official: FinalStandings, room: int, count: int,
    corrections: dict[str, PlayerCorrection],
) -> FinalStandings | None:
    # A verified final can omit points already evidenced on earlier boards.
    # For a single partial board, require every remaining award to reconcile
    # exactly. Neighbors independently establish who was in that race.
    gaps = [board for board in boards if not board.complete]
    if (len(boards) != count or len(gaps) != 1 or not gaps[0].placements
            or not 1 < gaps[0].number < count or len(official.players) != room):
        return None
    before, after = _points_by_player(recorded), _points_by_player(official)
    if before is None or after is None or not after.keys() < before.keys():
        return None
    gap = gaps[0]
    awards = Counter(points_for_place(rank, room) for rank in range(1, room + 1)
                     if rank not in {row.rank for row in gap.placements})
    deltas = {key: points - before[key] for key, points in after.items()}
    if any(points < 0 for points in deltas.values()) or awards != Counter(points for points in deltas.values() if points):
        return None
    missing_players = {key for key, points in deltas.items() if points}
    neighbors = {gap.number - 1, gap.number + 1}
    candidates = set()
    for player in placement_players(boards, corrections):
        key = _player_key(player.name)
        if key in missing_players and not player.uncertain and neighbors <= player.results.keys():
            if gap.number not in player.results:
                candidates.add(key)
    if candidates != missing_players:
        return None

    departed = before.keys() - after.keys()
    if official.teams and recorded.teams:
        colors = {_player_key(row.name): team.color for team in official.teams for row in team.players}
        recorded_colors = {_player_key(row.name): team.color for team in recorded.teams for row in team.players}
        if len(colors) != room or len(recorded_colors) != len(before) or any(
            color != recorded_colors.get(key) for key, color in colors.items()
        ):
            return None
        if set(recorded_colors.values()) != set(colors.values()):
            return None
        rows = [(team.color, row.name, row.score) for team in recorded.teams for row in team.players
                if _player_key(row.name) in departed]
    elif not official.teams and not recorded.teams:
        rows = [(None, row.name, row.score) for row in recorded.players if _player_key(row.name) in departed]
    else:
        return None
    return standings_with_departures(official, rows)


def score_recording(timeline: VideoTimeline, corrections: dict[str, PlayerCorrection]) -> RecordingScore | None:
    races = video_placement_races(timeline)
    target = recording_score_target(timeline, races)
    if target is None:
        return None
    room, count = target
    boards = [replace(board, expected=room, placements=board.placements if race.results is not None else ())
              for board, race in zip(races, timeline.races)]
    rule = timeline.rules_teams
    if rule is None and timeline.final_card and timeline.final_card.standings.teams:
        rule = timeline.final_card.standings.mode.replace("_", " ").title()
    if rule is None and not any(race.result_format == "individual" for race in timeline.races):
        observed = {team_format_from_colors(set(dict(board.team_colors).values()))
                    for board in boards if board.complete and len(board.team_colors) == room}
        observed.discard(None)
        if len(observed) == 1:
            rule, = observed
    scored_boards = _corroborated_team_colors(boards, corrections, rule)
    recorded, _ = recording_standings(scored_boards, corrections, include_partial=True, expected_rule=rule)
    expected = count * sum(points_for_place(rank, room) for rank in range(1, room + 1))
    recorded_points = score_total(recorded)
    standings = recorded
    normalized_short_board = False
    if timeline.final_card:
        official = corrected_video_final(timeline.final_card.standings, boards, corrections)
        normalized = normalize_short_race(scored_boards, official, count, corrections) if room == 12 else None
        if normalized is not None:
            standings = normalized
            normalized_short_board = True
        elif accounts_for_missing_points(boards, recorded, official, room, count, corrections):
            standings = official
        elif recorded_points < expected:
            recovered = _recover_with_departures(scored_boards, recorded, official, room, count, corrections)
            if recovered is not None and score_total(recovered) == expected:
                standings = recovered
    return RecordingScore(recorded, standings, expected, recorded_points, score_total(standings) - recorded_points,
                          sum(board.complete for board in boards) + normalized_short_board,
                          count, normalized_short_board)
