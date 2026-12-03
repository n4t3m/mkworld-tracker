"""Apply placement identities to tables without changing source observations."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import logging
from pathlib import Path

from mktracker.live_score_evidence import corroborate_live_boards, live_score_evidence
from mktracker.match_record import FinalStandings, MatchRecord, PlayerPlacement, TeamGroup
from mktracker.player_placements import (
    PLAYER_CORRECTIONS_FILE, PlacementPlayer, PlacementRace, PlayerCorrection, _key, live_placement_races,
    load_player_corrections, placement_players,
)
from mktracker.team_scoring import (
    MK_POINTS_11P, MK_POINTS_12P, TEAM_COLOR_ORDER, infer_team_tag, match_team_scores,
    name_without_team_tag, points_for_place, race_for_scoring, team_format_from_colors,
)
from mktracker.team_tags import TeamColors, load_team_tags

logger = logging.getLogger(__name__)


def match_team_tags(record: MatchRecord, match_dir: Path | None) -> dict[str, str]:
    if match_dir is not None and record.settings.teams in TEAM_COLOR_ORDER:
        try:
            return load_team_tags(match_dir, record.settings.teams)
        except (OSError, ValueError):
            logger.warning("Could not load saved team tags", exc_info=True)
    return {}


@dataclass
class LiveMatchPlacements:
    races: list[PlacementRace]
    players: list[PlacementPlayer]
    scoring_sizes: dict[int, int]
    team_scores: list[tuple[str, int]]


def live_match_placements(
    record: MatchRecord, corrections: dict[str, PlayerCorrection], *,
    counted: set[int] | None = None, team_tags: dict[str, str] | None = None,
) -> LiveMatchPlacements:
    """Build the live placement matrix using the same race awards as Discord."""
    projected = replace(record, races=[race_for_scoring(race, record.settings) for race in record.races])
    boards = live_placement_races(projected)
    team_scores = []
    if record.settings.teams in TEAM_COLOR_ORDER:
        if counted is None:
            team_scores, counted = match_team_scores(record, team_tags)
    else:
        counted = {board.number for board in boards if board.complete}
    scoring_sizes = {board.number: board.expected or len(board.placements)
                     for board in boards if board.number in counted}
    if record.settings.teams == "Two Teams":
        boards = corroborate_live_boards(boards, counted)
    players = placement_players(boards, corrections, results_first=True)
    return LiveMatchPlacements(boards, players, scoring_sizes, team_scores)


def race_player_names(
    record: MatchRecord, match_dir: Path | None, race_number: int, *, counted: set[int] | None = None,
) -> dict[int, str]:
    corrections = {}
    if match_dir is not None:
        try:
            corrections = load_player_corrections(match_dir / PLAYER_CORRECTIONS_FILE)
        except (OSError, ValueError):
            logger.warning("Could not load saved race player corrections", exc_info=True)
    return {row.rank: player.name
            for player in live_match_placements(record, corrections, counted=counted).players
            if (row := player.results.get(race_number))}


def corrected_match_record(
    record: MatchRecord, match_dir: Path | None, *, team_tags: dict[str, str] | None = None,
) -> MatchRecord:
    """Apply saved player and team labels to the final presentation."""
    updated = _corrected_final_names(record, match_dir)
    if not updated.final_standings or not updated.final_standings.teams:
        return updated
    tags = match_team_tags(record, match_dir) if team_tags is None else team_tags
    if not tags:
        return updated
    identities = TeamColors(record)
    original = record.final_standings
    colors = [identities.group_color(team) for team in original.teams]
    counts = Counter(colors)
    teams = []
    for team, color in zip(updated.final_standings.teams, colors):
        tag = tags.get(color) if counts[color] == 1 else None
        if tag:
            players = [replace(player, name=name_without_team_tag(player.name, team.tag))
                       for player in team.players]
            team = replace(team, name=tag, tag=tag, players=players, color=color)
        teams.append(team)
    return replace(updated, final_standings=replace(updated.final_standings, teams=teams))


def final_team_scores(record: MatchRecord) -> list[tuple[str, int]]:
    colors = TEAM_COLOR_ORDER.get(record.settings.teams)
    standings = record.final_standings
    if not colors or not standings or not standings.teams or len(standings.teams) != len(colors):
        return []
    ranked = [(team.tag or team.name or f"Team {i}", team.points)
              for i, team in enumerate(standings.teams, 1) if team.points is not None]
    return sorted(ranked, key=lambda row: -row[1]) if len(ranked) == len(colors) else []


def _corrected_final_names(record: MatchRecord, match_dir: Path | None) -> MatchRecord:
    standings = record.final_standings
    if standings is None or match_dir is None:
        return record
    try:
        corrections = load_player_corrections(match_dir / PLAYER_CORRECTIONS_FILE)
    except (OSError, ValueError):
        logger.warning("Could not load saved match player corrections", exc_info=True)
        return record
    if not corrections:
        return record

    owners = defaultdict(set)
    for identity, correction in corrections.items():
        for alias in correction.aliases:
            owners[alias.replace(" ", "")].add(identity)
    for player in live_match_placements(record, corrections).players:
        # Use the cross-race link when a recorded spelling was assigned to
        # this identity, including a corroborated OCR variant of an alias.
        for name in player.aliases | {row.name for row in player.results.values()}:
            owners[_key(name).replace(" ", "")].add(player.identity)

    def lookup(name: str, tags: tuple[str, ...] = ()) -> str | None:
        compact = _key(name).replace(" ", "")
        tagged = set().union(*(owners.get(_key(tag).replace(" ", "") + compact, set()) for tag in tags))
        identities = tagged or owners.get(compact, set())
        if len(identities) == 1:
            return next(iter(identities))
        return None

    teams = standings.teams
    tagged_rows = [(row, tuple(tag for tag in (team.tag, team.name) if tag))
                   for team in teams or [] for row in team.players]
    rows = tagged_rows or [(row, ()) for row in standings.players]
    proposed = [lookup(row.name, tags) for row, tags in rows]
    counts = Counter(proposed)
    names = [corrections[identity].name if identity in corrections and counts[identity] == 1 else None
             for identity in proposed]
    if not any(names):
        return record

    def rename(row: PlayerPlacement, name: str | None) -> PlayerPlacement:
        return replace(row, name=name) if name and row.name != name else row

    if tagged_rows:
        team_names = iter(names)
        updated_teams = [replace(team, players=[rename(row, next(team_names)) for row in team.players])
                         for team in teams]
        mirrors = defaultdict(list)
        for (row, tags), name in zip(rows, names):
            spellings = {_key(spelling).replace(" ", "") for spelling in
                         (row.name, *(f"{tag} {row.name}" for tag in tags))}
            for spelling in spellings:
                mirrors[row.place, row.score, spelling].append(name)

        def flat_name(row: PlayerPlacement) -> str | None:
            matches = mirrors.get((row.place, row.score, _key(row.name).replace(" ", "")), [])
            return matches[0] if len(matches) == 1 else None

        updated_players = [rename(row, flat_name(row)) for row in standings.players]
    else:
        updated_teams = teams
        updated_players = [rename(row, name) for row, name in zip(standings.players, names)]
    updated = replace(standings, players=updated_players, teams=updated_teams)
    return replace(record, final_standings=updated) if updated != standings else record


def recording_standings(
    races: list[PlacementRace], corrections: dict[str, PlayerCorrection],
    *, include_partial: bool = False, expected_rule: str | None = None,
) -> tuple[FinalStandings, int]:
    """Score complete boards using their observed room format."""
    sizes = {race.number: race.expected for race in races if race.complete}
    eligible = races
    if include_partial:
        eligible = []
        for race in races:
            if race.expected not in (12, 24):
                continue
            counts = Counter(row.rank for row in race.placements)
            rows = tuple(row for row in race.placements
                         if 1 <= row.rank <= race.expected and counts[row.rank] == 1 and _key(row.name))
            eligible.append(replace(race, placements=rows))
        sizes = {race.number: race.expected for race in eligible if race.placements}
    players = placement_players(eligible, corrections)
    team_boards = {}
    rules = set()
    for race in eligible:
        colors = dict(race.team_colors)
        if race.number not in sizes or set(colors) != {row.rank for row in race.placements}:
            continue
        if include_partial and not race.complete:
            continue
        if rule := team_format_from_colors(set(colors.values())):
            rules.add(rule)
            team_boards[race.number] = colors
    if include_partial:
        if expected_rule in TEAM_COLOR_ORDER:
            rules.add(expected_rule)
        if len(rules) == 1:
            rule, = rules
            allowed = set(TEAM_COLOR_ORDER[rule])
            for race in eligible:
                colors = dict(race.team_colors)
                if race.number in sizes and all(colors.get(row.rank) in allowed for row in race.placements):
                    team_boards[race.number] = colors
    if len(rules) == 1 and (not include_partial or team_boards.keys() == sizes.keys()):
        rule, = rules
        team_points = {color: [] for color in TEAM_COLOR_ORDER[rule]}
        team_names = {color: [] for color in team_points}
        for player in players:
            points = Counter()
            observed_names = defaultdict(Counter)
            for number, row in player.results.items():
                if number in team_boards:
                    color = team_boards[number][row.rank]
                    points[color] += points_for_place(row.rank, sizes[number])
                    observed_names[color][row.name] += 1
            for color, score in points.items():
                team_points[color].append((color, player.name, score))
                observed = observed_names[color].most_common(1)[0][0]
                team_names[color].append((player.name, observed))
        totals = {color: sum(score for _, _, score in rows) for color, rows in team_points.items()}
        highest = max(totals.values())
        ranked = _ranked_placements(row for rows in team_points.values() for row in rows)
        tags = {color: infer_team_tag(names) for color, names in team_names.items()}
        tag_counts = Counter(tag.casefold() for tag in tags.values() if tag is not None)
        groups = [TeamGroup(color.title(), totals[color], totals[color] == highest,
                            [row for team, row in ranked if team == color],
                            tag=tag if tag and tag_counts[tag.casefold()] == 1 else None, color=color)
                  for color, tag in tags.items()]
        return FinalStandings(rule.lower().replace(" ", "_"), [row for _, row in ranked], groups), len(team_boards)

    totals = []
    for player in players:
        if points := player.scored_points(sizes):
            totals.append((None, player.name, sum(points)))
    ranked = _ranked_placements(totals)
    return FinalStandings(mode="no_teams", players=[row for _, row in ranked]), len(sizes)


def _ranked_placements(totals):
    first_place = {}
    return [(color, PlayerPlacement(first_place.setdefault(score, number), name, score))
            for number, (color, name, score) in enumerate(sorted(totals, key=lambda entry: -entry[2]), 1)]


def normalize_short_race(
    races: list[PlacementRace], official: FinalStandings, expected_races: int,
    corrections: dict[str, PlayerCorrection],
) -> FinalStandings | None:
    """Rescore a verified 11-player board in a full 12-player set."""
    if (len(races) != expected_races or len(official.players) != 12
            or {race.number for race in races} != set(range(1, expected_races + 1))
            or any(race.expected != 12 for race in races)):
        return None
    gaps = [race for race in races if not race.complete]
    if len(gaps) != 1:
        return None
    short, = gaps
    if (not 1 < short.number < expected_races
            or sorted(row.rank for row in short.placements) != list(range(1, 12))):
        return None

    def key(name: str) -> str:
        return _key(name).replace(" ", "")

    owners = defaultdict(set)
    positions = {}
    players = [player for player in placement_players(races, corrections) if player.results]
    if len(players) != 12 or any(player.uncertain for player in players):
        return None
    for player in players:
        for name in {player.name, *player.aliases, *(row.name for row in player.results.values())}:
            owners[key(name)].add(player.identity)
        for number, row in player.results.items():
            positions.setdefault((number, row.rank), set()).add(player.identity)

    def identify(name: str) -> str | None:
        matches = owners.get(key(name), ())
        return next(iter(matches)) if len(matches) == 1 else None

    final_players = {identify(row.name): row for row in official.players}
    if None in final_players or len(final_players) != 12 or any(
        row.score is None or row.score < 0 for row in final_players.values()
    ):
        return None

    team_by_player = {}
    if official.teams:
        if (any(not team.color for team in official.teams)
                or len({team.color for team in official.teams}) != len(official.teams)):
            return None
        for team in official.teams:
            if any(row.score is None for row in team.players) or sum(row.score for row in team.players) != team.points:
                return None
            for row in team.players:
                identity = identify(row.name)
                if (identity not in final_players or identity in team_by_player
                        or row.score != final_players[identity].score):
                    return None
                team_by_player[identity] = team.color
        if team_by_player.keys() != final_players.keys():
            return None

    game = Counter()
    normalized = Counter()
    before_short = Counter()
    missing = None
    for race in sorted(races, key=lambda board: board.number):
        seen = set()
        colors = dict(race.team_colors)
        for row in race.placements:
            matches = positions.get((race.number, row.rank), ())
            if len(matches) != 1:
                return None
            identity = next(iter(matches))
            if identity not in final_players or identity in seen:
                return None
            if team_by_player and colors.get(row.rank) != team_by_player[identity]:
                return None
            seen.add(identity)
            award = MK_POINTS_12P[row.rank - 1]
            normalized[identity] += award
            game[identity] += MK_POINTS_11P[row.rank - 1] if race is short else award
            if race.number < short.number:
                before_short[identity] += award
        if race is short:
            missing, = final_players.keys() - seen
            normalized[missing] += MK_POINTS_12P[-1]

    # The game may reset the returning player's previous points. Verify the
    # actual 11-player award schedule independently against every final row.
    for identity, row in final_players.items():
        if row.score != game[identity] and (
            identity != missing or row.score != game[identity] - before_short[identity]
        ):
            return None
    totals = [(team_by_player.get(identity), player.name, normalized[identity])
              for identity, player in final_players.items()]
    ranked = _ranked_placements(totals)
    teams = None
    if official.teams:
        points = Counter()
        for color, _, score in totals:
            points[color] += score
        highest = max(points.values())
        teams = [replace(team, points=points[team.color], winner=points[team.color] == highest,
                         players=[row for color, row in ranked if color == team.color])
                 for team in official.teams]
    return replace(official, teams=teams, players=[row for _, row in ranked])


def match_table_record(
    record: MatchRecord, match_dir: Path | None, *, team_tags: dict[str, str] | None = None,
) -> MatchRecord:
    """Build a shareable table without changing the saved game standings."""
    if record.final_standings and any(len(race.placements) == 11 for race in record.races):
        try:
            corrections = load_player_corrections(match_dir / PLAYER_CORRECTIONS_FILE) if match_dir else {}
        except (OSError, ValueError):
            corrections = {}
        official = _corrected_final_names(record, match_dir).final_standings
        normalized = normalize_short_race(live_placement_races(record), official,
                                          record.settings.race_count, corrections)
        if normalized is None and (matched := live_score_evidence(record, corrections)):
            normalized = normalize_short_race(matched.boards, official, record.settings.race_count, {})
        if normalized:
            record = replace(record, final_standings=normalized)
    return corrected_match_record(record, match_dir, team_tags=team_tags)


def standings_with_departures(official: FinalStandings, departed: list[tuple[str | None, str, int]]) -> FinalStandings:
    """Re-rank verified scores and separately observed awards from departed players."""
    totals = ([(team.color, row.name, row.score) for team in official.teams for row in team.players]
              if official.teams else [(None, row.name, row.score) for row in official.players])
    ranked = _ranked_placements(totals + departed)
    teams = None
    if official.teams:
        points = Counter()
        for color, _, score in totals + departed:
            points[color] += score
        top = max(points.values())
        teams = [replace(team, points=points[team.color], winner=points[team.color] == top,
                         players=[row for color, row in ranked if color == team.color])
                 for team in official.teams]
    return replace(official, teams=teams, players=[row for _, row in ranked])


def corrected_video_final(
    standings: FinalStandings, races: list[PlacementRace], corrections: dict[str, PlayerCorrection],
) -> FinalStandings:
    """Project recording name edits onto a verified final card."""
    if not corrections:
        return standings
    aliases = defaultdict(set)
    labels = {}
    for player in placement_players(races, corrections):
        if player.uncertain:
            continue
        labels[player.identity] = player.name
        for alias in player.aliases | {row.name for row in player.results.values()}:
            aliases[_key(alias).replace(" ", "")].add(player.identity)

    def owner(row: PlayerPlacement) -> str | None:
        candidates = aliases.get(_key(row.name).replace(" ", ""), set())
        return next(iter(candidates)) if len(candidates) == 1 else None

    canonical_rows = (standings.players if not standings.teams else
                      [row for team in standings.teams for row in team.players])
    counts = Counter(owner(row) for row in canonical_rows)
    final_names = Counter(_key(row.name).replace(" ", "") for row in canonical_rows)

    def rename(row: PlayerPlacement) -> PlayerPlacement:
        identity = owner(row)
        if identity in corrections and counts[identity] == 1:
            replacement = labels[identity]
            key = _key(replacement).replace(" ", "")
            if key == _key(row.name).replace(" ", "") or key not in final_names:
                return replace(row, name=replacement)
        return row

    teams = [replace(team, players=[rename(row) for row in team.players])
             for team in standings.teams] if standings.teams is not None else None
    return replace(standings, players=[rename(row) for row in standings.players], teams=teams)


@dataclass(frozen=True)
class ScoreDifference:
    player: str
    color: str | None
    race_points: int | None
    final_points: int | None


def final_score_differences(race_table: FinalStandings, final: FinalStandings) -> list[ScoreDifference]:
    """Compare each player's points for each team, including absent rows."""
    compare_teams = bool(race_table.teams and final.teams)

    def scores(standings):
        rows = ([(team.color, row) for team in standings.teams for row in team.players]
                if standings.teams else [(None, row) for row in standings.players])
        grouped = {}
        for color, row in rows:
            if row.score is None:
                continue
            key = (_key(row.name).replace(" ", ""), color if compare_teams else None)
            previous = grouped.get(key)
            grouped[key] = replace(row, score=previous.score + row.score) if previous else row
        return grouped

    race_rows = scores(race_table)
    final_rows = scores(final)
    differences = []
    for key in dict.fromkeys([*final_rows, *race_rows]):
        race_row, final_row = race_rows.get(key), final_rows.get(key)
        before = race_row.score if race_row else None
        after = final_row.score if final_row else None
        if before != after:
            differences.append(ScoreDifference((final_row or race_row).name, key[1], before, after))
    return differences
