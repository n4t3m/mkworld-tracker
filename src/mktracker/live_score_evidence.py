"""Corroborate Live View final-card identities with complete race scores."""

from collections import Counter
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import unicodedata

from mktracker.match_record import MatchRecord
from mktracker.detection.name_consensus import similar_names
from mktracker.player_placements import Placement, PlacementRace, PlayerCorrection, _key, live_placement_races
from mktracker.team_scoring import MK_POINTS_11P, MK_POINTS_12P


FinalRow = tuple[int, int, str, int]


def _name(name: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", name).casefold() if char.isalnum())


def _candidates(name: str, aliases: dict[int, set[str]]) -> set[int]:
    key = _name(name)
    if not key:
        return set()
    exact = {player for player, spellings in aliases.items() if key in spellings}
    if exact:
        return exact
    digits = "".join(char for char in key if char.isdecimal())
    return {player for player, spellings in aliases.items() for variant in spellings
            if min(len(key), len(variant)) >= 3
            and (not digits or not (other := "".join(c for c in variant if c.isdecimal())) or digits == other)
            and SequenceMatcher(None, key, variant, autojunk=False).ratio() >= .78}


def _unique_assignment(options: list[set[int]]) -> dict[int, int] | None:
    """Find a complete assignment only if it is unique."""
    solutions = []

    def visit(remaining: dict[int, set[int]], chosen: dict[int, int]) -> None:
        if not remaining:
            solutions.append(chosen.copy())
            return
        index = min(remaining, key=lambda row: len(remaining[row]))
        for player in sorted(remaining[index]):
            visit({row: candidates - {player} for row, candidates in remaining.items() if row != index},
                  {**chosen, index: player})
            if len(solutions) > 1:
                return

    visit(dict(enumerate(options)), {})
    return solutions[0] if len(solutions) == 1 else None


def _spelling(value: str) -> str:
    return unicodedata.normalize("NFKC", _key(value)).replace(" ", "")


def _row_spellings(row: Placement) -> set[str]:
    return {_spelling(value) for value in (row.name, row.original, *row.alternatives) if value}


def _shares_short_tag(first: str, second: str) -> bool:
    first_name, second_name = _name(first), _name(second)
    prefix, word = sorted((first_name, second_name), key=len)
    # A clipped short name carries little evidence on its own. A matching
    # distinctive symbol and two visible letters can corroborate the match.
    return (2 <= len(prefix) <= 3 and word.startswith(prefix)
            and "".join(char for char in first if char.isdecimal())
            == "".join(char for char in second if char.isdecimal())
            and any(unicodedata.category(char) == "So" and char in second for char in first))


def corroborate_live_boards(boards: list[PlacementRace], scored: set[int]) -> list[PlacementRace]:
    """Link supported OCR variants across complete colored 12-player boards."""
    roster = {}
    colors = {}
    observed: dict[int, set[str]] = {}
    evidence: dict[int, set[str]] = {}
    matched = []
    for board in boards:
        by_rank = dict(board.team_colors)
        if (board.number not in scored or board.expected != 12 or not board.complete
                or set(by_rank) != set(range(1, 13)) or Counter(by_rank.values()) != {"red": 6, "blue": 6}):
            matched.append(board)
            continue
        if not roster:
            roster = {row.rank: row.name for row in board.placements}
            colors = by_rank
            observed = {row.rank: {_spelling(row.name)} for row in board.placements}
            evidence = {row.rank: _row_spellings(row) for row in board.placements}
            matched.append(board)
            continue

        results = {}
        for color in ("red", "blue"):
            rows = [row for row in board.placements if by_rank[row.rank] == color]
            team = {player for player, team_color in colors.items() if team_color == color}
            options = []
            for row in rows:
                key = _spelling(row.name)
                direct = {player for player, names in observed.items() if key in names}
                possible = direct or {
                    player for player, names in observed.items()
                    if any(similar_names(key, name) for name in names)
                }
                if not possible:
                    spellings = _row_spellings(row)
                    possible = {player for player, aliases in evidence.items() if
                                spellings & aliases or any(
                                    _shares_short_tag(first, second)
                                    for first in spellings for second in aliases)}
                options.append(possible & team)
            assignment = _unique_assignment(options)
            if assignment is not None:
                for index, player in assignment.items():
                    row = rows[index]
                    observed[player].add(_spelling(row.name))
                    evidence[player].update(_row_spellings(row))
                    results[row.rank] = replace(row, name=roster[player], original=row.original or row.name)
        matched.append(replace(board, placements=tuple(results.get(row.rank, row) for row in board.placements)))
    return matched


@dataclass
class LiveScoreEvidence:
    boards: list[PlacementRace]
    names: dict[int, str]
    colors: dict[int, str]
    aliases: dict[int, set[str]]
    official_scores: dict[int, set[int]]

    def identify_final_rows(self, rows: list[FinalRow]) -> list[FinalRow] | None:
        if sorted((column, row) for column, row, _, _ in rows) != [
            (column, row) for column in range(2) for row in range(6)
        ]:
            return None
        options = []
        for column, _, name, score in rows:
            color = ("red", "blue")[column]
            matches = _candidates(name, self.aliases)
            plausible = {player for player, points in self.official_scores.items()
                         if score in points and self.colors[player] == color}
            options.append(plausible & matches if matches else plausible)
        assigned = _unique_assignment(options)
        if assigned is None:
            return None
        return [(column, row, self.names[assigned[index]], score)
                for index, (column, row, _, score) in enumerate(rows)]


def live_score_evidence(
    record: MatchRecord, corrections: dict[str, PlayerCorrection],
) -> LiveScoreEvidence | None:
    """Build game-score totals from the same, uniquely matched roster on every board."""
    if (record.settings.teams != "Two Teams" or not record.races
            or len(record.races) != record.settings.race_count):
        return None
    races = sorted(record.races, key=lambda race: race.race_number)
    if [race.race_number for race in races] != list(range(1, len(races) + 1)):
        return None
    boards = live_placement_races(record)
    anchor = next((board for board in reversed(boards) if board.complete), None)
    if not anchor or anchor.expected != 12:
        return None
    colors = dict(anchor.team_colors)
    if set(colors) != set(range(1, 13)) or Counter(colors.values()) != {"red": 6, "blue": 6}:
        return None

    names = {row.rank: row.name for row in anchor.placements}
    edits: dict[str, PlayerCorrection] = {}
    for correction in corrections.values():
        for alias in (correction.name, *correction.aliases):
            key = _key(alias)
            if key in edits and edits[key] != correction:
                return None
            edits[key] = correction
    aliases = {}
    for player, name in names.items():
        correction = edits.get(_key(name))
        if correction:
            names[player] = correction.name
            aliases[player] = {_name(name), _name(correction.name), *map(_name, correction.aliases)}
        else:
            aliases[player] = {_name(name)}
    if len({_name(name) for name in names.values()} - {""}) != 12:
        return None

    game = Counter()
    carried = Counter()
    matched_boards = []
    for race, board in zip(races, boards):
        size = 11 if race.disconnect else 12
        ranks = list(range(1, size + 1))
        board_colors = dict(board.team_colors)
        if (board.expected != 12 or sorted(row.rank for row in board.placements) != ranks
                or sorted(board_colors) != ranks):
            return None
        matched = {}
        absent = None
        for color in ("red", "blue"):
            players = {player for player, team in colors.items() if team == color}
            observations = [row for row in board.placements if board_colors[row.rank] == color]
            short = race.disconnect is not None and race.disconnect.color == color
            if len(observations) != len(players) - short:
                return None
            options = [_candidates(row.name, aliases) for row in observations]
            # One broken OCR spelling can be resolved by the other rows on
            # the same team. Two unknown spellings can trade identities.
            if sum(not option for option in options) > 1:
                return None
            options = [option & players if option else players for option in options]
            if short:
                options.append(_candidates(race.disconnect.name, aliases) & players)
            assignment = _unique_assignment(options)
            if assignment is None:
                return None
            matched.update((row.rank, assignment[index]) for index, row in enumerate(observations))
            if short:
                absent = assignment[len(observations)]
        if len(matched) != size or (size == 11 and absent is None):
            return None
        for row in board.placements:
            player = matched[row.rank]
            game[player] += (MK_POINTS_11P if size == 11 else MK_POINTS_12P)[row.rank - 1]
        if absent is not None:
            if absent in carried:
                return None
            carried[absent] = game[absent]
        matched_boards.append(replace(board, placements=tuple(
            replace(row, name=names[matched[row.rank]]) for row in board.placements
        )))

    return LiveScoreEvidence(matched_boards, names, colors, aliases,
                             {player: {game[player], game[player] - carried[player]} for player in names})
