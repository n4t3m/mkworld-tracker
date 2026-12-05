"""Corroborate Live View final-card identities with complete race scores."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import unicodedata

from mktracker.match_record import MatchRecord, RaceRecord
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
    matched = list(boards)
    deferred = []

    def match_team(rows: list[Placement], team: set[int]) -> dict[int, Placement]:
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
        if assignment is None:
            return {}
        results = {}
        for index, player in assignment.items():
            row = rows[index]
            observed[player].add(_spelling(row.name))
            evidence[player].update(_row_spellings(row))
            results[row.rank] = replace(row, name=roster[player], original=row.original or row.name)
        return results

    def update_board(index: int, results: dict[int, Placement]) -> None:
        if results:
            board = matched[index]
            matched[index] = replace(board, placements=tuple(
                results.get(row.rank, row) for row in board.placements
            ))

    for index, board in enumerate(boards):
        by_rank = dict(board.team_colors)
        if (board.number not in scored or board.expected != 12 or not board.complete
                or set(by_rank) != set(range(1, 13)) or Counter(by_rank.values()) != {"red": 6, "blue": 6}):
            continue
        if not roster:
            roster = {row.rank: row.name for row in board.placements}
            colors = by_rank
            observed = {row.rank: {_spelling(row.name)} for row in board.placements}
            evidence = {row.rank: _row_spellings(row) for row in board.placements}
            continue

        for color in ("red", "blue"):
            rows = [row for row in board.placements if by_rank[row.rank] == color]
            team = {player for player, team_color in colors.items() if team_color == color}
            results = match_team(rows, team)
            if results:
                update_board(index, results)
            else:
                deferred.append((index, rows, team))

    # A later board can independently link a spelling to the roster. Retry
    # earlier rows with that evidence and the same unique team assignment.
    for index, rows, team in deferred:
        update_board(index, match_team(rows, team))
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
    observed_edits = defaultdict(set)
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
            if correction := edits.get(_key(row.name)):
                observed_edits[player].add(correction)
        if absent is not None:
            if absent in carried:
                return None
            carried[absent] = game[absent]
        matched_boards.append((board, matched))

    # A saved edit can match an earlier OCR spelling rather than the last
    # board. Apply it after every race has uniquely established the owner.
    owner_counts = Counter(edit for observed in observed_edits.values() for edit in observed)
    verified_edits = {player: edit for player, observed in observed_edits.items()
                      for edit in observed if len(observed) == 1 and owner_counts[edit] == 1}
    corrected_names = {**names, **{player: edit.name for player, edit in verified_edits.items()}}
    if len({_name(name) for name in corrected_names.values()} - {""}) == 12:
        names = corrected_names
        for player, edit in verified_edits.items():
            aliases[player].update({_name(edit.name), *map(_name, edit.aliases)})

    projected = [replace(board, placements=tuple(
        replace(row, name=names[matched[row.rank]]) for row in board.placements
    )) for board, matched in matched_boards]

    return LiveScoreEvidence(projected, names, colors, aliases,
                             {player: {game[player], game[player] - carried[player]} for player in names})


def reconcile_live_race_names(record: MatchRecord) -> MatchRecord:
    """Correct uncertain spellings using a complete, score-verified 12-player match."""
    standings = record.final_standings
    if (record.settings.teams != "Two Teams" or not standings
            or not standings.teams or len(standings.teams) != 2):
        return record
    final = [(team.color, row) for team in standings.teams for row in team.players]
    if Counter(color for color, _ in final) != {"red": 6, "blue": 6}:
        return record
    players = {_name(row.name): index for index, (_, row) in enumerate(final)}
    if len(players) != 12 or "" in players or any(row.score is None for _, row in final):
        return record

    boards = live_placement_races(record)
    if (not boards or [board.number for board in boards] != list(range(1, record.settings.race_count + 1))
            or any(race.disconnect for race in record.races)):
        return record
    colors_by_race = {board.number: dict(board.team_colors) for board in boards}
    if any(board.expected != 12 or not board.complete
           or set(colors_by_race[board.number]) != set(range(1, 13))
           or Counter(colors_by_race[board.number].values()) != {"red": 6, "blue": 6}
           for board in boards):
        return record

    support = Counter(identity for board in boards for identity in {
        (colors_by_race[board.number][row.rank], _name(row.name)) for row in board.placements
    })
    scores = Counter()
    replacements = {}
    for race in record.races:
        options = []
        colors = colors_by_race[race.race_number]
        for row in race.placements:
            key = _name(row.name)
            color = colors[row.place]
            evidence = race.result_evidence.get(str(row.place), {})
            if key in players:
                candidates = {players[key]} if final[players[key]][0] == color else set()
            elif evidence.get("status") == "review" and evidence.get("team_color") == color:
                candidates = _race_spelling_candidates(key, evidence, color, players, final, support)
            else:
                candidates = set()
            options.append(candidates)
        assignment = _unique_assignment(options)
        if assignment is None:
            return record
        names = {}
        for index, row in enumerate(race.placements):
            player = assignment[index]
            scores[player] += MK_POINTS_12P[row.place - 1]
            name = final[player][1].name
            if _name(row.name) != _name(name):
                names[row.place] = name
        if names:
            replacements[race.race_number] = names
    if dict(scores) != {index: row.score for index, (_, row) in enumerate(final)} or not replacements:
        return record
    return replace(record, races=[
        _apply_race_spellings(race, replacements[race.race_number])
        if race.race_number in replacements else race for race in record.races
    ])


def _race_spelling_candidates(key, evidence, color, players, final, support) -> set[int]:
    alternatives = {_name(name) for name in evidence.get("spellings", ())}
    digits = "".join(char for char in key if char.isdecimal())
    return {index for target, index in players.items()
            if final[index][0] == color
            and support[color, target] >= max(2, 2 * support[color, key])
            and "".join(char for char in target if char.isdecimal()) == digits
            and (target in alternatives
                 or min(len(key), len(target)) >= 5
                 and SequenceMatcher(None, key, target, autojunk=False).ratio() >= .85)}


def _apply_race_spellings(race: RaceRecord, names: dict[int, str]) -> RaceRecord:
    def renamed(rows):
        return [replace(row, name=names[row.place]) if row.place in names else row for row in rows]

    evidence = dict(race.result_evidence)
    for row in race.placements:
        if row.place in names:
            key = str(row.place)
            evidence[key] = {**evidence[key], "ocr_name": evidence[key].get("ocr_name") or row.name,
                             "session_match": {"name": names[row.place], "verified_by": "final_scores"}}
    return replace(race, placements=renamed(race.placements), result_evidence=evidence,
                   teams=[replace(team, players=renamed(team.players)) for team in race.teams]
                   if race.teams is not None else None)
