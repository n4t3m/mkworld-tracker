"""Per-race team-score calculation for Mario Kart team modes.

Hoisted out of ``ui/match_history.py`` so non-UI code (notably the Discord
webhook notifier in the state machine) can share the exact same winner
logic that the history view already displays.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import unicodedata

from mktracker.match_record import (
    FinalStandings, MatchRecord, MatchSettingsRecord, PlayerPlacement, RaceRecord, TeamGroup,
    race_fields_from_gemini,
)

# Mario Kart scoring tables: points awarded for each finishing position
# in a 12-player race (sum=82) and a 24-player race (sum=144).
MK_POINTS_12P: tuple[int, ...] = (15, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
# A one-player shortfall changes the game's award for every occupied rank.
MK_POINTS_11P: tuple[int, ...] = MK_POINTS_12P[1:]
MK_POINTS_24P: tuple[int, ...] = (
    15, 12, 10, 9, 9,
    8, 8, 7, 7, 6, 6, 6, 5, 5, 5,
    4, 4, 4, 3, 3, 3, 2, 2, 1,
)

# Player counts whose race-point totals are fully prescribed by the
# scoring tables above.  For these we always derive points locally from
# Gemini's placements rather than trusting Gemini's own point arithmetic.
DERIVED_PLAYER_COUNTS: tuple[int, ...] = (12, 24)

_POINTS_TABLES: dict[int, tuple[int, ...]] = {
    12: MK_POINTS_12P,
    24: MK_POINTS_24P,
}

TEAM_COUNTS: dict[str, int] = {
    "Two Teams": 2,
    "Three Teams": 3,
    "Four Teams": 4,
}

TEAM_COLOR_ORDER: dict[str, tuple[str, ...]] = {
    "Two Teams": ("red", "blue"),
    "Three Teams": ("red", "blue", "yellow"),
    "Four Teams": ("red", "blue", "yellow", "green"),
}


def team_format_from_colors(colors: set[str]) -> str | None:
    """Identify the team rule represented by a complete result board."""
    return next((rule for rule, order in TEAM_COLOR_ORDER.items() if colors == set(order)), None)


def name_without_team_tag(name: str, tag: str | None) -> str:
    """Remove a team tag from a display name when its prefix has a boundary."""
    if not tag or name[:len(tag)].casefold() != tag.casefold():
        return name
    suffix = name[len(tag):]
    if suffix.strip() and (suffix[0].isspace() or suffix[0].isupper()
                           or unicodedata.category(suffix[0]).startswith("S")
                           or not tag[-1].isalpha()):
        return suffix.lstrip()
    return name


def infer_team_tag(roster: list[tuple[str, ...]]) -> str | None:
    """Find a short shared prefix with corroboration from distinct players."""
    spellings: dict[str, Counter[str]] = {}
    for variants in roster:
        prefixes = {parts[0] for name in variants if len(parts := name.split(maxsplit=1)) == 2
                    and 1 <= len(parts[0]) <= 8}
        for tag in sorted(prefixes):
            spellings.setdefault(tag.casefold(), Counter())[tag] += 1
    candidates = []
    for variants in spellings.values():
        tag = variants.most_common(1)[0][0]
        support = sum(any(name_without_team_tag(name, tag) != name for name in names) for names in roster)
        if support >= 3 and support * 5 >= len(roster) * 4:
            candidates.append((len(tag), support, tag))
    candidates.sort(reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[0][:2] == candidates[1][:2]):
        return None
    return candidates[0][2]


def _team_label(names: list[str], color: str) -> tuple[str, str | None]:
    tag = infer_team_tag([(name,) for name in names])
    return tag or color.title(), tag


def local_final_standings(
    rows: list[tuple[int, int, str, int]], teams_setting: str,
    player_count: int,
) -> FinalStandings | None:
    """Keep the model's final-card columns as team groups.

    Each column is one team; scores establish global place across columns.
    Incomplete cards are left for the existing fallback instead of inventing
    missing players or team totals. Equal scores receive the same competition
    rank, as on the no-team game card.
    """
    if any(not name.strip() for _, _, name, _ in rows):
        return None
    if teams_setting == "No Teams" and 1 <= player_count <= 24:
        columns = 1 if player_count <= 12 else 2
        column_sizes = ([player_count] if columns == 1 else
                        [(player_count + 1) // 2, player_count // 2])
        by_cell = {(column, row): (name, score)
                   for column, row, name, score in rows}
        if (len(rows) != player_count or len(by_cell) != player_count or
                any((column, row) not in by_cell
                    for column, size in enumerate(column_sizes)
                    for row in range(size))):
            return None
        ordered = [by_cell[column, row]
                   for column, size in enumerate(column_sizes)
                   for row in range(size)]
        if (len({name for name, _ in ordered}) != player_count or
                any(ordered[index][1] < ordered[index + 1][1]
                    for index in range(player_count - 1))):
            return None
        ranks = {}
        for index, (_, score) in enumerate(ordered, 1):
            ranks.setdefault(score, index)
        return FinalStandings(
            mode="no_teams",
            players=[PlayerPlacement(place=ranks[score], name=name, score=score)
                     for name, score in ordered],
            teams=None,
        )

    colors = TEAM_COLOR_ORDER.get(teams_setting)
    if (colors is None or len(rows) != player_count or
            player_count not in (12, 24)):
        return None
    columns_per_team = 2 if teams_setting == "Two Teams" and player_count == 24 else 1
    column_count = len(colors) * columns_per_team
    if player_count % column_count:
        return None
    per_column = player_count // column_count
    by_cell = {(column, row): (name, score)
               for column, row, name, score in rows}
    if len(by_cell) != player_count or any(
        (column, row) not in by_cell
        for column in range(column_count) for row in range(per_column)
    ):
        return None
    ordered = sorted(rows, key=lambda item: (-item[3], item[0], item[1]))
    ranks = {}
    for index, (_, _, _, score) in enumerate(ordered, 1):
        ranks.setdefault(score, index)
    placements = {
        (column, row): PlayerPlacement(place=ranks[score], name=name, score=score)
        for column, row, name, score in ordered
    }
    team_cells = [[(column, row)
                   for column in range(team_index * columns_per_team,
                                       (team_index + 1) * columns_per_team)
                   for row in range(per_column)]
                  for team_index in range(len(colors))]
    totals = [sum(by_cell[cell][1] for cell in cells) for cells in team_cells]
    high = max(totals)
    labels = [_team_label([placements[cell].name for cell in cells], color)
              for cells, color in zip(team_cells, colors)]
    groups = []
    for team_index, (cells, color) in enumerate(zip(team_cells, colors)):
        players = [placements[cell] for cell in cells]
        label, tag = labels[team_index]
        if tag and sum(other_tag.casefold() == tag.casefold() for _, other_tag in labels
                       if other_tag) > 1:
            label, tag = color.title(), None
        groups.append(TeamGroup(
            name=label, tag=tag, points=totals[team_index],
            winner=totals[team_index] == high, players=players, color=color,
        ))
    return FinalStandings(
        mode=teams_setting.lower().replace(" ", "_"),
        players=sorted(placements.values(), key=lambda player: player.place),
        teams=groups,
    )


def local_race_teams(
    placements: list[tuple[int, str]], colors_by_place: dict[int, str],
    teams_setting: str,
) -> dict | None:
    """Build structured teams from model names and the game-coloured bars.

    Return ``None`` when a placement lacks an unambiguous configured colour.
    Race points come from the fixed game scoring table, so no score OCR or
    model arithmetic is needed.
    """
    colors = TEAM_COLOR_ORDER.get(teams_setting)
    if colors is None or len(placements) not in DERIVED_PLAYER_COUNTS:
        return None
    if sorted(rank for rank, _ in placements) != list(range(1, len(placements) + 1)):
        return None
    if any(colors_by_place.get(place) not in colors for place, _ in placements):
        return None
    groups = {color: [] for color in colors}
    for place, name in placements:
        groups[colors_by_place[place]].append((place, name))
    if any(not group for group in groups.values()):
        return None
    player_count = len(placements)
    points = {
        color: sum(points_for_place(place, player_count) for place, _ in group)
        for color, group in groups.items()
    }
    highest = max(points.values())
    labels = {color: _team_label([name for _, name in groups[color]], color)
              for color in colors}
    structured = []
    for color in colors:
        group = groups[color]
        label, tag = labels[color]
        if tag and sum(other_tag.casefold() == tag.casefold() for _, other_tag in labels.values()
                       if other_tag) > 1:
            label, tag = color.title(), None
        structured.append({
            "name": label, "tag": tag, "color": color,
            "race_points": points[color], "race_winner": points[color] == highest,
            "players": [{"place": place, "name": name} for place, name in group],
        })
    return {"mode": teams_setting.lower().replace(" ", "_"), "teams": structured}


def points_for_place(place: int, player_count: int = 12) -> int:
    """Return MK race points for *place* under a *player_count*-player scoring table.

    Falls back to the 12-player table for any *player_count* not in
    :data:`DERIVED_PLAYER_COUNTS` so callers that don't know the count
    (or are operating on partial data) keep their previous behaviour.
    """
    table = _POINTS_TABLES.get(player_count, MK_POINTS_12P)
    idx = place - 1
    if 0 <= idx < len(table):
        return table[idx]
    return 0


def race_player_count(race: RaceRecord) -> int:
    """Total visible players in *race*.

    Prefers the structured-team partition (Gemini's authoritative split)
    and falls back to the flat placement list when team data is absent.
    """
    if race.teams:
        return sum(len(t.players) for t in race.teams)
    return len(race.placements)


def assign_tag(name: str, known_tags: set[str]) -> str | None:
    """Return the team tag from *known_tags* that prefixes *name*, or None.

    Prefers an exact space-delimited match, then the longest prefix match
    (handles cases like ``EMA☆Flav`` — no space but still tagged ``EMA``).
    """
    folded = name.casefold()
    prefix = folded.partition(" ")[0]
    exact = [tag for tag in known_tags if tag.casefold() == prefix]
    if len(exact) == 1:
        return exact[0]
    matches = [tag for tag in known_tags if folded.startswith(tag.casefold())]
    if matches:
        return max(matches, key=len)
    return None


@dataclass(frozen=True)
class RaceTeamResult:
    name: str
    points: int
    positions: tuple[int, ...]


def race_team_scores(
    race: RaceRecord, settings: MatchSettingsRecord,
) -> list[tuple[str, int]] | None:
    """Return ``[(team_name, points), ...]`` for *race*, or ``None`` if we
    can't determine team scores.

    Two code paths:

    1. Gemini-labelled teams (``race.teams`` has ≥2 groups): when the
       race has a known scoring table (12 or 24 players) we always
       *derive* the per-team total from the placements — Gemini reads
       placements reliably but its point arithmetic on the +score column
       is unreliable. For any other player count we trust the value
       Gemini reported in ``team.points`` when present, falling back to a
       derived sum.
    2. Fallback — infer team tags from space-delimited prefixes in the
       placement names (e.g. ``EMA``, ``>€>``) and bucket per tag. Bails
       out if a scoring placement can't be assigned to any detected tag.
    """
    team_count = TEAM_COUNTS.get(settings.teams)
    if team_count is None:
        return None
    race = race_for_scoring(race, settings)
    if race.expected_players and sorted(row.place for row in race.placements) != list(
        range(1, race.expected_players + 1)
    ):
        return None

    player_count = race_player_count(race)
    derive_locally = player_count in DERIVED_PLAYER_COUNTS

    if race.teams and len(race.teams) >= 2:
        scores: list[tuple[str, int]] = []
        for i, team in enumerate(race.teams):
            if derive_locally:
                pts = sum(
                    points_for_place(p.place, player_count) for p in team.players
                )
            elif team.points is not None:
                pts = team.points
            else:
                pts = sum(
                    points_for_place(p.place, player_count) for p in team.players
                )
            scores.append((team.name or f"Team {i + 1}", pts))
        return scores

    results = _tagged_race_results(race, team_count)
    return [(team.name, team.points) for team in results] if results else None


def _tagged_race_results(race: RaceRecord, team_count: int) -> list[RaceTeamResult]:
    tag_counts: dict[str, Counter] = {}
    for p in race.placements:
        space = p.name.find(" ")
        if space > 0:
            tag = p.name[:space]
            tag_counts.setdefault(tag.casefold(), Counter())[tag] += 1
    spaced_tags = {spellings.most_common(1)[0][0] for spellings in tag_counts.values()}
    if len(spaced_tags) < team_count:
        return []

    buckets: dict[str, int] = {tag: 0 for tag in spaced_tags}
    positions: dict[str, list[int]] = {tag: [] for tag in spaced_tags}
    player_count = race_player_count(race)
    for p in race.placements:
        tag = assign_tag(p.name, spaced_tags)
        points = points_for_place(p.place, player_count)
        if tag is None:
            if points == 0:
                continue
            return []
        buckets[tag] += points
        positions[tag].append(p.place)

    nonzero = {t: pts for t, pts in buckets.items() if pts > 0}
    if len(nonzero) != team_count:
        return []
    return [
        RaceTeamResult(tag, points, tuple(sorted(positions[tag])))
        for tag, points in sorted(nonzero.items(), key=lambda item: -item[1])
    ]


def race_for_scoring(race: RaceRecord, settings: MatchSettingsRecord) -> RaceRecord:
    """Project a verified 11-player board onto the 12-player points scale."""
    dc = race.disconnect
    if not dc or race.expected_players != 12 or settings.teams != "Two Teams":
        return race
    if sorted(row.place for row in race.placements) != list(range(1, 12)):
        return race
    colors = {row.place: race.result_evidence.get(str(row.place), {}).get("team_color")
              for row in race.placements}
    counts = Counter(colors.values())
    if (set(counts) != {"red", "blue"} or counts.get(dc.color) != 5
            or not dc.name.strip() or any(_team_key(row.name) == _team_key(dc.name) for row in race.placements)):
        return race
    colors[12] = dc.color
    rows = [(row.place, row.name) for row in race.placements] + [(12, dc.name)]
    structured = local_race_teams(rows, colors, settings.teams)
    if structured is None:
        return race
    mode, teams, placements = race_fields_from_gemini(structured)
    evidence = {**race.result_evidence, "12": {"team_color": dc.color, "status": "disconnect"}}
    return replace(race, mode=mode, teams=teams, placements=placements, result_evidence=evidence)


def recorded_team_totals(record: MatchRecord) -> tuple[dict[str, int], int]:
    """Add earned points once per confirmed race using stable game colors."""
    colors = TEAM_COLOR_ORDER.get(record.settings.teams, ())
    totals = dict.fromkeys(colors, 0)
    counted = set()
    for race in record.races:
        race = race_for_scoring(race, record.settings)
        groups = {team.color: team for team in race.teams or []}
        if not colors or set(groups) != set(colors) or race.race_number in counted:
            continue
        players = [player for team in groups.values() for player in team.players]
        size = race.expected_players or len(players)
        if size not in DERIVED_PLAYER_COUNTS or sorted(p.place for p in players) != list(range(1, size + 1)):
            continue
        if any(race.result_evidence.get(str(player.place), {}).get("team_color") != color
               for color, team in groups.items() for player in team.players):
            continue
        for color, team in groups.items():
            totals[color] += sum(points_for_place(player.place, size) for player in team.players)
        counted.add(race.race_number)
    return totals, len(counted)


def _team_key(label: str) -> str:
    return unicodedata.normalize("NFKC", label).strip().casefold()


@dataclass(frozen=True)
class ScoredTeamRace:
    course: str | None
    teams: dict[str, RaceTeamResult]


@dataclass(frozen=True)
class MatchTeamProgress:
    labels: dict[str, str]
    totals: dict[str, int]
    races: dict[int, ScoredTeamRace]

    @property
    def scores(self) -> list[tuple[str, int]]:
        return sorted(((self.labels[key], points) for key, points in self.totals.items()),
                      key=lambda row: -row[1])


def match_team_progress(
    record: MatchRecord, team_tags: dict[str, str] | None = None,
) -> MatchTeamProgress:
    """Track complete, comparable race boards using team colors or stable tags."""
    colors = TEAM_COLOR_ORDER.get(record.settings.teams)
    if not colors:
        return MatchTeamProgress({}, {}, {})
    team_tags = team_tags or {}

    color_keys = set(colors)
    unnamed_teams = {"", *(f"team {i + 1}" for i in range(len(colors)))}
    aliases = {color: {color} for color in colors}
    tags = {color: Counter[str]() for color in colors}
    boards: dict[int, tuple[bool, ScoredTeamRace]] = {}
    for race in record.races:
        race = race_for_scoring(race, record.settings)
        if race.race_number in boards or not 1 <= race.race_number <= record.settings.race_count:
            continue
        ranks = sorted(player.place for player in race.placements)
        size = race.expected_players or len(ranks)
        if (not race.expected_players and size not in DERIVED_PLAYER_COUNTS
                or not ranks or ranks != list(range(1, size + 1))):
            continue
        teams = race.teams or []
        if teams and (len(teams) != len(colors) or any(not team.players for team in teams)
                      or sorted(player.place for team in teams for player in team.players) != ranks):
            continue
        if teams:
            points = race_team_scores(race, record.settings) or []
            results = [
                RaceTeamResult(
                    team.tag or team.name or "", score, tuple(sorted(p.place for p in team.players)),
                )
                for team, (_, score) in zip(teams, points)
            ]
        else:
            results = _tagged_race_results(race, len(colors))
        if len(results) != len(colors):
            continue

        team_colors = {team.color for team in teams if team.color}
        if team_colors:
            if team_colors != color_keys or any(
                evidence.get("team_color") not in (None, team.color)
                for team in teams for player in team.players
                if (evidence := race.result_evidence.get(str(player.place)))
            ):
                continue
            boards[race.race_number] = (
                True, ScoredTeamRace(race.track_name, {
                    team.color: result for team, result in zip(teams, results)
                }),
            )
            for team in teams:
                if team.tag and _team_key(team.tag) != team.color:
                    tags[team.color][team.tag] += 1
                elif team.name and _team_key(team.name) != team.color:
                    tags[team.color][team.name] += 1
                for label in (team.tag, team.name):
                    if label:
                        aliases.setdefault(_team_key(label), set()).add(team.color)
            continue

        if any(not result.name or _team_key(result.name) in unnamed_teams for result in results):
            continue
        entries = {_team_key(result.name): result for result in results}
        if len(entries) == len(colors):
            boards[race.race_number] = (False, ScoredTeamRace(race.track_name, entries))

    if not boards:
        return MatchTeamProgress({}, {}, {})
    use_colors = any(colored for colored, _ in boards.values())
    if use_colors:
        labels_by_key = {}
        for color, votes in tags.items():
            tag = next((label for label, _ in votes.most_common()
                        if aliases[_team_key(label)] == {color}), None)
            labels_by_key[color] = team_tags.get(color) or tag or color.title()
    else:
        key_sets = Counter(frozenset(board.teams) for _, board in boards.values())
        keys, _ = key_sets.most_common(1)[0]
        labels_by_key = {
            key: team_tags.get(key, result.name) for _, board in boards.values() if board.teams.keys() == keys
            for key, result in board.teams.items()
        }

    totals = dict.fromkeys(labels_by_key, 0)
    counted = {}
    for number, (colored, board) in boards.items():
        entries = board.teams
        if use_colors and not colored:
            matched = [aliases.get(key, ()) for key in entries]
            if any(len(options) != 1 for options in matched):
                continue
            entries = {next(iter(options)): entry for options, entry in zip(matched, entries.values())}
        if entries.keys() != totals.keys():
            continue
        for key, result in entries.items():
            totals[key] += result.points
        counted[number] = ScoredTeamRace(board.course, entries)
    return MatchTeamProgress(labels_by_key, totals, counted)


def match_team_scores(
    record: MatchRecord, team_tags: dict[str, str] | None = None,
) -> tuple[list[tuple[str, int]], set[int]]:
    progress = match_team_progress(record, team_tags)
    return progress.scores, set(progress.races)
