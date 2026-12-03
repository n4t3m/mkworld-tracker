"""Build a session roster from saved results and review-only identity edits."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
import json
from pathlib import Path
import unicodedata

from mktracker.json_storage import write_json
from mktracker.detection.name_consensus import similar_names
from mktracker.match_record import MatchRecord
from mktracker.team_scoring import points_for_place
from mktracker.video_timeline import VideoTimeline

PLAYER_CORRECTIONS_FILE = "player_identities.json"


def _key(name: str) -> str:
    return " ".join(unicodedata.normalize("NFC", name).casefold().split())


@dataclass(frozen=True)
class Placement:
    rank: int
    name: str
    original: str = ""
    preview: str = ""
    alternatives: tuple[str, ...] = ()
    disconnected: bool = False


@dataclass(frozen=True)
class PlacementRace:
    number: int
    course: str
    placements: tuple[Placement, ...]
    roster: tuple[str, ...]
    expected: int | None
    team_colors: tuple[tuple[int, str], ...] = ()

    @property
    def complete(self) -> bool:
        if self.expected not in (12, 24):
            return False
        keys = {_key(row.name) for row in self.placements if _key(row.name)}
        return (len(keys) == self.expected and sorted(row.rank for row in self.placements)
                == list(range(1, self.expected + 1)))


def live_placement_races(record: MatchRecord) -> list[PlacementRace]:
    races = []
    for race in record.races:
        placements = tuple(_placement(row.place, row.name, race.result_evidence, "ocr_name")
                           for row in race.placements)
        colors = {player.place: team.color for team in race.teams or []
                  if team.color for player in team.players}
        for row in placements:
            observed = race.result_evidence.get(str(row.rank), {}).get("team_color")
            if observed and colors.get(row.rank, observed) == observed:
                colors[row.rank] = observed
            elif observed:
                colors.pop(row.rank, None)
        races.append(PlacementRace(race.race_number, race.track_name or "Unknown course", placements,
                                   tuple(race.players), race.expected_players or _expected_size(race.players, placements),
                                   tuple(sorted(colors.items()))))
    return sorted(races, key=lambda race: race.number)


def _placement(rank: int, name: str, evidence: dict, raw_field: str) -> Placement:
    row = evidence.get(str(rank), {})
    return Placement(rank, name, row.get(raw_field) or "", row.get("preview_match") or "",
                     tuple(row.get("alternatives") or ()), row.get("status") == "disconnect")


def _expected_size(roster: Sequence[str], placements: Sequence[Placement]) -> int | None:
    if any(row.rank > 12 for row in placements) or len(roster) > 12:
        return 24
    if len({_key(name) for name in roster if _key(name)}) == 12:
        return 12
    return None


def video_placement_races(timeline: VideoTimeline) -> list[PlacementRace]:
    races = []
    for number, race in enumerate(timeline.races, 1):
        placements = tuple(_placement(rank, name, race.placement_evidence, "raw_name")
                           for rank, name in race.placements)
        colors = tuple((rank, race.team_colors[str(rank)]) for rank in range(1, 25)
                       if str(rank) in race.team_colors)
        races.append(PlacementRace(number, race.track, placements, tuple(race.preview_players),
                                   _expected_size(race.preview_players, placements), colors))
    # A partial preview can miss room slots. Use other boards from the same
    # roster to avoid treating a 24-player top page as a full 12-player finish.
    names = [{_key(row.name) for row in race.placements if _key(row.name)} for race in races]
    full_twelves = [keys for race, keys in zip(races, names) if race.expected == 12 and race.complete]
    larger_rooms = [keys for race, keys in zip(races, names) if race.expected == 24]
    for index, (race, keys) in enumerate(zip(races, names)):
        if race.expected == 24:
            continue
        if any(len(keys & roster) >= 8 for roster in larger_rooms):
            races[index] = replace(race, expected=24)
        elif race.expected is None and any(len(keys & roster) >= 8 for roster in full_twelves):
            races[index] = replace(race, expected=12)
    return races


@dataclass(frozen=True)
class PlayerCorrection:
    name: str
    aliases: tuple[str, ...]


def load_player_corrections(path: Path) -> dict[str, PlayerCorrection]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        corrections = {}
        owned_aliases = set()
        for identity, row in data.items():
            name, aliases = row["name"], row["aliases"]
            if (not isinstance(name, str) or not _key(name) or not isinstance(aliases, list)
                    or not all(isinstance(alias, str) and alias for alias in aliases)):
                raise ValueError("Invalid player correction")
            if owned_aliases.intersection(aliases):
                raise ValueError("Two player corrections share a spelling")
            owned_aliases.update(aliases)
            corrections[identity] = PlayerCorrection(name, tuple(aliases))
        return corrections
    except FileNotFoundError:
        return {}
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Player name corrections could not be read.") from exc


def save_player_corrections(path: Path, corrections: dict[str, PlayerCorrection]) -> None:
    write_json(path, {identity: {"name": correction.name, "aliases": correction.aliases}
                      for identity, correction in corrections.items()})


@dataclass
class PlacementPlayer:
    identity: str
    name: str
    aliases: set[str] = field(default_factory=set)
    results: dict[int, Placement] = field(default_factory=dict)
    previews: set[int] = field(default_factory=set)
    ambiguous_races: set[int] = field(default_factory=set)
    inferred_races: set[int] = field(default_factory=set)
    uncertain: bool = False

    def scored_points(self, race_sizes: dict[int, int]) -> list[int]:
        return [points_for_place(placement.rank, race_sizes[number])
                for number, placement in self.results.items() if number in race_sizes]

    def possible_disconnect(self, race: PlacementRace) -> bool:
        return (not self.uncertain and race.complete and race.number not in self.results
                and race.number not in self.ambiguous_races
                and (race.number in self.previews or any(number < race.number for number in self.results)))


def _close_spellings(seen, together, aliases, edited_aliases):
    """Link isolated variants to established roster names without chaining guesses."""
    groups = defaultdict(set)
    for key in seen.keys() | edited_aliases.keys():
        target = aliases.get(key, key)
        identity = edited_aliases.get(key) or edited_aliases.get(target) or f"name:{target}"
        groups[identity].add(key)
    anchors = {identity: keys for identity, keys in groups.items()
               if any(key in edited_aliases for key in keys)
               or len(set().union(*(seen.get(key, set()) for key in keys))) >= 2}
    matches = {}
    known_spellings = aliases.keys() | set(aliases.values()) | edited_aliases.keys()
    for key, observations in seen.items():
        if len(observations) != 1 or key in known_spellings or f"name:{key}" in anchors:
            continue
        scores = []
        for identity, keys in anchors.items():
            score = max((SequenceMatcher(None, key, other, autojunk=False).ratio()
                         for other in keys if similar_names(key, other)), default=0.)
            if score:
                scores.append((score, identity))
        scores.sort(reverse=True)
        if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] < .1):
            continue
        identity = scores[0][1]
        if together[key].isdisjoint(anchors[identity]):
            matches[key] = identity
    # Two new spellings on the same board cannot both be the established player.
    return {key: identity for key, identity in matches.items()
            if not any(matches.get(other) == identity for other in together[key])}


def _link_roster_spellings(seen, together, aliases, edited_aliases, links, previews):
    """Use repeated preview names to connect OCR variants, even recurring ones."""
    spellings = defaultdict(set)
    for key in seen:
        spellings[aliases.get(key, key)].add(key)
    candidates = defaultdict(set)
    for key, options in links.items():
        candidates[aliases.get(key, key)].update(option for option in options if len(previews[option]) >= 2)
    groups = defaultdict(set)
    for key, options in candidates.items():
        exact = {spelling.replace(" ", "") for spelling in spellings[key]} & options
        if len(exact) == 1:
            groups[next(iter(exact))].add(key)
        elif len(options) == 1:
            groups[next(iter(options))].add(key)

    linked = set()
    for roster, roots in groups.items():
        if len(roots) < 2:
            continue
        keys = set().union(*(spellings[key] for key in roots))
        if any(together[key] & keys for key in keys):
            continue
        owners = {edited_aliases[key] for key in keys & edited_aliases.keys()}
        if len(owners) > 1:
            continue
        target = max(roots, key=lambda key: (
            any(spelling in edited_aliases for spelling in spellings[key]),
            key.replace(" ", "") == roster,
            len(set().union(*(seen[spelling] for spelling in spellings[key]))), key,
        ))
        for key in keys - {target}:
            if aliases.get(key, key) != target:
                linked.add(key)
            aliases[key] = target
    return linked


def placement_players(
    races: list[PlacementRace], corrections: dict[str, PlayerCorrection], *, results_first: bool = False,
) -> list[PlacementPlayer]:
    edited_aliases = {alias: identity for identity, correction in corrections.items()
                      for alias in correction.aliases}
    spellings: dict[str, set[str]] = defaultdict(set)
    preview_matches: dict[str, set[str]] = defaultdict(set)
    roster_links: dict[str, set[str]] = defaultdict(set)
    roster_observations: dict[str, set[int]] = defaultdict(set)
    together: dict[str, set[str]] = defaultdict(set)
    seen: dict[str, set[int]] = defaultdict(set)
    display_names = {}
    result_keys = {_key(row.name) for race in races for row in race.placements if _key(row.name)}
    for race in races:
        # Preview and result rows are separate observations. A bot may appear
        # in the result for a race whose preview still showed the racer.
        for names in (race.roster, (row.name for row in race.placements)):
            keys = set()
            for name in names:
                key = _key(name)
                if key:
                    keys.add(key)
                    display_names.setdefault(key, name)
            for key in keys:
                if key in result_keys:
                    seen[key].add(race.number)
                together[key].update(keys - {key})
        preview_keys = {_key(name) for name in race.roster}
        for preview in preview_keys - {""}:
            roster_observations[preview.replace(" ", "")].add(race.number)
        for row in race.placements:
            key, original = _key(row.name), _key(row.original)
            if key and original and key != original:
                spellings[original].add(key)
            preview = _key(row.preview)
            if key and preview and preview in preview_keys:
                roster_links[key].add(preview.replace(" ", ""))
                if preview not in result_keys:
                    preview_matches[preview].add(key)

    # Prefer changes backed by existing OCR reconciliation.
    aliases = {}
    for original, options in spellings.items():
        if len(options) == 1:
            target = next(iter(options))
            if target not in together[original] and target not in spellings:
                aliases[original] = target
    # The same tag can touch the player name in one read and have a space
    # in another. Preserve both names if the board ever shows them together.
    spacing_variants = defaultdict(set)
    for key in result_keys:
        spacing_variants[key.replace(" ", "")].add(key)
    established = aliases.keys() | set(aliases.values())
    for variants in spacing_variants.values():
        if (len(variants) < 2 or variants & established
                or any(together[key] & variants for key in variants)):
            continue
        owned = {edited_aliases[key] for key in variants & edited_aliases.keys()}
        if len(owned) > 1:
            continue
        target = max(variants, key=lambda key: (key in edited_aliases, len(seen[key]), key))
        aliases.update({key: target for key in variants - {target}})
    roster_linked = _link_roster_spellings(seen, together, aliases, edited_aliases, roster_links, roster_observations)
    inferred = _close_spellings(seen, together, aliases, edited_aliases)
    # These matches identify preview text only. A name that actually appears
    # on a results board remains independent of this weaker roster evidence.
    preview_aliases = {}
    for key, options in preview_matches.items():
        targets = {aliases.get(option, option) for option in options}
        if len(targets) == 1 and together[key].isdisjoint(options | targets):
            preview_aliases[key] = next(iter(targets))

    players: dict[str, PlacementPlayer] = {}
    ambiguous: dict[str, set[int]] = defaultdict(set)

    def identity_for(key: str) -> str:
        target = aliases.get(key, key)
        return edited_aliases.get(key) or edited_aliases.get(target) or inferred.get(key) or f"name:{target}"

    def preview_identity_for(key: str) -> str:
        return edited_aliases.get(key) or identity_for(preview_aliases.get(key, key))

    def player_for(identity: str, name: str, uncertain: bool = False) -> PlacementPlayer:
        correction = corrections.get(identity)
        display = correction.name if correction else display_names.get(identity.removeprefix("name:"), name)
        return players.setdefault(identity, PlacementPlayer(identity, display, uncertain=uncertain))

    established_ids = {identity_for(key) for key, observations in seen.items() if len(observations) >= 2}
    established_ids.update(corrections)
    for race in races:
        rows = [(row, identity_for(_key(row.name))) for row in race.placements if _key(row.name)]
        present = {identity for _, identity in rows}
        proposed = {}
        for row, identity in rows:
            key = _key(row.name)
            if identity in corrections:
                continue
            short = key.replace(" ", "")
            digits = tuple(char for char in short if char.isdecimal())
            options = {identity_for(candidate) for name in row.alternatives
                       if (candidate := _key(name)) and (compact := candidate.replace(" ", "")) != short
                       and compact.startswith(short) and tuple(char for char in compact if char.isdecimal()) == digits}
            separate = {identity_for(other) for other in together[key]}
            options = (options & established_ids) - present - separate
            if len(options) == 1:
                proposed[row.rank] = next(iter(options))
        unique = Counter(proposed.values())
        recovered = {rank: identity for rank, identity in proposed.items() if unique[identity] == 1}
        rows = [(row, recovered.get(row.rank, identity)) for row, identity in rows]
        repeated = Counter(identity for _, identity in rows)
        preview_keys = {_key(name) for name in race.roster if _key(name)}
        repeated_preview = Counter(preview_identity_for(key) for key in preview_keys)
        preview_conflicts = {identity for identity, count in repeated_preview.items() if count > 1}
        conflicts = {identity for identity, count in repeated.items() if count > 1}
        if not results_first:
            conflicts.update(preview_conflicts)
        for row, identity in rows:
            key = _key(row.name)
            if identity in conflicts:
                # A future board can disprove a spelling match. Preserve both
                # placements and leave their identity unresolved for that race.
                ambiguous[identity].add(race.number)
                player = player_for(f"uncertain:{race.number}:{row.rank}", row.name, uncertain=True)
            else:
                player = player_for(identity, row.name)
                guessed = key in inferred or key in roster_linked or row.rank in recovered
                if identity not in corrections and not player.results and not guessed:
                    player.name = row.name
                if guessed:
                    player.inferred_races.add(race.number)
                else:
                    player.aliases.add(key)
                original = _key(row.original)
                if aliases.get(original) == key and identity_for(original) == identity:
                    player.aliases.add(original)
                    if results_first:
                        player.inferred_races.add(race.number)
            player.results[race.number] = row
        for name in race.roster:
            key = _key(name)
            if not key:
                continue
            identity = preview_identity_for(key)
            if identity in conflicts or identity in preview_conflicts:
                ambiguous[identity].add(race.number)
                if not any(_key(row.name) == key for row, _ in rows):
                    player_for(f"uncertain:{race.number}:preview:{key}", name, uncertain=True).previews.add(race.number)
                continue
            player = player_for(identity, name)
            player.previews.add(race.number)
            if key not in inferred and key not in preview_aliases:
                player.aliases.add(key)
    for identity, player in players.items():
        player.ambiguous_races.update(ambiguous.get(identity, ()))
        if identity in corrections:
            player.aliases.update(corrections[identity].aliases)
    completed = {race.number for race in races if race.complete}
    # A full board is stronger than a preview-only transcription. Keep the
    # preview roster visible while results are pending or incomplete.
    if results_first and result_keys:
        return [player for player in players.values() if player.results]
    return [player for player in players.values() if player.results or player.identity in corrections
            or player.previews - completed]


def change_player_name(
    players: list[PlacementPlayer], corrections: dict[str, PlayerCorrection], identity: str, name: str,
    *, combine: bool = False,
) -> tuple[dict[str, PlayerCorrection], str | None]:
    """Return the edited corrections and any row that needs merge confirmation."""
    name = name.strip()
    key = _key(name)
    if not key:
        raise ValueError("Enter a player name.")
    selected = next((player for player in players if player.identity == identity), None)
    if selected is None or selected.uncertain:
        raise ValueError("This row has no confirmed identity to rename.")
    overlaps = [player for player in players if player.identity != identity and (
        key in player.aliases or _key(player.name) == key)]
    if len(overlaps) > 1 or any(player.uncertain or player.results.keys() & selected.results.keys()
                                or player.previews & selected.previews for player in overlaps):
        raise ValueError("That name also belongs to a different player seen in the same race.")
    if overlaps and not combine:
        return corrections, overlaps[0].name
    updated = corrections.copy()
    aliases = selected.aliases | {key}
    if previous := corrections.get(identity):
        aliases.add(_key(previous.name))
    for player in overlaps:
        aliases.update(player.aliases)
        updated.pop(player.identity, None)
    if any(aliases.intersection(correction.aliases) for other, correction in updated.items() if other != identity):
        raise ValueError("That name is already linked to another saved player identity.")
    updated[identity] = PlayerCorrection(name, tuple(sorted(aliases)))
    return updated, None
