"""Evidence-backed roster changes derived from saved Video Review results."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from mktracker.detection.name_consensus import similar_names
from mktracker.player_placements import Placement, PlayerCorrection, placement_players, video_placement_races
from mktracker.team_scoring import points_for_place
from mktracker.video_final_standings import _identity_key
from mktracker.video_timeline import VideoTimeline

# The user confirmed Swoop in the September 21 recording. Nintendo's driver
# list supplies other exact spellings. A driver name alone cannot prove CPU use.
# https://www.nintendo.com/au/online-events/mario-kart-world/no-thumbs-no-worries/
_NPC_NAMES = frozenset(map(_identity_key, (
    "Swoop", "Monty Mole", "Piranha Plant", "Stingby", "Goomba", "Cheep Cheep",
    "Sidestepper", "Cow", "Penguin", "Pokey", "Para-Biddybud", "Snowman",
    "Fish Bone", "Dolphin", "Coin Coffer", "Cataquack", "Peepa", "Conkdor",
    "Rocky Wrench",
)))


@dataclass(frozen=True)
class RosterRow:
    race: int
    room_size: int
    identity: str
    name: str
    placement: Placement
    color: str | None
    repeated: bool
    npc: bool


@dataclass(frozen=True)
class RosterChange:
    before: tuple[RosterRow, ...]
    after: tuple[RosterRow, ...]


@dataclass(frozen=True)
class RosterEvent:
    race: int
    seconds: float
    label: str
    evidence: str


def _conflicting_spelling(row: RosterRow, other: RosterRow) -> bool:
    # A low-agreement fragment can already list the missing player's full
    # spelling as an OCR alternative. Never turn that alone into a departure.
    key = _identity_key(other.placement.name)
    return key in {_identity_key(name) for name in row.placement.alternatives}


def roster_changes(
    timeline: VideoTimeline, corrections: dict[str, PlayerCorrection],
) -> tuple[list[RosterChange], dict[str, list[RosterRow]]]:
    boards = video_placement_races(timeline)
    roster: dict[int, dict[str, RosterRow]] = defaultdict(dict)
    histories: dict[str, list[RosterRow]] = defaultdict(list)
    colors = {board.number: dict(board.team_colors) for board in boards}
    sizes = {board.number: board.expected for board in boards}
    for player in placement_players(boards, corrections):
        for number, placement in sorted(player.results.items()):
            race = timeline.races[number - 1]
            if race.results is None:
                continue
            reading = race.placement_evidence.get(str(placement.rank), {})
            repeated = reading.get("status") != "conflict" and (
                (reading.get("frames", 0) >= 2 and reading.get("agreement", 0) >= .65)
                or len(player.results) >= 2
            )
            row = RosterRow(number, sizes[number] or 0, player.identity, player.name, placement,
                            colors[number].get(placement.rank), repeated and not player.uncertain,
                            _identity_key(placement.name) in _NPC_NAMES)
            roster[number][player.identity] = row
            histories[player.identity].append(row)

    changes = []
    for previous, current in zip(boards, boards[1:]):
        if (not previous.complete or not current.complete or previous.expected != current.expected
                or any(timeline.races[index - 1].results is None for index in (previous.number, current.number))):
            continue
        before, after = roster[previous.number], roster[current.number]
        if len(before) != previous.expected or len(after) != current.expected:
            continue
        lost = [row for identity, row in before.items() if identity not in after]
        gained = [row for identity, row in after.items() if identity not in before]
        aliases = {(old.identity, new.identity) for old in lost for new in gained
                   if old.color == new.color and not old.npc and not new.npc
                   and ((_conflicting_spelling(old, new) and not old.repeated)
                        or (_conflicting_spelling(new, old) and not new.repeated))}
        lost = [row for row in lost if all(row.identity != left for left, _ in aliases)]
        gained = [row for row in gained if all(row.identity != right for _, right in aliases)]
        for color in sorted({row.color for row in lost + gained}, key=lambda color: color or ""):
            departures = tuple(row for row in lost if row.color == color)
            arrivals = tuple(row for row in gained if row.color == color)
            if departures and arrivals:
                changes.append(RosterChange(departures, arrivals))
        # Missing or contradictory team assignments still permit a visible,
        # unpaired change. Keep any identities not included in a color group.
        lost_only = tuple(row for row in lost if not any(other.color == row.color for other in gained))
        gained_only = tuple(row for row in gained if not any(other.color == row.color for other in lost))
        if lost_only or gained_only:
            changes.append(RosterChange(lost_only, gained_only))
    return changes, histories


def _reading(timeline: VideoTimeline, row: RosterRow) -> dict:
    saved = timeline.roster_scores.get(str(row.race), {}).get(str(row.placement.rank), {})
    return saved if (saved.get("anchor") == timeline.races[row.race - 1].results
                     and saved.get("name") == row.placement.name and saved.get("color") == row.color) else {}


def roster_events(
    timeline: VideoTimeline, corrections: dict[str, PlayerCorrection] | None = None,
) -> list[RosterEvent]:
    changes, histories = roster_changes(timeline, corrections or {})
    events = []
    for change in changes:
        before, after = change.before, change.after
        number = after[0].race if after else before[0].race + 1
        seconds = timeline.races[number - 1].results
        left = ", ".join(row.name for row in before) or "Unknown departure"
        right = ", ".join(row.name for row in after) or "Unknown arrival"
        evidence = ["Names compared on consecutive complete race boards."]
        kind = "roster change"
        likely = False
        if len(before) == len(after) == 1:
            old, new = before[0], after[0]
            old_read, new_read = _reading(timeline, old), _reading(timeline, new)
            starting, ending = old_read.get("points"), new_read.get("points")
            award = points_for_place(new.placement.rank, new.room_size)
            earlier = [row for row in histories[new.identity] if row.race < old.race]
            if old.color == new.color and new.color:
                evidence.append(f"Both results show the {new.color} team.")
            if old.repeated and new.repeated:
                evidence.append("Names corroborated by repeated reads or race boards.")
            for row, read in ((old, old_read), (new, new_read)):
                if read:
                    evidence.append(f"{row.name} had {read['points']} cumulative points "
                                    f"on {read['frames']} frames in Race {row.race}.")
            if new_read:
                seconds = new_read["seconds"]
            evidence.append(f"Race {number} placement awarded {award} {'point' if award == 1 else 'points'}.")
            continuity = starting is not None and ending == starting + award
            same_team = old.color == new.color and new.color is not None
            strong = old.repeated and new.repeated and same_team
            if new.npc and not old.npc:
                kind = "CPU takeover"
                evidence.append(f"{new.name} matches a known driver name.")
                if continuity:
                    evidence.insert(0, f"{new.name} carried over {starting} points and earned {award} more.")
                likely = strong and continuity
            elif not new.npc and earlier:
                kind = "rejoin"
                evidence.append(f"{new.name} also appeared in Race {earlier[-1].race}.")
                prior = _reading(timeline, earlier[-1]).get("points")
                likely = (strong and old.npc and earlier[-1].color == new.color
                          and (continuity or (prior is not None and ending == prior + award)))
                if likely:
                    evidence.insert(0, f"{new.name}'s {ending} points include "
                                    f"{ending - award} carried over and {award} from this race.")
            elif not new.npc:
                kind = "substitute"
                if ending == award:
                    evidence.insert(0, f"{new.name} started at zero and earned {award} points in this race.")
                # A close human spelling still warrants caution even when
                # both observations were confident.
                likely = (strong and ending == award
                          and not similar_names(old.placement.name, new.placement.name))
        elif before and after:
            evidence.append("Several players changed at once. Individual replacements are uncertain.")
        else:
            evidence.append("The recorded team colors do not identify a matching arrival and departure.")
        qualifier = "Likely" if likely else "Possible"
        events.append(RosterEvent(number, seconds, f"{qualifier} {kind} · {left} → {right}",
                                  "\n".join(evidence)))
    return events
