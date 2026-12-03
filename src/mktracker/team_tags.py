"""Per-match display labels for the game's team colors."""

from collections import defaultdict
import json
from pathlib import Path
import unicodedata

from mktracker.json_storage import write_json
from mktracker.match_record import MatchRecord, TeamGroup
from mktracker.team_scoring import TEAM_COLOR_ORDER

TEAM_TAGS_FILE = "team_tags.json"
TEAM_TAG_MAX_LENGTH = 32


def _validate(tags: dict, colors: tuple[str, ...]) -> dict[str, str]:
    if not isinstance(tags, dict):
        raise ValueError("Invalid team tags")
    cleaned = {}
    for color, label in tags.items():
        if color not in colors or not isinstance(label, str):
            raise ValueError("Invalid team color or tag")
        label = label.strip()
        if len(label) > TEAM_TAG_MAX_LENGTH or any(ord(char) < 32 for char in label):
            raise ValueError(f"Use one line and at most {TEAM_TAG_MAX_LENGTH} characters per tag.")
        if label:
            cleaned[color] = label
    if len({label.casefold() for label in cleaned.values()}) != len(cleaned):
        raise ValueError("Use a different tag for each team.")
    return cleaned


def load_team_tags(directory: Path, rule: str) -> dict[str, str]:
    try:
        data = json.loads((directory / TEAM_TAGS_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return _validate(data, TEAM_COLOR_ORDER.get(rule, ()))


def save_team_tags(directory: Path, rule: str, tags: dict[str, str]) -> None:
    write_json(directory / TEAM_TAGS_FILE, _validate(tags, TEAM_COLOR_ORDER.get(rule, ())))


def _key(name: str) -> str:
    return "".join(unicodedata.normalize("NFKC", name).casefold().split())


class TeamColors:
    """Identify display-only team groups using observed colors and aliases."""

    def __init__(self, record: MatchRecord):
        self.colors = TEAM_COLOR_ORDER.get(record.settings.teams, ())
        self.labels = defaultdict(set, {color: {color} for color in self.colors})
        self.players = defaultdict(set)
        for race in record.races:
            for team in race.teams or []:
                if team.color not in self.colors:
                    continue
                for label in (team.tag, team.name):
                    if label:
                        self.labels[_key(label)].add(team.color)
                for player in team.players:
                    self.players[_key(player.name)].add(team.color)
                    if team.tag:
                        self.players[_key(team.tag + player.name)].add(team.color)

    def label_color(self, label: str) -> str | None:
        colors = self.labels.get(_key(label), set())
        return next(iter(colors)) if len(colors) == 1 else None

    def group_color(self, group: TeamGroup) -> str | None:
        if group.color in self.colors:
            return group.color
        labels = {color for label in (group.tag, group.name)
                  if label and (color := self.label_color(label))}
        matches = []
        for player in group.players:
            known = set(self.players.get(_key(player.name), ()))
            for tag in (group.tag, group.name):
                if tag:
                    known.update(self.players.get(_key(tag + player.name), ()))
            if len(known) == 1:
                matches.append(next(iter(known)))
        if len(matches) >= 2 and len(set(matches)) == 1:
            color = matches[0]
            return color if not labels or labels == {color} else None
        if matches and not set(matches) <= labels:
            return None
        return next(iter(labels)) if len(labels) == 1 else None
