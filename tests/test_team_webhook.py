from dataclasses import replace
from datetime import datetime

import pytest

import mktracker.state_machine as live
from mktracker import discord_webhook
from mktracker.match_record import (
    FinalStandings, MatchRecord, MatchSettingsRecord, RaceDisconnect, RaceRecord, race_fields_from_gemini,
)
from mktracker.player_placements import (
    PLAYER_CORRECTIONS_FILE, change_player_name, live_placement_races, placement_players,
    save_player_corrections,
)
from mktracker.team_tags import save_team_tags
from mktracker.team_scoring import MK_POINTS_11P, MK_POINTS_12P, local_race_teams, match_team_scores


def test_webhook_settings_and_transport_are_isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    url = "https://local-test.invalid/api/webhooks/test"
    (tmp_path / ".env").write_text(f"DISCORD_WEBHOOK_URL={url}\n", encoding="utf-8")

    assert discord_webhook.load_webhook_url() == ""
    assert discord_webhook.send_message(url, content="test") == (
        False, "Network error: Discord transport is disabled during tests",
    )


def match(races, teams="Two Teams", race_count=12):
    settings = MatchSettingsRecord("150cc", teams, "Normal", "No COM", race_count, "10 seconds")
    return MatchRecord("match", "", None, settings, races)


def board(number, red, tags=("REDX", "BLUX"), *, colored=True):
    colors = {place: "red" if place in red else "blue" for place in range(1, 13)}
    names = dict(zip(("red", "blue"), tags))
    rows = [(place, f"{names[color]} Player{place}") for place, color in colors.items()]
    _, teams, placements = race_fields_from_gemini(local_race_teams(rows, colors, "Two Teams"))
    if not colored:
        teams = [replace(team, color=None) for team in teams]
    return RaceRecord(number, "Acorn Heights", [], placements=placements, teams=teams, expected_players=12)


@pytest.fixture
def notifications(monkeypatch):
    monkeypatch.setattr(live.NameModelReader, "available", lambda: False)
    monkeypatch.setattr(live.NameModelReader, "color_available", lambda: False)
    monkeypatch.setattr(live, "load_api_key", lambda: "")
    monkeypatch.setattr(live, "load_webhook_url", lambda: "capture-only")
    monkeypatch.setattr(live, "load_event_enabled", lambda _: True)
    monkeypatch.setattr(live, "_load_track_icon_bytes", lambda _: None)
    monkeypatch.setattr(live, "generate_table", lambda _: b"table")
    sent = []
    monkeypatch.setattr(live, "send_message", lambda _url, **args: (sent.append(args), (True, ""))[1])
    machine = live.GameStateMachine()
    pending_workers = []

    class Worker:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self):
            pending_workers.append(self.target)

    monkeypatch.setattr(live.threading, "Thread", Worker)
    try:
        yield machine, sent, pending_workers
    finally:
        machine.close()


def test_current_match_leader_is_primary_and_late_results_update_the_latest_score(notifications, monkeypatch):
    machine, sent, workers = notifications
    first = board(1, range(1, 7), ("Red", "Blue"))
    missing = RaceRecord(2, "Whistlestop Summit", [])
    third = board(3, {1, 3, 6, 9, 10, 12})
    record = match([first, missing, third])
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)

    machine._notify_race_results(2)
    record.races[1] = board(2, range(1, 7), colored=False)
    machine._notify_race_results(1)
    machine._notify_race_results(1)
    assert len(workers) == 1
    workers.pop()()

    early, late = [message["embeds"][0] for message in sent]
    assert early["title"] == "🏆 REDX leads by 38 points on recorded results"
    assert "**REDX** — 101 pts\n**BLUX** — 63 pts" in early["description"]
    assert "2 / 12 races scored" in early["description"]
    assert "Through race 3 · 1 pending or unverified" in early["description"]
    assert early["fields"][0]["name"].startswith("Race 3 / 12")
    assert early["fields"][0]["value"] == "BLUX won the race by 2 points"
    assert "**Difference · REDX** — +38 pts" in early["description"]
    early_history = early["fields"][-2]
    assert early_history["name"] == "Race history · REDX"
    assert " 1: +40 | 1,2,3,4,5,6\n    (Acorn Heights)" in early_history["value"]
    assert " 2: Pending\n    (Whistlestop Summit)" in early_history["value"]
    assert " 3:  -2 | 1,3,6,9,10,12" in early_history["value"]
    assert "3 / 12 races scored" in late["description"]
    assert "**REDX** — 162 pts\n**BLUX** — 84 pts" in late["description"]
    assert late["fields"][0]["name"].startswith("Race 2 / 12")
    assert " 2: +40 | 1,2,3,4,5,6" in late["fields"][-2]["value"]
    assert "Pending" not in late["fields"][-2]["value"]


def test_race_history_keeps_red_perspective_when_blue_leads(notifications, monkeypatch):
    machine, sent, workers = notifications
    first = board(1, range(1, 7))
    second = replace(board(2, range(7, 13)), teams=None)
    third = board(3, range(7, 13))
    record = match([first, second])
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)
    machine._notify_race_results(1)
    record.races.append(third)
    machine._notify_race_results(2)
    workers.pop()()

    tied, leading = [payload["embeds"][0] for payload in sent]
    assert "**Difference · REDX** — +0 pts" in tied["description"]
    assert "BLUX leads by 40 points" in leading["title"]
    assert "**Difference · REDX** — -40 pts" in leading["description"]
    history = leading["fields"][-2]
    assert history["name"] == "Race history · REDX"
    assert " 2: -40 | 7,8,9,10,11,12" in history["value"]
    assert " 3: -40 | 7,8,9,10,11,12" in history["value"]


def test_race_history_fits_discord_for_48_races_in_a_24_player_room(notifications, monkeypatch):
    machine, sent, workers = notifications
    colors = {place: "red" if place > 12 else "blue" for place in range(1, 25)}
    rows = [(place, f"{colors[place]} Player{place}") for place in colors]
    _, teams, placements = race_fields_from_gemini(local_race_teams(rows, colors, "Two Teams"))
    races = [RaceRecord(n, "A" * 40, [], placements=placements, teams=teams, expected_players=24)
             for n in range(1, 49)]
    record = match(races, race_count=48)
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)
    machine._notify_race_results(47)
    workers.pop()()

    embed, = sent[0]["embeds"]
    history = [field for field in embed["fields"] if field["name"].startswith("Race history")]
    assert len(history) > 1
    assert all(len(field["value"]) <= 1024 for field in history)
    assert len(embed["fields"]) <= 25
    assert (len(embed["title"]) + len(embed["description"]) + len(embed["footer"]["text"])
            + sum(len(field["name"]) + len(field["value"]) for field in embed["fields"])) <= 6000
    race_lines = [line for field in history for line in field["value"].splitlines() if " | " in line]
    assert [int(line.split(":")[0]) for line in race_lines] == list(range(1, 49))
    assert race_lines[-1].endswith("| 13,14,15,16,17,18,19,20,21,22,23,24")


def test_late_updates_keep_running_totals_and_list_game_scores_separately(notifications, monkeypatch):
    machine, sent, workers = notifications
    record = match([board(n, range(1, 7)) for n in range(1, 13)])
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)
    machine._notify_race_results(11)
    # The game can remove a disconnected player's points from the final standings.
    final_teams = [replace(team, points=480) for team in record.races[-1].teams]
    record.final_standings = FinalStandings("two_teams", [], final_teams)
    machine._notify_match_ended()
    machine._notify_race_results(10)
    workers.pop()()

    race, final, late = [message["embeds"][0] for message in sent]
    assert race["title"] == "🏆 REDX wins"
    assert "12 / 12 races scored" in race["description"]
    assert "**REDX** — 732 pts\n**BLUX** — 252 pts" in race["description"]
    assert final["fields"][0]["value"] == "🤝 REDX and BLUX finish tied"
    assert final["description"] == "**Final results**\n**REDX** — 480 pts\n**BLUX** — 480 pts"
    assert sent[1]["files"] == [("table.png", b"table")]
    assert late["description"] == (race["description"] + "\n\n**Final results**\n"
                                   "**REDX** — 480 pts\n**BLUX** — 480 pts")


def test_unmapped_or_incomplete_boards_do_not_change_cumulative_scores():
    first = board(1, range(1, 7))
    unfamiliar = board(2, range(7, 13), ("OTHER", "BLUX"), colored=False)
    incomplete = board(3, range(7, 13))
    incomplete.placements.pop()
    duplicate = board(1, range(7, 13))
    assert match_team_scores(match([first, unfamiliar, incomplete, duplicate])) == (
        [("REDX", 61), ("BLUX", 21)], {1},
    )
    assert match_team_scores(match([first], teams="No Teams")) == ([], set())


def test_team_tags_alone_can_track_a_tie_and_ffa_has_no_race_webhook(notifications, monkeypatch):
    machine, sent, workers = notifications
    races = [
        board(1, range(1, 7), colored=False),
        board(2, range(7, 13), ("redx", "blux"), colored=False),
    ]
    record = match(races)
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)
    machine._notify_race_results(1)
    record.settings.teams = "No Teams"
    machine._notify_race_results(0)
    workers.pop()()

    result, = sent
    embed, = result["embeds"]
    assert embed["title"] == "🤝 redx and blux tied for the lead"
    assert "**redx** — 82 pts\n**blux** — 82 pts" in embed["description"]
    assert all(not field["name"].startswith("Race history") for field in embed["fields"])


def test_live_and_final_webhooks_use_saved_team_and_player_labels(notifications, monkeypatch, tmp_path):
    machine, sent, workers = notifications
    race = board(1, range(1, 7))
    record = match([race])
    machine._match_dir = tmp_path
    machine._match_started_at = datetime.now()
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)
    save_team_tags(tmp_path, "Two Teams", {"red": "Comets", "blue": "Orbits"})
    players = placement_players(live_placement_races(record), {})
    renamed = next(player for player in players if player.name == "REDX Player1")
    corrections, _ = change_player_name(players, {}, renamed.identity, "Captain")

    machine._notify_race_results(0)
    save_player_corrections(tmp_path / PLAYER_CORRECTIONS_FILE, corrections)
    # Older saved finals may have only the previously recognized tag.
    teams = [replace(team, color=None, players=[replace(p, score=10) for p in team.players])
             for team in race.teams]
    record.final_standings = FinalStandings("two_teams", [], teams)
    rendered = []
    monkeypatch.setattr(live, "generate_table", lambda saved: rendered.append(saved) or b"table")
    machine._notify_match_ended()
    workers.pop()()

    running, final = [payload["embeds"][0] for payload in sent]
    assert running["title"] == "🏆 Comets leads by 40 points"
    assert "**Comets** — 61 pts\n**Orbits** — 21 pts" in running["description"]
    assert "**Difference · Comets** — +40 pts" in running["description"]
    assert running["fields"][-2]["name"] == "Race history · Comets"
    assert running["fields"][0]["value"] == "Comets won the race by 40 points"
    assert running["fields"][1]["name"] == "Comets — 61 pts"
    assert "` 1.` Captain" in running["fields"][1]["value"]
    assert "REDX" not in running["fields"][1]["value"]
    assert final["description"] == "**Final results**\n**Comets** — 61 pts\n**Orbits** — 21 pts"
    assert final["fields"][0]["value"] == "🏆 Comets wins by 40 points"
    assert [team.tag for team in rendered[0].final_standings.teams] == ["Comets", "Orbits"]
    assert rendered[0].final_standings.teams[0].players[0].name == "Captain"
    assert [team.tag for team in record.final_standings.teams] == ["REDX", "BLUX"]
    assert race.teams[0].players[0].name == "REDX Player1"


def test_final_webhook_distinguishes_game_scores_from_adjusted_table(notifications, monkeypatch):
    machine, sent, workers = notifications
    first, short, last = [board(n, range(1, 7)) for n in range(1, 4)]
    short.teams = None
    short.placements.pop()
    short.result_evidence = {str(row.place): {"team_color": "red" if row.place <= 6 else "blue"}
                             for row in short.placements}
    record = match([first, short, last], race_count=3)
    teams = []
    for team in first.teams:
        players = []
        for row in team.players:
            index = row.place - 1
            total = 2 * MK_POINTS_12P[index] + MK_POINTS_11P[index] if index < 11 else 1
            players.append(replace(row, score=total))
        teams.append(replace(team, players=players, points=sum(row.score for row in players)))
    record.final_standings = FinalStandings("two_teams", [row for team in teams for row in team.players], teams)
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)
    rendered = []
    monkeypatch.setattr(live, "generate_table", lambda snapshot: rendered.append(snapshot) or b"table")

    machine._notify_match_ended()
    workers.pop()()

    embed, = sent[0]["embeds"]
    assert "**Final results**\n**REDX** — 174 pts\n**BLUX** — 56 pts" in embed["description"]
    assert "**Table · 12-player scoring**\n**REDX** — 183 pts\n**BLUX** — 63 pts" in embed["description"]
    assert [team.points for team in rendered[0].final_standings.teams] == [183, 63]
    assert [team.points for team in record.final_standings.teams] == [174, 56]


def test_confirmed_short_race_updates_running_standings_immediately(notifications, monkeypatch):
    machine, sent, workers = notifications
    first, short = [board(number, range(7, 13)) for number in (1, 2)]
    missing = short.placements.pop()
    short.teams = None
    short.result_evidence = {str(row.place): {"team_color": "blue" if row.place <= 6 else "red"}
                             for row in short.placements}
    record = match([first, short])
    monkeypatch.setattr(machine, "_build_match_record", lambda: record)
    machine._notify_race_results(1)
    assert not workers

    short.disconnect = RaceDisconnect(missing.name, "red")
    assert RaceRecord.from_dict(short.to_dict()) == short
    machine._notify_race_results(1)
    workers.pop()()

    embed, = sent[0]["embeds"]
    assert "**BLUX** — 122 pts\n**REDX** — 42 pts" in embed["description"]
    assert "2 / 12 races scored" in embed["description"]
    assert "pending" not in embed["description"]
    assert embed["description"].endswith(f"Including DC points for {missing.name} · 1 point")
    assert any("Player12 (DC)" in field["value"] for field in embed["fields"])
    assert " 2: -40 | 7,8,9,10,11,12" in embed["fields"][-2]["value"]
    assert len(record.races[1].placements) == 11


@pytest.mark.parametrize("room, rule, expected", [(12, "Three Teams", 82), (24, "Four Teams", 144)])
def test_cumulative_scoring_uses_room_size_and_all_configured_teams(room, rule, expected):
    team_colors = live.TEAM_COLOR_ORDER[rule]
    rows = [(place, f"Player {place}") for place in range(1, room + 1)]
    colors = {place: team_colors[(place - 1) % len(team_colors)] for place, _ in rows}
    _, teams, placements = race_fields_from_gemini(local_race_teams(rows, colors, rule))
    races = [RaceRecord(n, "Acorn Heights", [], placements=placements, teams=teams, expected_players=room)
             for n in range(1, 13)]
    scores, counted = match_team_scores(match(races, teams=rule))
    assert len(scores) == len(team_colors)
    assert len(counted) == 12
    assert sum(points for _, points in scores) == 12 * expected
