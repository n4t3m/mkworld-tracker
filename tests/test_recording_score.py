"""A shareable table accounts for the whole race-point budget from evidence."""
from copy import deepcopy
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from mktracker.match_record import FinalStandings, PlayerPlacement
from mktracker.player_placements import video_placement_races
from mktracker.recording_score import score_recording
from mktracker.team_scoring import MK_POINTS_11P, MK_POINTS_12P, points_for_place
from mktracker.video_timeline import VideoFinalCard, VideoRace, VideoTimeline
from mktracker.ui import match_history


def _match(room, *, rounds=12):
    names = [f"Player {rank:02}" for rank in range(1, room + 1)]
    races = [VideoRace(index * 6, results=index * 6 + 5, preview_players=names,
                      placements=[[rank, name] for rank, name in enumerate(names, 1)],
                      result_format="individual")
             for index in range(rounds)]
    timeline = VideoTimeline("match.mp4", 0, 0, 100, races, complete=True,
                             rules_race_count=rounds, rules_teams="No Teams")
    final = score_recording(timeline, {}).standings
    timeline.final_card = VideoFinalCard(final, 80, "final card", 3)
    return timeline


@pytest.mark.parametrize(("room", "budget"), [(12, 984), (24, 1728)])
def test_recovers_a_partial_and_an_unrecorded_board_using_verified_cumulative_scores(room, budget):
    timeline = _match(room)
    timeline.races.pop(0)
    timeline.races[2].placements.pop(0)
    before = deepcopy(timeline)
    score = score_recording(timeline, {})
    per_race = budget // 12
    assert score.expected_points == budget
    assert score.recorded_points == budget - per_race - 15
    assert score.points == budget
    assert score.recovered_points == per_race + 15
    assert score.complete_boards == 10
    assert len(score.standings.players) == room
    assert timeline == before


def test_full_set_keeps_the_points_of_missing_final_players():
    timeline = _match(12)
    final = timeline.final_card.standings.players
    timeline.final_card.standings = FinalStandings("no_teams", [*final[:-1], PlayerPlacement(12, "Substitute", 1)])
    score = score_recording(timeline, {})
    assert score.points == score.recorded_points == 984
    assert score.recovered_points == 0
    assert "Player 12" in {row.name for row in score.standings.players}
    assert "Substitute" not in {row.name for row in score.standings.players}


@pytest.mark.parametrize("reset_score", [False, True])
def test_verified_eleven_player_race_uses_twelve_player_awards(reset_score):
    timeline = _match(12, rounds=3)
    timeline.races[1].placements.pop()
    game = timeline.final_card.standings.players
    for index, player in enumerate(game[:-1]):
        player.score = 2 * MK_POINTS_12P[index] + MK_POINTS_11P[index]
    game[-1].score = 1 if reset_score else 2
    before = deepcopy(timeline)

    score = score_recording(timeline, {})

    assert score.normalized_short_board
    assert score.complete_boards == 3
    assert score.points == 246
    assert [row.score for row in score.standings.players] == [3 * award for award in MK_POINTS_12P]
    assert timeline == before


def test_eleven_located_rows_alone_do_not_prove_a_disconnect():
    timeline = _match(12, rounds=3)
    timeline.races[1].placements.pop()
    score = score_recording(timeline, {})
    assert not score.normalized_short_board
    assert score.complete_boards == 2


@pytest.mark.parametrize(("room", "budget"), [(12, 984), (24, 1728)])
def test_partial_points_count_but_an_incompatible_final_cannot_fill_the_budget(room, budget):
    timeline = _match(room)
    timeline.races[2].placements.pop(0)
    first, second, *remaining = timeline.final_card.standings.players
    # Same overall sum and roster, but the second player already earned all
    # of their points. The missing rank cannot have awarded 14 points.
    timeline.final_card.standings.players = [
        PlayerPlacement(first.place, first.name, first.score - 1),
        PlayerPlacement(second.place, second.name, second.score + 1), *remaining,
    ]
    score = score_recording(timeline, {})
    assert score.points == score.recorded_points == budget - points_for_place(1, room)
    assert score.expected_points == budget
    assert score.recovered_points == 0


def test_game_score_panel_establishes_the_expected_budget_but_does_not_supply_players():
    timeline = _match(12)
    timeline.races = timeline.races[2:]
    timeline.rules_race_count = None
    timeline.final_card = None
    timeline.final_team_totals = {"red": 533, "blue": 451}
    timeline.final_result_source = "score panel"
    score = score_recording(timeline, {})
    assert score.expected_points == 984
    assert score.points == 820
    assert score.recovered_points == 0


def test_verified_final_fills_a_missing_rank_without_dropping_the_departed_players():
    timeline = _match(12)
    for race in timeline.races[:2]:
        race.placements[-1][1] = "Former Player"
        race.preview_players = [name if name != "Player 12" else "Former Player" for name in race.preview_players]
    timeline.final_card.standings.players[-1].score = 10
    timeline.races[4].placements.pop(0)
    score = score_recording(timeline, {})
    assert score.points == 984
    assert score.recovered_points == 15
    totals = {row.name: row.score for row in score.standings.players}
    assert totals["Former Player"] == 2
    assert totals["Player 12"] == 10


def test_twenty_four_player_team_totals_keep_all_awards_through_one_missing_board():
    timeline = _match(24)
    timeline.rules_teams = "Two Teams"
    timeline.final_card = None
    for race in timeline.races:
        race.result_format = "team"
        race.team_colors = {str(rank): "red" if rank <= 12 else "blue" for rank in range(1, 25)}
    official = score_recording(timeline, {}).standings
    timeline.final_card = VideoFinalCard(official, 80, "final card", 4)
    timeline.races.pop()
    timeline.races[2].team_colors.pop("24")
    score = score_recording(timeline, {})
    assert (score.recorded_points, score.recovered_points, score.points) == (1584, 144, 1728)
    assert score.recorded.teams
    assert sum(team.points for team in score.standings.teams) == 1728


def test_copied_table_carries_its_points_budget_and_provisional_status(monkeypatch, stub_fonts):
    app = QApplication.instance() or QApplication([])
    dialog = match_history.RecordingTableDialog()
    timeline = _match(24)
    timeline.source = "2026-10-24 16-11-42.mp4"
    timeline.races[2].placements.pop(0)
    timeline.final_card = None
    renders = []
    render = match_history.render_standings_table

    def record_render(standings, title, *args, **kwargs):
        renders.append((standings, title, kwargs["header_detail"], kwargs["credit"]))
        return render(standings, title, *args, **kwargs)

    monkeypatch.setattr(match_history, "render_standings_table", record_render)
    try:
        score = score_recording(timeline, {})
        dialog.set_session(timeline.source, video_placement_races(timeline), {}, score=score)
        assert renders[-1] == (score.standings, "24 Oct 2026  •  12 races",
                               "Provisional · 1713/1728 race points", "MKWorld Tracker")
        assert "15 points still unaccounted for" in dialog._caption.text()
        dialog._scroll.widget()._copy_btn.click()
        assert not app.clipboard().pixmap().isNull()
    finally:
        dialog.close()


def test_recording_header_distinguishes_detected_and_declared_races():
    assert match_history._recording_image_header("clip.mp4", 1, None) == "1 race detected"
    assert match_history._recording_image_header("clip.mp4", 10, 12) == "12 races"
    assert match_history._recording_image_header("2026-13-24.mp4", 2, None) == "2 races detected"
