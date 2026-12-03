"""Corroborated final player tables and disagreements with race-board scores."""
from __future__ import annotations

from copy import deepcopy
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from mktracker.player_placements import Placement, PlacementRace, PlayerCorrection
from mktracker.recording_quality import recording_quality
from mktracker.results_table import corrected_video_final, final_score_differences, recording_standings
from mktracker.video_final_standings import _CardVotes, _RecordingRoster, _verified_layout
from mktracker.video_timeline import VideoFinalCard, VideoTimeline
from mktracker.ui.match_history import RecordingTableDialog
from mktracker.table_generator import render_standings_table


_SEPTEMBER_FINAL = [
    (0, index, name, score) for index, (name, score) in enumerate([
        ("Vy² zen", 96), ("Vy² Azusa", 90), ("Vy²Barrett", 87),
        ("Vy² TC!", 76), ("Vy² Galaxy", 73), ("Vy² Acing", 66),
    ])
] + [
    (1, index, name, score) for index, (name, score) in enumerate([
        ("Ly Hansry", 137), ("Ly Lipix", 91), ("Ly Bert", 87), ("Ly Viny", 63),
        ("Ly Fewings", 56), ("Ly TBChuck", 51),
    ])
]


def test_final_table_keeps_the_visible_substitute_and_respects_saved_edits():
    first = PlacementRace(1, "Course", (
        Placement(1, "Ly Maximus"), Placement(2, "Ly Hansry"),
    ), (), 12, ((1, "blue"), (2, "blue")))
    next_race = PlacementRace(2, "Course", (
        Placement(1, "Ly Hansry"), Placement(2, "Swoop"),
    ), (), 12, ((1, "blue"), (2, "blue")))
    roster = _RecordingRoster([first, next_race])
    assert roster.resolve("Swoop", "blue") == "Swoop"
    assert roster.resolve("New Sub", "blue") == "New Sub"
    final = _verified_layout(_SEPTEMBER_FINAL, "Two Teams", 12, {"red": 488, "blue": 485})
    before = deepcopy(final)
    corrected = corrected_video_final(final, [first, next_race], {
        "name:ly hansry": PlayerCorrection("Hans", ("ly hansry", "hans")),
    })
    assert final == before
    assert [(group.color, group.points) for group in corrected.teams] == [("red", 488), ("blue", 485)]
    blue_players = {row.name: row.score for row in corrected.teams[1].players}
    assert blue_players["Hans"] == 137
    assert "Ly Maximus" not in blue_players and "Swoop" not in blue_players


def test_close_roster_conflict_does_not_reassign_the_final_player():
    race = PlacementRace(1, "Course", (
        Placement(1, "Ly Annie"), Placement(2, "Ly Annia"),
    ), (), 12, ((1, "blue"), (2, "blue")))
    roster = _RecordingRoster([race])
    assert roster.resolve("Ly Annio", "blue") is None
    assert roster.resolve("Ly Annia", "blue") == "Ly Annia"


def test_incomplete_card_and_mismatched_score_sums_stay_unverified():
    totals = {"red": 488, "blue": 485}
    assert _verified_layout(_SEPTEMBER_FINAL[:-1], "Two Teams", 12, totals) is None
    assert _verified_layout(_SEPTEMBER_FINAL, "Two Teams", 12, {"red": 488, "blue": 496}) is None
    repeated = _SEPTEMBER_FINAL.copy()
    repeated[-1] = (1, 5, "Ly Fewings", 51)
    assert _verified_layout(repeated, "Two Teams", 12, totals) is None


def test_conflicting_complete_cards_never_publish_a_winner_from_ocr_votes():
    totals = {"red": 488, "blue": 485}
    standard = _verified_layout(_SEPTEMBER_FINAL, "Two Teams", 12, totals)
    disputed_rows = _SEPTEMBER_FINAL.copy()
    disputed_rows[0] = (0, 0, "Vy² zen", 97)
    disputed_rows[1] = (0, 1, "Vy² Azusa", 89)
    disputed = _verified_layout(disputed_rows, "Two Teams", 12, totals)
    assert disputed is not None
    votes = _CardVotes()
    votes.add(standard, 120, 1)
    votes.add(standard, 121, 1)
    assert votes.verified("final card") is None
    votes.add(standard, 122, 2)
    assert votes.verified("final card").frames == 2
    votes.add(disputed, 123, 3)
    assert votes.verified("final card") is None


def test_loading_final_card_keeps_race_points_and_shows_independent_final_scores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "match.mp4"
    source.touch()
    timeline = VideoTimeline.create(str(source), 80)
    timeline.complete = True
    timeline.final_card = VideoFinalCard(
        _verified_layout(_SEPTEMBER_FINAL, "Two Teams", 12, {"red": 488, "blue": 485}), 70, "final card", 3)
    timeline.save()
    loaded = VideoTimeline.load(str(source), 80)
    assert loaded.final_card == timeline.final_card
    assert recording_quality(loaded, {}).verified_final

    names = [row[2] for row in _SEPTEMBER_FINAL]
    names[-2:] = ["Ly Maximus", "Swoop"]
    race = PlacementRace(1, "Course", tuple(Placement(rank, name) for rank, name in enumerate(names, 1)),
                         (), 12, tuple((rank, "red" if rank <= 6 else "blue") for rank in range(1, 13)))
    races = [race]
    before = deepcopy(races)
    race_table, _ = recording_standings(races, {})
    difference = {entry.player: (entry.race_points, entry.final_points)
                  for entry in final_score_differences(race_table, loaded.final_card.standings)}
    assert difference["Ly Maximus"] == (2, None)
    assert difference["Swoop"] == (1, None)
    assert difference["Ly TBChuck"] == (None, 51)
    assert races == before


def test_results_dialog_shares_verified_points_and_exposes_recorded_differences(monkeypatch, stub_fonts):
    app = QApplication.instance() or QApplication([])
    dialog = RecordingTableDialog()
    names = [row[2] for row in _SEPTEMBER_FINAL]
    names[-2:] = ["Ly Maximus", "Swoop"]
    race = PlacementRace(1, "Course", tuple(Placement(rank, name) for rank, name in enumerate(names, 1)),
                         (), 12, tuple((rank, "red" if rank <= 6 else "blue") for rank in range(1, 13)))
    final = VideoFinalCard(_verified_layout(_SEPTEMBER_FINAL, "Two Teams", 12,
                                           {"red": 488, "blue": 485}), 70, "final card", 3)
    renders = []

    def render(standings, header, *args, **kwargs):
        renders.append((standings, kwargs["header_detail"]))
        return render_standings_table(standings, header, *args, **kwargs)

    monkeypatch.setattr("mktracker.ui.match_history.render_standings_table", render)
    try:
        dialog.show()
        dialog.set_session("recording.mp4", [race], {}, final=final)
        standings, caption = renders[-1]
        assert "Game final standings" in caption
        assert {group.color: group.points for group in standings.teams} == {"red": 488, "blue": 485}
        assert dialog._difference_button.isVisible()
        dialog._difference_button.click()
        items = {dialog._differences.topLevelItem(index).text(0): dialog._differences.topLevelItem(index)
                 for index in range(dialog._differences.topLevelItemCount())}
        assert items["Swoop"].text(2) == "1" and items["Swoop"].text(3) == "Absent"
        dialog.set_session("recording.mp4", [race], {}, final_status="conflicting")
        assert "Provisional" in renders[-1][1]
        assert not dialog._difference_button.isVisible()
    finally:
        dialog.close()
        app.processEvents()
