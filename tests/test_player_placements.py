"""Player identities, correction persistence, and both UI entry points."""
from datetime import datetime
import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QInputDialog, QLineEdit, QPushButton

from mktracker.match_record import (
    FinalStandings, MatchRecord, MatchSettingsRecord, PlayerPlacement, RaceRecord, TeamGroup,
)
from mktracker.player_placements import (
    Placement, PlacementRace, PlayerCorrection, change_player_name, live_placement_races, load_player_corrections,
    placement_players, save_player_corrections, video_placement_races,
)
from mktracker.results_table import corrected_match_record, recording_standings
from mktracker.table_generator import _build_clans, generate_table, render_standings_table
from mktracker.team_tags import load_team_tags
from mktracker.ui.main_window import MainWindow
from mktracker.ui.match_history import _TableImageCard
from mktracker.ui.player_placements import PlayerPlacementsDialog
from mktracker.video_analysis import scan_team_layout
from mktracker.video_timeline import VideoRace, VideoTimeline


def test_identity_keeps_placement_through_substitution_and_return(tmp_path):
    others = tuple(Placement(rank, f"Racer {rank}") for rank in range(2, 13))
    races = [
        PlacementRace(1, "Course", (Placement(1, "Sarrah"), *others), (), 12),
        PlacementRace(2, "Course", (Placement(1, "CPU Luigi"), *others), (), 12),
        PlacementRace(3, "Course", others[:5], (), 12),
    ]
    players = placement_players(races, {})
    sarah = next(player for player in players if player.name == "Sarrah")
    assert sarah.possible_disconnect(races[1])
    assert not sarah.possible_disconnect(races[2])
    corrections, overlap = change_player_name(players, {}, sarah.identity, "Sarah")
    assert overlap is None
    path = tmp_path / "player_identities.json"
    save_player_corrections(path, corrections)

    later = PlacementRace(4, "Course", (Placement(11, "Sarah"),), (), 12)
    updated = placement_players([*races, later], load_player_corrections(path))
    renamed = next(player for player in updated if player.name == "Sarah")
    assert renamed.identity == sarah.identity
    assert {number: result.rank for number, result in renamed.results.items()} == {1: 1, 4: 11}
    assert next(player for player in updated if player.name == "CPU Luigi").results.keys() == {2}


def test_similar_people_seen_together_keep_independent_identities():
    race = PlacementRace(1, "Course", (Placement(1, "Anna"), Placement(2, "Anne", "Anna")), (), None)
    players = placement_players([race], {})
    assert [player.name for player in players] == ["Anna", "Anne"]
    with pytest.raises(ValueError, match="different player"):
        change_player_name(players, {}, players[0].identity, "Anne", combine=True)


def test_one_off_ocr_spelling_follows_the_player_when_rank_changes():
    races = [PlacementRace(number, "Course", (Placement(rank, name),), (), 24)
             for number, rank, name in ((1, 18, "RainbovvRacer"), (2, 2, "RainbowRacer"),
                                         (3, 11, "RainbowRacer"))]
    player, = placement_players(races, {})
    assert player.name == "RainbowRacer"
    assert [result.rank for result in player.results.values()] == [18, 2, 11]
    assert player.inferred_races == {1}
    assert player.aliases == {"rainbowracer"}


def test_similar_names_can_swap_finishing_places_without_being_merged():
    first = (Placement(2, "RainbowRacer"), Placement(18, "RainbovvRacer"))
    second = (Placement(2, "RainbovvRacer"), Placement(18, "RainbowRacer"))
    races = [PlacementRace(1, "Course", first, (), 24), PlacementRace(2, "Course", second, (), 24)]
    players = placement_players(races, {})
    assert {player.name: [result.rank for result in player.results.values()] for player in players} == {
        "RainbowRacer": [2, 18], "RainbovvRacer": [18, 2],
    }


def test_ambiguous_spelling_stays_separate_even_when_the_rank_matches():
    anchors = (Placement(2, "NorthstarAce"), Placement(18, "NorthstarIce"))
    races = [PlacementRace(number, "Course", anchors, (), 24) for number in (1, 2)]
    races.append(PlacementRace(3, "Course", (Placement(2, "NorthstarOce"),), (), 24))
    players = placement_players(races, {})
    assert len(players) == 3
    assert all(not player.inferred_races for player in players)


def test_spacing_variants_link_unless_the_same_board_shows_both_names():
    races = [PlacementRace(1, "Course", (Placement(3, "TC Typhoeus"),), (), None),
             PlacementRace(2, "Course", (Placement(7, "TcTyphoeus"),), (), None)]
    player, = placement_players(races, {})
    assert player.results.keys() == {1, 2}

    races.append(PlacementRace(3, "Course", (Placement(3, "TC Typhoeus"), Placement(7, "TcTyphoeus")), (), None))
    assert len(placement_players(races, {})) == 2


def test_full_recording_uses_preview_matches_without_duplicate_roster_rows():
    first = [Placement(rank, f"Racer {rank}") for rank in range(1, 13)]
    second = [*first[:-1], Placement(12, "TC Typhoeus", preview="TcTyphoeus")]
    timeline = VideoTimeline("game.mp4", 100, 0, 300, [
        VideoRace(0, placements=[[row.rank, row.name] for row in first],
                  preview_players=[row.name for row in first]),
        VideoRace(90, placements=[[row.rank, row.name] for row in second],
                  preview_players=["TcTyphoeus", "Noise", "Racer 3"],
                  placement_evidence={"12": {"preview_match": "TcTyphoeus"}}),
    ])
    races = video_placement_races(timeline)
    players = placement_players(races, {})
    assert races[1].complete
    assert {player.name for player in players} == {row.name for row in first + second}
    assert next(player for player in players if player.name == "Racer 12").possible_disconnect(races[1])


def test_preview_only_transcriptions_disappear_when_full_results_arrive():
    placements = tuple(Placement(rank, f"Racer {rank}") for rank in range(1, 13))
    races = [PlacementRace(1, "Course", placements, ("Preview only",), 12),
             PlacementRace(2, "Course", (), ("Preview only",), 12)]
    assert any(player.name == "Preview only" for player in placement_players(races, {}))
    races[1] = PlacementRace(2, "Course", placements, ("Preview only",), 12)
    assert all(player.name != "Preview only" for player in placement_players(races, {}))


def test_repeated_preview_links_recurring_team_tag_misreads():
    roster = ("ArΣKod",)
    names = ["ArZKod", "ArE Kod", "ArΣKod", "ArZKod", "ArE Kod"]
    races = [PlacementRace(number, "Course", (Placement(number, name, preview="ArΣKod"),), roster, 12)
             for number, name in enumerate(names, 1)]
    player, = placement_players(races, {})
    assert player.name == "ArΣKod"
    assert set(player.results) == {1, 2, 3, 4, 5}
    assert player.inferred_races == {1, 2, 4, 5}

    separate = PlacementRace(6, "Course", (Placement(1, "ArZKod", preview="ArΣKod"),
                             Placement(2, "ArΣKod", preview="ArΣKod")), roster, 12)
    assert len(placement_players([*races, separate], {})) == 3


def test_truncated_read_uses_a_unique_alternate_from_the_same_scoreboard_row():
    races = [PlacementRace(number, "Course", (Placement(rank, "Vy² Will"),), (), 12)
             for number, rank in ((1, 3), (2, 11))]
    races.append(PlacementRace(3, "Course", (Placement(12, "Vy", alternatives=("Vy² Will",)),), (), 12))
    player, = placement_players(races, {})
    assert player.results[3].rank == 12
    assert player.inferred_races == {3}

    races.append(PlacementRace(4, "Course", (Placement(1, "Vy² Will"),
                              Placement(12, "Vy", alternatives=("Vy² Will",))), (), 12))
    assert len(placement_players(races, {})) == 2


def test_same_roster_with_24_player_evidence_keeps_twelve_visible_rows_partial():
    board = [[rank, f"Racer {rank}"] for rank in range(1, 25)]
    timeline = VideoTimeline("game.mp4", 100, 0, 300, [
        VideoRace(0, placements=board),
        VideoRace(90, placements=board[:12], preview_players=[row[1] for row in board[:12]]),
    ])
    assert not video_placement_races(timeline)[1].complete


def test_combining_spellings_requires_confirmation_and_survives_new_results():
    races = [PlacementRace(1, "Course", (Placement(1, "Arien"),), (), None),
             PlacementRace(2, "Course", (Placement(2, "Ariel"),), (), None)]
    players = placement_players(races, {})
    assert change_player_name(players, {}, players[0].identity, "Ariel") == ({}, "Ariel")
    corrections, _ = change_player_name(players, {}, players[0].identity, "Ariel", combine=True)
    assert len(placement_players(races, corrections)) == 1

    # A later board with both spellings contradicts the identity assignment.
    direct_conflict = PlacementRace(3, "Course", (Placement(1, "Arien"), Placement(2, "Ariel")), (), None)
    players = placement_players([*races, direct_conflict], corrections)
    assert players[0].results.keys() == {1, 2}
    assert players[0].ambiguous_races == {3}
    assert [player.results[3].rank for player in players if player.uncertain] == [1, 2]


def test_video_splits_partial_top_page_from_full_result_and_links_ocr_variant():
    first = VideoRace(0, placements=[[1, "Harriet"]])
    partial = VideoRace(90, placements=[[rank, f"Racer {rank}"] for rank in range(1, 13)])
    third = VideoRace(180, placements=[[5, "Harriet"]], placement_evidence={"5": {"raw_name": "Harnet"}})
    fourth = VideoRace(270, placements=[[4, "Harnet"]])
    races = video_placement_races(VideoTimeline("game.mp4", 100, 0, 400, [first, partial, third, fourth]))
    players = placement_players(races, {})
    harriet = next(player for player in players if player.name == "Harriet")
    assert harriet.results.keys() == {1, 3, 4}
    assert not harriet.possible_disconnect(races[1])


def test_recording_marks_possible_departure_on_complete_board():
    timeline = VideoTimeline("game.mp4", 100, 0, 300, [
        VideoRace(0, placements=[[1, "Harriet"]]),
        VideoRace(90, placements=[[rank, f"Racer {rank}"] for rank in range(1, 25)]),
        VideoRace(180, placements=[[23, "Harriet"]]),
    ])
    races = video_placement_races(timeline)
    harriet = placement_players(races, {})[0]
    assert harriet.possible_disconnect(races[1])
    assert not harriet.possible_disconnect(races[2])


def test_name_corrections_survive_timeline_cache_version_change(monkeypatch):
    import mktracker.video_timeline as video_timeline

    timeline = VideoTimeline("game.mp4", 100, 0, 300)
    old_cache = timeline.cache_path
    edits = timeline.player_corrections_path
    monkeypatch.setattr(video_timeline, "FRAME_GEOMETRY_VERSION", "different")
    assert timeline.cache_path != old_cache
    assert timeline.player_corrections_path == edits


def _click_placements(container):
    next(button for button in container.findChildren(QPushButton)
         if button.text() == "Player Placements…").click()


def _matrix(table):
    return [[table.item(row, column).text() for column in range(table.columnCount())]
            for row in range(table.rowCount())]


def test_table_totals_use_the_room_size_and_skip_partial_results():
    app = QApplication.instance() or QApplication([])
    dialog = PlayerPlacementsDialog(None)
    try:
        races = [PlacementRace(number, "Course", tuple(Placement(rank, "Ariel" if rank == 12 else f"Player {rank}")
                                                      for rank in range(1, size + 1)), (), size)
                 for number, size in ((1, 12), (2, 24))]
        races.append(PlacementRace(3, "Course", (Placement(1, "Ariel"),), (), 12))
        dialog.set_session(None, "Test match", races)
        assert next(row for row in _matrix(dialog.table) if row[0] == "Ariel") == ["Ariel", "7", "12", "12", "1"]
        assert "2 of 3 races" in dialog.table.horizontalHeaderItem(1).toolTip()
    finally:
        dialog.close()


def test_live_placements_edits_and_clears_team_tags_without_race_results(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    dialog = PlayerPlacementsDialog(None)
    edits = iter([("Comets", "Orbits"), ("", "Orbits")])

    def save_tags(editor):
        for field, text in zip(editor.findChildren(QLineEdit), next(edits)):
            field.setText(text)
        buttons = editor.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.StandardButton.Save).click()
        return editor.result()

    monkeypatch.setattr(QDialog, "exec", save_tags)
    try:
        path = tmp_path / "player_identities.json"
        dialog.set_session(path, "Live match", [], team_rule="Two Teams")
        dialog.show()
        assert dialog.rename_teams.isVisible()
        dialog.rename_teams.click()
        assert load_team_tags(tmp_path, "Two Teams") == {"red": "Comets", "blue": "Orbits"}
        dialog.rename_teams.click()
        assert load_team_tags(tmp_path, "Two Teams") == {"blue": "Orbits"}
        dialog.set_session(path, "FFA match", [], team_rule="No Teams")
        assert not dialog.rename_teams.isVisible()
    finally:
        dialog.close()


def test_team_table_applies_name_to_tagged_and_flat_rows(tmp_path):
    settings = MatchSettingsRecord("150cc", "2 Teams", "Normal", "No COM", 12, "10 seconds")
    race = RaceRecord(1, "Acorn Heights", [], placements=[
        PlayerPlacement(1, "TC Typhoeus"), PlayerPlacement(2, "AR Typhoeus"),
    ])
    tc = PlayerPlacement(1, "Typhoeus", 85)
    ar = PlayerPlacement(2, "Typhoeus", 73)
    standings = FinalStandings("two_teams", [
        PlayerPlacement(1, "TcTyphoeus", 85), PlayerPlacement(2, "ArTyphoeus", 73),
    ], [TeamGroup("Red", 85, True, [tc], tag="TC"), TeamGroup("Blue", 73, False, [ar], tag="AR")])
    record = MatchRecord("live", datetime.now().isoformat(), None, settings, [race], final_standings=standings)
    players = placement_players(live_placement_races(record), {})
    target = next(player for player in players if player.name == "TC Typhoeus")
    corrections, _ = change_player_name(players, {}, target.identity, "Ty")
    save_player_corrections(tmp_path / "player_identities.json", corrections)

    updated = corrected_match_record(record, tmp_path).final_standings
    assert [(row.name, row.score) for row in updated.players] == [("Ty", 85), ("ArTyphoeus", 73)]
    assert [team.players[0].name for team in updated.teams] == ["Ty", "Typhoeus"]
    assert standings.teams[0].players[0].name == "Typhoeus"


def test_renaming_an_old_override_preserves_its_saved_final_card_name(tmp_path):
    settings = MatchSettingsRecord("150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds")
    race = RaceRecord(1, "Acorn Heights", [], placements=[PlayerPlacement(1, "p★")])
    optik = PlayerPlacement(1, "optik", 108)
    standings = FinalStandings("two_teams", [optik], [TeamGroup("Blue", 108, True, [optik], color="blue")])
    record = MatchRecord("live", datetime.now().isoformat(), None, settings, [race], final_standings=standings)
    identity = "name:p★"
    old = {identity: PlayerCorrection("optik", ("p★",))}
    players = placement_players(live_placement_races(record), old)
    corrections, _ = change_player_name(players, old, identity, "Д optik")
    save_player_corrections(tmp_path / "player_identities.json", corrections)

    updated = corrected_match_record(record, tmp_path).final_standings
    assert updated.players == [PlayerPlacement(1, "Д optik", 108)]
    assert updated.teams[0].color == "blue"
    assert updated.teams[0].points == 108


@pytest.mark.parametrize("colors", [
    ("red", "blue"), ("red", "blue", "yellow"), ("red", "blue", "yellow", "green"),
])
def test_recording_team_table_uses_observed_format_and_scores_complete_color_boards(colors):
    board = tuple(Placement(rank, f"Player {rank}") for rank in range(1, 13))
    assignments = tuple((row.rank, colors[(row.rank - 1) % len(colors)]) for row in board)
    swapped = ((1, colors[1]), (2, colors[0]), *assignments[2:])
    races = [PlacementRace(1, "Course", board, (), 12, assignments),
             PlacementRace(2, "Course", board, (), 12, swapped),
             PlacementRace(3, "Course", board, (), 12, assignments[:-1])]
    standings, count = recording_standings(races, {})
    assert count == 2
    assert [group.color for group in standings.teams] == list(colors)
    assert sum(group.points for group in standings.teams) == 164
    assert all(group.tag is None for group in standings.teams)
    assert [next(row.score for row in group.players if row.name == "Player 1")
            for group in standings.teams[:2]] == [15, 15]


def test_recording_table_shows_corroborated_tags_separately_from_player_names():
    names = ["Vy² Cin", "Vy²Ruru", "Vy Blaze", "Vy² Foo", "Vy²Ken", "Vy² Travis",
             "Tc ivangc", "TC★Veko", "Tc JDC", "TcTyphoeus", "Tc Tanjiro", "Tc Z.Z"]
    placements = tuple(Placement(rank, name) for rank, name in enumerate(names, 1))
    colors = tuple((rank, "red" if rank <= 6 else "blue") for rank in range(1, 13))
    races = [PlacementRace(1, "Course", placements, (), 12, colors)]
    players = placement_players(races, {})
    player = next(player for player in players if player.name == "Vy² Cin")
    corrections, _ = change_player_name(players, {}, player.identity, "Cinna")
    standings, count = recording_standings(races, corrections)

    assert count == 1
    assert [(team.tag, team.points) for team in standings.teams] == [("Vy²", 61), ("Tc", 21)]
    assert standings.players[0].name == "Cinna"
    assert standings.players[1].name == "Vy²Ruru"
    red, blue = _build_clans(standings)
    assert [row["name"] for row in red.players] == ["Cinna", "Ruru", "Vy Blaze", "Foo", "Ken", "Travis"]
    assert [row["name"] for row in blue.players] == ["ivangc", "★Veko", "JDC", "Typhoeus", "Tanjiro", "Z.Z"]


def test_cached_recording_backfills_team_colors_without_rereading_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "cached.mp4"
    source.touch()
    timeline = VideoTimeline.create(str(source), 10)
    board = [[rank, f"Racer {rank}"] for rank in range(1, 13)]
    timeline.races = [VideoRace(0, results=1, placements=board, preview_players=[row[1] for row in board])]
    timeline.complete = True
    timeline.save()
    frames = [np.full((2, 2, 3), value, dtype=np.uint8) for value in (1, 1, 2)]
    reads = []
    colors = {rank: "red" if rank <= 6 else "blue" for rank in range(1, 13)}

    class Capture:
        def isOpened(self):
            return True

        def release(self):
            pass

    def read_grid(frame, *, rank_only):
        assert rank_only
        reads.append(int(frame[0, 0, 0]))
        return {"team_colors": colors}

    monkeypatch.setattr("mktracker.video_analysis.cv2.VideoCapture", lambda _source: Capture())
    monkeypatch.setattr("mktracker.video_analysis._at_analysis_size", lambda frame: frame)
    monkeypatch.setattr("mktracker.video_analysis._sample_window",
                        lambda *_args, **_kwargs: enumerate(frames))
    monkeypatch.setattr("mktracker.video_analysis.read_team_grid_for_model", read_grid)
    monkeypatch.setattr("mktracker.video_analysis.NameModelReader.color_available", lambda: True)
    assert scan_team_layout(timeline)
    saved = VideoTimeline.load(str(source), 10)
    assert reads == [1, 2]
    assert saved.races[0].placements == board
    assert saved.races[0].team_colors == {str(rank): color for rank, color in colors.items()}
    assert not saved.needs_team_scan


def test_live_and_recorded_tables_save_edits_and_follow_independent_results(tmp_path, monkeypatch, stub_fonts):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MainWindow, "_start_video_analysis", lambda *_a, **_k: None)
    monkeypatch.setattr("mktracker.ui.main_window.enumerate_sources", lambda: [])
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    settings = MatchSettingsRecord("150cc", "No Teams", "Normal", "No COM", 12, "10 seconds")
    match_dir = tmp_path / "matches" / "live"
    started = datetime.now()
    record = MatchRecord("live", started.isoformat(), None, settings,
                         [RaceRecord(1, "Acorn Heights", [], placements=[PlayerPlacement(2, "Arien")])],
                         final_standings=FinalStandings("no_teams", [PlayerPlacement(1, "Arien", 82)]))
    record.save(match_dir)
    stored_png = match_dir / "table.png"
    original_png = generate_table(record)
    stored_png.write_bytes(original_png)
    rendered_live = []
    rendered_video = []
    rendered_rules = []

    def live_image(match):
        rendered_live.append(match.final_standings.players[0])
        return generate_table(match)

    def video_image(standings, *args, **kwargs):
        rendered_video.append(standings.players)
        rendered_rules.append(standings)
        assert kwargs["points_heading"] == "Total Points"
        return render_standings_table(standings, *args, **kwargs)

    monkeypatch.setattr("mktracker.state_machine.generate_table", live_image)
    monkeypatch.setattr("mktracker.ui.match_history.render_standings_table", video_image)
    window._state_machine._match_dir = match_dir
    window._state_machine._match_started_at = started

    video = tmp_path / "game.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    writer.write(np.full((180, 320, 3), 140, np.uint8))
    writer.release()
    timeline = VideoTimeline.create(str(video), 0.1)
    timeline.races = [VideoRace(0.0, "Peach Stadium", placements=[[5, "Arien"]])]
    timeline.complete = True
    timeline.save()

    def rename(dialog, name):
        monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: (name, True))
        dialog.table.setCurrentCell(0, 0)
        dialog.rename.click()

    try:
        _click_placements(window._live_view_tab)
        live = window._live_placements
        assert _matrix(live.table) == [["Arien", "—", "2"]]
        rename(live, "Live Ariel")
        saved = match_dir / "player_identities.json"
        assert next(iter(load_player_corrections(saved).values())).name == "Live Ariel"
        window._live_runner.command(lambda: None).result(timeout=5)
        assert rendered_live == [PlayerPlacement(1, "Live Ariel", 82)]
        assert stored_png.read_bytes() != original_png
        assert MatchRecord.load(match_dir).races[0].placements[0].name == "Arien"
        assert MatchRecord.load(match_dir).final_standings.players[0].name == "Arien"
        window._main_tabs.setCurrentWidget(window._history_view)
        live_card = window._history_view.findChild(_TableImageCard)
        assert live_card is not None
        live_card._copy_btn.click()
        assert app.clipboard().pixmap().toImage() == live_card._full_pixmap.toImage()
        record.races.append(RaceRecord(2, "Peach Stadium", [], placements=[PlayerPlacement(1, "Live Ariel")]))
        record.save(match_dir)
        window._refresh_live_placements()
        assert _matrix(live.table) == [["Live Ariel", "—", "2", "1"]]
        live.close()

        assert window.open_video(str(video))
        window._review_table_btn.click()
        table_dialog = window._recording_table
        assert table_dialog.isVisible()
        assert "0 of 1 races" in table_dialog._caption.text()
        _click_placements(window._video_review_tab)
        review = window._review_placements
        assert _matrix(review.table) == [["Arien", "—", "5"]]
        rename(review, "Video Ariel")
        assert _matrix(review.table) == [["Video Ariel", "—", "5"]]
        assert VideoTimeline.load(str(video), .1).races[0].placements == [[5, "Arien"]]
        board = [[rank, "Arien" if rank == 7 else f"Racer {rank}"] for rank in range(1, 13)]
        timeline.races.append(VideoRace(.05, "Faraway Oasis", placements=board,
                                        preview_players=[row[1] for row in board]))
        timeline.save()
        window._on_video_progress(timeline)
        assert ["Video Ariel", "6", "5", "7"] in _matrix(review.table)
        assert "1 of 2 races" in table_dialog._caption.text()
        assert PlayerPlacement(7, "Video Ariel", 6) in rendered_video[-1]
        assert sum(row.score for row in rendered_video[-1]) == 82
        card = table_dialog._scroll.widget()
        assert isinstance(card, _TableImageCard)
        card._copy_btn.click()
        assert not app.clipboard().pixmap().isNull()
        timeline.races[1].team_colors = {str(rank): "red" if rank <= 6 else "blue" for rank in range(1, 13)}
        timeline.save()
        window._on_video_progress(timeline)
        assert "Two Teams" in table_dialog._caption.text()
        assert [(team.name, team.points) for team in rendered_rules[-1].teams] == [("Red", 61), ("Blue", 21)]
        assert PlayerPlacement(7, "Video Ariel", 6) in rendered_rules[-1].teams[1].players
        index = next(index for index, row in enumerate(_matrix(review.table)) if row[0] == "Video Ariel")
        review.table.setCurrentCell(index, 0)
        monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("Video Aria", True))
        review.rename.click()
        assert PlayerPlacement(7, "Video Aria", 6) in rendered_video[-1]
        window._review_mode_combo.setCurrentText("Time Trial")
        assert review.table.rowCount() == 0
        assert not window._review_table_btn.isEnabled()
        window._review_mode_combo.setCurrentText("Custom Room")
        assert ["Video Aria", "6", "5", "7"] in _matrix(review.table)

        other_video = tmp_path / "other.mp4"
        other_video.write_bytes(video.read_bytes())
        other_timeline = VideoTimeline.create(str(other_video), .1)
        other_timeline.races = [VideoRace(0, placements=[[9, "Arien"]])]
        other_timeline.complete = True
        other_timeline.save()
        assert window.open_video(str(other_video))
        assert _matrix(review.table) == [["Arien", "—", "9"]]
        assert "other.mp4" in table_dialog._caption.text()
        assert not isinstance(table_dialog._scroll.widget(), _TableImageCard)
        assert not review.rename.isEnabled()
        assert window.open_video(str(video))
        assert ["Video Aria", "6", "5", "7"] in _matrix(review.table)
        assert _matrix(live.table) == [["Live Ariel", "—", "2", "1"]]
    finally:
        window.close()
        app.processEvents()
