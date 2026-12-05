"""Verify visible race gaps, local recovery, and final-card cross-checks."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from mktracker.player_placements import PlayerCorrection, save_player_corrections
from mktracker.recording_quality import recording_quality
from mktracker.video_analysis import _at_analysis_size
from mktracker.video_result_checks import read_final_team_totals
from mktracker.video_result_recovery import (
    _RecoveryReads, _merge_recovered, recover_missing_boards, retry_result_gaps,
)
from mktracker.video_timeline import VideoRace, VideoTimeline


def _full_race(start=0, *, count=12):
    rows = [[rank, f"Player {rank}"] for rank in range(1, count + 1)]
    return VideoRace(start, finish=start + 90, results=start + 98, placements=rows,
                     preview_players=[name for _, name in rows],
                     placement_evidence={str(rank): {"status": "confirmed"} for rank, _ in rows},
                     team_colors={str(rank): "red" if rank <= count // 2 else "blue"
                                  for rank, _ in rows})


def test_full_boards_can_still_disagree_with_the_games_final_score():
    races = [_full_race(start=190 * count) for count in range(12)]
    timeline = VideoTimeline("match.mp4", 0, 0, 2300, races, complete=True, results_check_key="checked",
                             rules_race_count=12)
    assert recording_quality(timeline, {}).status == "Ready to share"
    timeline.final_team_totals = {"red": 732, "blue": 241}
    report = recording_quality(timeline, {})
    assert report.status == "Final score differs"
    assert all(race.ready for race in report.races)
    assert "Blue 241" in report.score_note and "Blue 252" in report.score_note
    timeline.final_team_totals = {"red": 793, "blue": 273}
    assert recording_quality(timeline, {}).status == "Race count differs"


def test_library_distinguishes_missing_rows_teams_and_unresolved_identity():
    race = _full_race(100, count=24)
    race.placements.remove([17, "Player 17"])
    del race.team_colors["5"]
    race.placement_evidence["11"] = {"status": "conflict"}
    timeline = VideoTimeline("match.mp4", 0, 0, 250, [race], complete=True)
    report, = recording_quality(timeline, {}).races
    assert report.board_issue and report.missing_ranks == (17,)
    assert report.team_issue and report.missing_colors == (5,)
    assert report.identities == "1 to check" and report.unresolved_ranks == (11,)
    fixed = {"name:player 11": PlayerCorrection("Corrected", ("player 11",))}
    assert recording_quality(timeline, fixed).races[0].unresolved_ranks == ()


@pytest.mark.ocr_inference
def test_final_card_reader_extracts_team_scores_from_a_real_game_board():
    path = Path(__file__).parent / "fixtures" / "match_results" / "12p-vod-final.jpg"
    frame = _at_analysis_size(cv2.imread(str(path)))
    assert read_final_team_totals(frame, teams="Two Teams", room_size=12) == (
        {"red": 405, "blue": 518}, "final card",
    )
    blank = np.zeros_like(frame)
    assert read_final_team_totals(blank, teams="Two Teams", room_size=12) == ({}, "")


@pytest.mark.ocr_inference
def test_last_team_score_can_be_read_before_the_congratulations_card():
    path = Path(__file__).parent / "fixtures" / "match_results" / "team-score-panel-before-closing.jpg"
    frame = _at_analysis_size(cv2.imread(str(path)))
    assert read_final_team_totals(frame, teams="Two Teams", room_size=12) == (
        {"red": 533, "blue": 451}, "score panel",
    )


def test_retry_reads_only_affected_window_and_preserves_saved_name_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "match.mp4"
    source.touch()
    timeline = VideoTimeline.create(str(source), 400)
    timeline.complete = True
    first, second = _full_race(), _full_race(190)
    second.placements.pop()
    del second.team_colors["12"]
    timeline.races = [first, second]
    original = deepcopy(first)
    corrections = {"name:player 1": PlayerCorrection("Saved Name", ("player 1",))}
    save_player_corrections(timeline.player_corrections_path, corrections)
    untouched = timeline.player_corrections_path.read_bytes()
    windows = []

    class Capture:
        def isOpened(self):
            return True

        def release(self):
            pass

    def seek(_cap, start, end, **_kwargs):
        windows.append((start, end))
        for i in (1, 2, 3):
            yield start + i, np.full((2, 2, 3), i, dtype=np.uint8)

    result = {
        "type": "race",
        "results": [(1, "Bad New Name"), *[(rank, f"Player {rank}") for rank in range(2, 13)]],
        "result_format": "team",
        "team_colors": {rank: "red" if rank <= 6 else "blue" for rank in range(1, 13)},
    }
    prefix = "mktracker.video_result_recovery."
    monkeypatch.setattr(prefix + "cv2.VideoCapture", lambda *_args: Capture())
    monkeypatch.setattr(prefix + "_sample_window", seek)
    monkeypatch.setattr(prefix + "_at_analysis_size", lambda frame: frame)
    monkeypatch.setattr(prefix + "_read_result_frame", lambda *_args: result)
    monkeypatch.setattr(prefix + "NameModelReader.available", lambda: False)
    monkeypatch.setattr(prefix + "NameModelReader.color_available", lambda: False)
    retry_result_gaps(timeline)
    retry_result_gaps(timeline)
    assert windows == [(286, 298)]
    assert first == original
    assert second.placements[0] == [1, "Player 1"]
    assert second.placements[-1] == [12, "Player 12"]
    assert second.team_colors["12"] == "blue"
    assert timeline.player_corrections_path.read_bytes() == untouched
    assert recording_quality(timeline, corrections).races[1].ready


def test_recovery_corroborates_clan_glyphs_with_a_distinct_adjacent_roster():
    # These were the only surviving rows when the first October window's
    # glyph-review flags were treated as missing player identities.
    names = [(1, "Vy² Will"), (2, "ArΣ tsu"), (3, "ArΣlucario"),
             (4, "ArΣ Spider"), (7, "ArΣ NoDice"), (11, "VY² AG64")]
    roster = ["Vy² Will", "ArΣ tsu", "ArElucario", "ArΣ Spider", "ArΣNoDice", "Vy² AG64"]
    reads = _RecoveryReads([])
    for i in range(3):
        reads.add({"type": "race", "results": names, "glyph_reviews": {
            rank: {"needs_review": True} for rank, _ in names
        }}, 175.25 + i * .25, i)
    race = VideoRace(28.5)
    report, = recording_quality(VideoTimeline("october.mp4", 0, 0, 400, [race], complete=True), {}).races
    _merge_recovered(race, report, reads, adjacent_roster=roster)
    assert dict(race.placements) == {rank: name for (rank, _), name in zip(names, roster)}
    assert race.placement_evidence["3"]["raw_name"] == "ArΣlucario"
    assert race.placement_evidence["3"]["session_match"]["name"] == "ArElucario"


@pytest.mark.parametrize("rules_confirm_count", [False, True])
def test_missing_board_recovery_searches_only_the_combined_race_interval(tmp_path, monkeypatch, rules_confirm_count):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "match.mp4"
    source.touch()
    timeline = VideoTimeline.create(str(source), 800)
    timeline.complete = True
    combined = _full_race(190)
    combined.finish = 440
    combined.results = 448
    timeline.races = [_full_race(), combined, _full_race(500), _full_race(675)]
    timeline.lap_markers = [{"race_index": 1, "seconds": 423}]
    timeline.final_team_totals = {"red": 305, "blue": 105}
    if rules_confirm_count:
        timeline.rules_race_count = 5
        # The game dropped 10 points. Its score shortfall alone would be
        # less than the amount awarded in a full race.
        timeline.final_team_totals["blue"] -= 10
    saved = deepcopy(combined.placements)
    searched = []

    class Capture:
        def isOpened(self):
            return True

        def release(self):
            pass

    def recover(_cap, start, end, _race, *_args, **_kwargs):
        searched.append((start, end))
        found = _full_race(190)
        found.track = "Shy Guy Bazaar"
        return found

    prefix = "mktracker.video_result_recovery."
    monkeypatch.setattr(prefix + "cv2.VideoCapture", lambda *_args: Capture())
    monkeypatch.setattr(prefix + "NameModelReader.available", lambda: False)
    monkeypatch.setattr(prefix + "NameModelReader.color_available", lambda: False)
    monkeypatch.setattr(prefix + "_find_unreported_board", recover)
    monkeypatch.setattr(prefix + "_visible_finish_before", lambda *_args: 280)
    monkeypatch.setattr(prefix + "_visible_course_after", lambda *_args: (351, "Whistlestop Summit"))
    recover_missing_boards(timeline)
    assert searched == [(239.5, 402)]
    assert len(timeline.races) == 5
    assert timeline.races[1].track == "Shy Guy Bazaar"
    assert timeline.races[2].track == "Whistlestop Summit"
    assert timeline.races[2].placements == saved
    assert timeline.lap_markers[0]["race_index"] == 2
    assert bool(recording_quality(timeline, {}).score_note) is rules_confirm_count
