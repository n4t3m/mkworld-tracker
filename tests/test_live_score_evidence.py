from dataclasses import replace
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from mktracker import state_machine as live
from mktracker.detection.match_results_model import read_final_standings_rows
from mktracker.live_score_evidence import live_score_evidence, reconcile_live_race_names
from mktracker.match_record import MatchRecord, MatchSettingsRecord, PlayerPlacement, RaceDisconnect, RaceRecord
from mktracker.player_placements import PLAYER_CORRECTIONS_FILE, PlayerCorrection, save_player_corrections
from mktracker.results_table import match_table_record
from mktracker.team_scoring import MK_POINTS_11P, MK_POINTS_12P, local_final_standings, local_race_teams


@pytest.fixture
def final_evidence():
    names = ["Azusa", "Malex", "Xerneas", "Acing", "leb", "NoJ0hnz",
             "p★", "Д v", "Keiran", "Luna", "Phoenix", "Neon"]
    colors = ["red"] * 6 + ["blue"] * 6
    record = MatchRecord(
        "match", "2026-12-02T18:14:53", None,
        MatchSettingsRecord("150cc", "Two Teams", "Normal", "No COM", 2, "10 seconds"),
        [RaceRecord(
            number, "Course", names,
            placements=[PlayerPlacement(rank, name) for rank, name in enumerate(order, 1)],
            expected_players=12,
            result_evidence={str(rank): {"team_color": color} for rank, color in enumerate(colors, 1)},
        ) for number, order in enumerate([names, names[:6] + [names[7], names[6]] + names[8:]], 1)],
    )
    edits = {"optik": PlayerCorrection("optik", ("p★",)),
             "astral": PlayerCorrection("Astral", ("д v",))}
    rows = [(idx // 6, idx % 6, name, 2 * MK_POINTS_12P[idx]) for idx, name in enumerate(names)]
    tied_score = sum(MK_POINTS_12P[6:8])
    rows[6:8] = [(1, 0, "pk★", tied_score), (1, 1, "", tied_score)]
    return record, edits, rows


def test_final_identity_uses_names_to_break_score_ties(final_evidence):
    record, edits, rows = final_evidence
    evidence = live_score_evidence(record, edits)
    assert evidence is not None
    assert evidence.identify_final_rows(rows) is None

    rows[6] = (1, 0, "p★", rows[6][3])
    resolved = evidence.identify_final_rows(rows)
    assert resolved[6:8] == [(1, 0, "optik", rows[6][3]), (1, 1, "Astral", rows[7][3])]


def test_final_identity_uses_team_and_recognizes_unknown_spellings(final_evidence):
    record, edits, rows = final_evidence
    record.races[1] = replace(record.races[0], race_number=2)
    evidence = live_score_evidence(record, edits)
    rows[6:8] = [(1, 0, "pk★", 2 * MK_POINTS_12P[6]), (1, 1, "", 2 * MK_POINTS_12P[7])]
    resolved = evidence.identify_final_rows(rows)
    assert [row[2] for row in resolved[6:8]] == ["optik", "Astral"]

    rows[6] = (1, 0, "Azusa", rows[6][3])
    assert evidence.identify_final_rows(rows) is None


def test_competing_race_names_cannot_corroborate_final_scores(final_evidence):
    record, edits, _ = final_evidence
    race = record.races[0]
    race.placements[6:8] = [PlayerPlacement(7, "unknown"), PlayerPlacement(8, "unrecognizable")]
    assert live_score_evidence(record, edits) is None


def test_equal_team_total_does_not_override_conflicting_player_scores(final_evidence):
    record, edits, rows = final_evidence
    evidence = live_score_evidence(record, edits)
    first, second = rows[:2]
    rows[:2] = [(*first[:3], first[3] - 1), (*second[:3], second[3] + 1)]
    assert evidence.identify_final_rows(rows) is None


@pytest.fixture
def completed_race_spellings(final_evidence):
    record, _, _ = final_evidence
    first = record.races[0]
    reads = {3: ("Xernea", []), 4: ("Acin", ["Acing"])}
    placements = [replace(row, name=reads[row.place][0]) if row.place in reads else row
                  for row in first.placements]
    evidence = {rank: data.copy() for rank, data in first.result_evidence.items()}
    for rank, (name, spellings) in reads.items():
        evidence[str(rank)].update(status="review", ocr_name=name, spellings=spellings)
    colors = {int(rank): row["team_color"] for rank, row in evidence.items()}
    structured = local_race_teams([(row.place, row.name) for row in placements], colors, "Two Teams")
    _, teams, _ = live.race_fields_from_gemini(structured)
    last = replace(first, race_number=3, placements=placements, result_evidence=evidence, teams=teams)
    scores = [(index // 6, index % 6, name, 3 * MK_POINTS_12P[index])
              for index, name in enumerate(first.players)]
    return replace(record, settings=replace(record.settings, race_count=3),
                   races=[first, replace(first, race_number=2), last],
                   final_standings=local_final_standings(scores, "Two Teams", 12))


def test_completed_live_match_corrects_reviewed_spellings_and_preserves_the_evidence(completed_race_spellings):
    record = completed_race_spellings
    updated = reconcile_live_race_names(record)
    last = updated.races[-1]

    assert [row.name for row in last.placements[2:4]] == ["Xerneas", "Acing"]
    assert [row.name for row in last.teams[0].players[2:4]] == ["Xerneas", "Acing"]
    assert last.teams[0].points == record.races[-1].teams[0].points
    assert last.result_evidence["3"]["ocr_name"] == "Xernea"
    assert last.result_evidence["4"]["spellings"] == ["Acing"]
    assert last.result_evidence["3"]["session_match"]["verified_by"] == "final_scores"
    assert updated.final_standings == record.final_standings
    assert [row.name for row in record.races[-1].placements[2:4]] == ["Xernea", "Acin"]
    assert reconcile_live_race_names(updated) == updated


def test_completed_live_match_keeps_original_spellings_if_player_scores_disagree(completed_race_spellings):
    record = completed_race_spellings
    red = record.final_standings.teams[0]
    red.players[2] = replace(red.players[2], score=red.players[2].score + 1)
    red.players[3] = replace(red.players[3], score=red.players[3].score - 1)
    assert reconcile_live_race_names(record) is record


def test_completed_live_match_does_not_treat_a_changed_digit_as_a_spelling(completed_race_spellings):
    record = completed_race_spellings
    last = record.races[-1]
    last.placements[5] = replace(last.placements[5], name="NoJ1hnz")
    last.result_evidence["6"].update(status="review", spellings=["NoJ0hnz"])
    assert reconcile_live_race_names(record) is record


def test_disconnect_table_uses_display_edit_from_an_earlier_board(final_evidence, tmp_path):
    record, _, _ = final_evidence
    first, = record.races[:1]
    other_spelling = replace(first.placements[6], name="pt★")
    last = replace(first, race_number=3, placements=[
        *first.placements[:6], other_spelling, *first.placements[7:],
    ])
    short = replace(last, race_number=2, placements=last.placements[:11],
                    result_evidence={key: value for key, value in last.result_evidence.items() if key != "12"},
                    disconnect=RaceDisconnect(first.placements[-1].name, "blue"))
    rows = [(index // 6, index % 6, place.name,
             2 * MK_POINTS_12P[index] + (MK_POINTS_11P[index] if index < 11 else 0))
            for index, place in enumerate(last.placements)]
    record = replace(record, settings=replace(record.settings, race_count=3),
                     races=[first, short, last])
    edits = {"name:p★": PlayerCorrection("optik", ("p★",))}
    evidence = live_score_evidence(record, edits)
    assert evidence is not None
    resolved = evidence.identify_final_rows(rows)
    assert resolved is not None and resolved[6][2] == "optik"
    record = replace(record, final_standings=local_final_standings(resolved, "Two Teams", 12))
    save_player_corrections(tmp_path / PLAYER_CORRECTIONS_FILE, edits)
    table = match_table_record(record, tmp_path)
    assert table.final_standings is not None
    assert sum(row.score for row in table.final_standings.players) == 3 * 82
    assert {row.name: row.score for row in table.final_standings.players}["optik"] == 3 * MK_POINTS_12P[6]


def test_final_card_publishes_with_a_legacy_console_encoding(final_evidence, monkeypatch):
    record, _, rows = final_evidence
    roster = record.races[0].players
    rows = [(*row[:2], name, row[3]) for row, name in zip(rows, roster)]
    standings = local_final_standings(rows, "Two Teams", 12)
    assert standings is not None
    machine = live.GameStateMachine()
    calls = []
    monkeypatch.setattr(machine, "_save_match_record", lambda: calls.append("saved"))
    monkeypatch.setattr(machine, "_notify_match_ended", lambda: calls.append("notified"))
    with io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as console:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", console)
            machine._store_local_final_card(rows, standings, machine._match_seq, None)
    assert calls == ["saved", "notified"]


@pytest.mark.parametrize("retry", ["none", "contradictory", "resolved"])
def test_keyed_retry_requires_a_unique_final_identity(
    final_evidence, monkeypatch, tmp_path, retry,
):
    record, edits, rows = final_evidence
    record.save(tmp_path)
    save_player_corrections(tmp_path / PLAYER_CORRECTIONS_FILE, edits)
    machine = live.GameStateMachine()
    machine._race_result_model = SimpleNamespace(disabled=False)
    stored, fallback = [], []
    monkeypatch.setattr(machine, "_store_local_final_card", lambda *args: stored.append(args))
    monkeypatch.setattr(live, "request_match_results", lambda *args, **kwargs: fallback.append(args))
    roster = record.races[0].players
    retry_rows = [(*row[:2], name, row[3]) for row, name in zip(rows, roster)]
    if retry == "contradictory":
        first, second = retry_rows[:2]
        retry_rows[:2] = [(*first[:3], first[3] - 1), (*second[:3], second[3] + 1)]

    def detect(frame, **kwargs):
        return {"model_rows": retry_rows if frame.any() else rows}

    monkeypatch.setattr(live, "MatchResultDetector", lambda **kwargs: SimpleNamespace(detect=detect))
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    attempt = live._FinalCardRead(0, 0, 0, {hash(frame.tobytes())})
    if retry != "none":
        attempt.frames.put_nowait(np.ones_like(frame))
    attempt.frames.put_nowait(None)
    machine._read_keyed_final_card_model(
        frame, "Two Teams", roster, machine._match_seq, tmp_path, attempt=attempt,
    )
    assert attempt.done.is_set()
    assert fallback == []
    if retry == "resolved":
        assert len(stored) == 1
        assert [row[2] for row in stored[0][0][6:8]] == ["optik", "Astral"]
    else:
        assert stored == []


@pytest.mark.parametrize("header_error", [0, 1])
def test_two_team_card_checks_header_even_with_blank_names(header_error):
    frame = cv2.imread(str(Path(__file__).parent / "fixtures/match_results/12p-vod-final.jpg"))
    points = (93, 82, 81, 78, 74, 70, 98, 89, 86, 83, 81, 69)

    class Reader:
        def predict_crops(self, crops, *, width=None):
            if len(crops) == 2 and crops[0].shape[0] >= 90:
                return [(str(sum(points[:6]) + header_error), .99), (str(sum(points[6:])), .99)]
            if width == 64 and len(crops) == 12:
                return [(str(score), .99) for score in points]
            if len(crops) == 12:
                return [("", 0.)] + [(f"Player {index}", .99) for index in range(1, 12)]
            return [("", 0.)] * len(crops)

    observed = read_final_standings_rows(
        frame, teams="Two Teams", player_count=12, reader=Reader(), allow_missing_names=True,
    )
    if header_error:
        assert observed == []
    else:
        assert len(observed) == 12 and observed[0] == (0, 0, "", 93)
