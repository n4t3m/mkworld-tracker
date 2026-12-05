"""Exercise automatic roster-change inference and its recorded evidence."""
from copy import deepcopy

import numpy as np

from mktracker.player_placements import PlayerCorrection, save_player_corrections
from mktracker import video_roster_scores
from mktracker.recording_score import score_recording
from mktracker.video_roster import roster_events
from mktracker.video_timeline import VideoRace, VideoTimeline


def _timeline(*players: str) -> VideoTimeline:
    timeline = VideoTimeline("recording.mp4", 0, 0, 100, complete=True, rules_race_count=12)
    roster = [f"Racer {number:02}" for number in range(1, 12)]
    for number, player in enumerate(players, 1):
        names = [*roster, player]
        timeline.races.append(VideoRace(
            number * 6, results=number * 6 + 3,
            placements=[[rank, name] for rank, name in enumerate(names, 1)],
            preview_players=names,
            placement_evidence={str(rank): {"frames": 3, "agreement": 1} for rank in range(1, 13)},
            team_colors={str(rank): "blue" if rank > 6 else "red" for rank in range(1, 13)},
        ))
    return timeline


def _score(timeline, race, points):
    board = timeline.races[race - 1]
    timeline.roster_scores[str(race)] = {"12": {
        "points": points, "seconds": board.results + 1, "frames": 3,
        "anchor": board.results, "name": board.placements[-1][1], "color": "blue",
    }}


def test_cpu_takeover_substitute_and_coverage_use_independent_scores():
    timeline = _timeline("Ly Maximus", "Swoop", *(["Ly Bert"] * 10))
    _score(timeline, 1, 10)
    _score(timeline, 2, 11)
    _score(timeline, 3, 1)
    original = deepcopy(timeline)
    events = roster_events(timeline, {"name:ly maximus": PlayerCorrection("Maximus", ("ly maximus",))})
    assert [event.label for event in events] == [
        "Likely CPU takeover · Maximus → Swoop",
        "Likely substitute · Swoop → Ly Bert",
    ]
    assert events[0].seconds == timeline.races[1].results + 1
    assert "carried over 10 points" in events[0].evidence
    assert "started at zero" in events[1].evidence
    score = score_recording(timeline, {})
    assert (score.recorded_points, score.expected_points) == (984, 984)
    assert timeline == original


def test_rejoin_needs_score_evidence_and_matching_team():
    timeline = _timeline("Ly Maximus", "Swoop", "Ly Maximus")
    _score(timeline, 1, 10)
    _score(timeline, 2, 11)
    assert roster_events(timeline)[-1].label.startswith("Possible rejoin")
    _score(timeline, 3, 12)
    assert roster_events(timeline)[-1].label.startswith("Likely rejoin")
    timeline.races[-1].team_colors["12"] = "red"
    assert all(event.label.startswith("Possible") for event in roster_events(timeline)[1:])


def test_npc_spelling_alone_does_not_prove_a_disconnect_or_bridge_missing_board():
    timeline = _timeline("Ly Maximus", "Swoop", "Ly Bert")
    _score(timeline, 1, 10)
    _score(timeline, 2, 21)
    assert roster_events(timeline)[0].label.startswith("Possible CPU takeover")
    timeline.races[1].results = None
    assert roster_events(timeline) == []
    score = score_recording(timeline, {})
    assert (score.recorded_points, score.expected_points) == (164, 984)


def test_low_agreement_tag_fragment_is_not_a_substitute():
    timeline = _timeline("Vy² Will", "Vy", "Vy² Will")
    timeline.races[1].placement_evidence["12"]["alternatives"] = ["Vy² Will"]
    timeline.races[1].placement_evidence["12"]["agreement"] = .45
    assert roster_events(timeline) == []


def test_old_scores_cannot_prove_a_changed_board():
    timeline = _timeline("Ly Maximus", "Swoop")
    _score(timeline, 1, 10)
    _score(timeline, 2, 11)
    assert roster_events(timeline)[0].label.startswith("Likely")
    timeline.races[1].results += 1
    assert roster_events(timeline)[0].label.startswith("Possible")


def test_score_scan_rejects_duplicate_and_tied_reads_and_preserves_saved_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "recording.mp4"
    source.touch()
    timeline = VideoTimeline.create(str(source), 100)
    timeline.complete = True
    timeline.races = _timeline("Ly Maximus", "Swoop").races
    save_player_corrections(timeline.player_corrections_path, {
        "name:ly maximus": PlayerCorrection("Maximus", ("ly maximus",)),
    })
    edits = timeline.player_corrections_path.read_bytes()
    races = deepcopy(timeline.races)

    class Capture:
        def isOpened(self):
            return True

        def release(self):
            pass

    def sample(_capture, start, *_args, **_kwargs):
        values = (10, 10) if start < 15 else (11, 21, 12, 22)
        for index, value in enumerate(values):
            yield start + index / 2, np.array([value], dtype=np.uint8)

    monkeypatch.setattr(video_roster_scores.cv2, "VideoCapture", lambda _source: Capture())
    monkeypatch.setattr(video_roster_scores, "_sample_window", sample)
    monkeypatch.setattr(video_roster_scores, "_at_analysis_size", lambda frame: frame)
    monkeypatch.setattr(video_roster_scores, "_score_rows", lambda frame, _ranks: {12: int(frame[0]) % 10 + 10})
    monkeypatch.setattr(video_roster_scores.NameModelReader, "color_available", lambda: True)
    assert video_roster_scores.needs_roster_score_scan(timeline)
    assert video_roster_scores.scan_roster_scores(timeline)
    assert not video_roster_scores.needs_roster_score_scan(timeline)
    assert not timeline.roster_scores
    restored = VideoTimeline.load(str(source), 100)
    assert restored.races == races
    assert restored.player_corrections_path.read_bytes() == edits
