"""Full-scene alignment must preserve evidence across capture containers."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json

import cv2
import numpy as np
import pytest

from mktracker.frame_geometry import game_frame


FIXTURES = Path(__file__).parent / "fixtures"
FRAMES = [path for path in sorted(FIXTURES.rglob("*"))
          if path.suffix.lower() in {".png", ".jpg"}
          and (image := cv2.imread(str(path))) is not None
          and image.shape[0] >= 480 and 1.4 <= image.shape[1] / image.shape[0] <= 2]


@pytest.mark.parametrize("path", FRAMES, ids=lambda p: p.relative_to(FIXTURES).as_posix())
def test_capture_padding_preserves_full_scene(path):
    frame = cv2.imread(str(path))
    expected = game_frame(frame)
    for padding in [(0, 0, 160, 40), (90, 10, 0, 0), (37, 83, 71, 23)]:
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        actual = game_frame(padded)
        assert actual.shape == expected.shape
        assert np.array_equal(actual, expected)


def test_sparse_hud_and_black_frames_do_not_define_a_viewport():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert game_frame(frame) is frame
    frame[30:200, 100:400] = 255
    assert game_frame(frame) is frame


def test_alignment_is_idempotent():
    frame = cv2.imread(str(FIXTURES / "match_settings/12p-first-frame.jpg"))
    aligned = game_frame(frame)
    assert game_frame(aligned) is aligned


def test_aligned_frame_does_not_retain_another_frames_geometry():
    frame = cv2.imread(str(FIXTURES / "match_settings/12p-first-frame.jpg"))
    expected = game_frame(frame)
    padded = cv2.copyMakeBorder(frame, 90, 10, 160, 40, cv2.BORDER_CONSTANT)
    assert np.array_equal(game_frame(padded), expected)
    assert np.array_equal(game_frame(frame), expected)


@pytest.mark.parametrize("filename", ["race-results-colored-12p-vy-tags.jpg",
                                      "race-results-colored-4team-24p.jpg"])
@pytest.mark.parametrize("padding", [(0, 0, 160, 40), (90, 10, 0, 0), (37, 83, 71, 23)])
def test_result_grids_still_address_the_callers_screenshot(filename, padding, rank_ocr):
    from mktracker.detection.race_results import RaceResultDetector
    from mktracker.video_analysis import _colored_room_size

    frame = cv2.imread(str(FIXTURES / "video_analysis" / filename))
    detector = RaceResultDetector()
    reader = rank_ocr(range(1, 13))
    original = detector.detect(frame, teams=True, model_only=True, rank_only=True, color_model=reader)
    padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
    shifted = detector.detect(frame=padded, teams=True, model_only=True, rank_only=True, color_model=reader)
    assert original and shifted
    assert _colored_room_size(shifted) == _colored_room_size(original)
    assert len(original["row_centers"]) >= 4
    assert shifted["row_centers"] == {rank: center + padding[0]
                                       for rank, center in original["row_centers"].items()}
    original_x = [round(value * frame.shape[1]) for value in original["name_crop_x"]]
    shifted_x = [round(value * padded.shape[1]) for value in shifted["name_crop_x"]]
    assert shifted_x == [x + padding[2] for x in original_x]
    for rank, y in original["row_centers"].items():
        shifted_y = shifted["row_centers"][rank]
        assert np.array_equal(frame[y-24:y+36, original_x[0]:original_x[1]],
                              padded[shifted_y-24:shifted_y+36, shifted_x[0]:shifted_x[1]])


def test_old_coordinate_cache_is_preserved_but_not_reused(tmp_path, monkeypatch):
    from mktracker.video_timeline import VideoTimeline

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "gameplay.mp4"
    source.write_bytes(b"fixture identity")
    old = VideoTimeline.create(str(source), 30)
    old.complete = True
    old.analyzed_until = 30
    # Reproduce the unversioned identity used before frame alignment existed.
    identity = f"{old.source}|{old.size}|{old.modified_ns}"
    legacy = Path("video_timelines") / (hashlib.sha256(identity.encode()).hexdigest()[:20] + ".json")
    legacy.parent.mkdir()
    legacy.write_text(json.dumps(asdict(old)), encoding="utf-8")
    loaded = VideoTimeline.load(str(source), 30)
    assert not loaded.complete
    assert loaded.analyzed_until == 0
    assert legacy.is_file()
    loaded.save()
    assert loaded.cache_path != legacy
    assert VideoTimeline.load(str(source), 30) == loaded


def test_standalone_highlight_reader_preserves_in_place_grid_contract(monkeypatch):
    from mktracker.detection import dark_results

    frame = cv2.imread(str(FIXTURES / "video_analysis/race-results-dark-24p-highlighted-rank.jpg"))
    padded = cv2.copyMakeBorder(frame, 90, 10, 160, 40, cv2.BORDER_CONSTANT)
    result = {"type": "race", "results": [], "row_centers": {3: 290}}
    monkeypatch.setattr(dark_results, "read_highlighted_row", lambda _: (3, "Player", 99, 99))
    returned = dark_results.add_highlighted_row(result, padded)
    assert returned is result
    assert result["row_centers"] == {3: 290}
    assert result["highlighted_rank"] == 3
