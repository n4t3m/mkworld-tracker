"""Reader-boundary coverage for live, recorded and saved-screen operations."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from mktracker.detection.course_model import course_banner_crops, race_start_card_crop
from mktracker.detection.hud_position import HudPositionReader
from mktracker.detection.hud_rank_model import read_finish_rank
from mktracker.detection.match_results import MatchResultDetector
from mktracker.detection.name_model import NameModelReader
from mktracker.detection.player_reader import PlayerReader
from mktracker.detection.preview_roster import read_preview_names
from mktracker.detection.race_finish import RaceFinishDetector
from mktracker.detection.race_rank import RaceRankDetector
from mktracker.detection.track_select import TrackSelectDetector


FIXTURES = Path(__file__).parent / "fixtures"
PADDING = [(0, 0, 160, 40), (90, 10, 0, 0), (37, 83, 71, 23)]


@pytest.mark.parametrize("filename", ["finish_good.png", "bad_gameplay_lava.png", "finish_good_0418_04.png"])
def test_finish_and_rank_readers_follow_the_game_image(filename):
    frame = cv2.imread(str(FIXTURES / "race_finish" / filename))
    finish, rank = RaceFinishDetector(), RaceRankDetector()
    expected_finish, expected_crop = finish.is_active(frame), rank.detect(frame)
    for padding in PADDING:
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        assert finish.is_active(padded) == expected_finish
        actual = rank.detect(padded)
        assert (actual is None) == (expected_crop is None)
        if actual is not None:
            assert np.array_equal(actual, expected_crop)


@pytest.mark.parametrize("filename,expected", [("peach_stadium.png", "Peach Stadium"),
                                               ("bowsers_castle_24p.png", "Bowser's Castle")])
def test_model_course_reader_and_map_locator_follow_padding(filename, expected):
    if not NameModelReader.available():
        pytest.skip("No local dark checkpoint configured")
    frame = cv2.imread(str(FIXTURES / "track_select" / filename))
    crops = course_banner_crops(frame)
    assert crops
    for padding in PADDING:
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        assert TrackSelectDetector().detect(padded)["track_name"] == expected
        actual = course_banner_crops(padded)
        assert len(actual) == len(crops)
        assert all(np.array_equal(a, b) for a, b in zip(actual, crops))


def test_countdown_card_locator_follows_padding():
    frame = cv2.imread(str(FIXTURES / "video_analysis/race-start-course-card-24p.jpg"))
    crop = race_start_card_crop(frame)
    assert crop is not None
    for padding in PADDING:
        assert np.array_equal(race_start_card_crop(cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)), crop)


@pytest.fixture(scope="module")
def models():
    if not NameModelReader.color_available():
        pytest.skip("Optional local dark/color models are not configured")
    dark, color = NameModelReader(), NameModelReader(color=True)
    try:
        yield dark, color
    finally:
        dark.close()
        color.close()


@pytest.mark.parametrize("filename,expected_count", [("player_reader/race_01_players.png", 12),
                                                    ("track_select/peach_stadium.png", None)])
def test_model_roster_and_obscured_preview_follow_padding(models, filename, expected_count):
    dark, color = models
    roster = cv2.imread(str(FIXTURES / filename))
    preview = cv2.imread(str(FIXTURES / "video_analysis/preset-course.png"))
    names = PlayerReader(dark).read_players(roster, teams=True)
    preview_names = read_preview_names(preview, color)
    # Peach Stadium is an 18-player no-team room, not the 12-player war.
    # Its Japanese name may remain unknown; padding must preserve all reads.
    if expected_count is None:
        assert len(names) >= 16
    else:
        assert len(names) == expected_count
    assert any("azusa" in name.casefold() for name, _ in preview_names)
    for padding in PADDING:
        assert PlayerReader(dark).read_players(cv2.copyMakeBorder(roster, *padding, cv2.BORDER_CONSTANT),
                                              teams=True) == names
        assert read_preview_names(cv2.copyMakeBorder(preview, *padding, cv2.BORDER_CONSTANT), color) == preview_names


@pytest.mark.parametrize("filename,teams,count", [("match-standings-no-teams-8p-silver.png", "No Teams", 8),
                                                 ("12p-vod-final.jpg", "Two Teams", 12)])
def test_model_standings_follow_padding(models, filename, teams, count):
    detector = MatchResultDetector(*models)
    frame = cv2.imread(str(FIXTURES / "match_results" / filename))
    expected = detector.detect(frame, teams=teams, player_count=count, model_only=True)
    assert expected is not None and len(expected["results"]) == count
    for padding in PADDING:
        actual = detector.detect(cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT),
                                 teams=teams, player_count=count, model_only=True)
        assert actual == expected


def test_model_and_shape_finish_rank_follow_padding(models):
    frame = cv2.imread(str(FIXTURES / "race_finish/finish_good.png"))
    for padding in PADDING:
        assert read_finish_rank(cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT),
                                models[0], HudPositionReader()) == 1
