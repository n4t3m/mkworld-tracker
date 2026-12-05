"""Reader-boundary coverage for live, recorded and saved-screen operations."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from mktracker.detection.course_model import read_race_start_card_model
from mktracker.detection.hud_position import HudPositionReader
from mktracker.detection.hud_rank_model import read_finish_rank
from mktracker.detection.match_results import MatchResultDetector
from mktracker.detection.match_settings import MatchSettings, MatchSettingsDetector, _normalize_settings_card
from mktracker.detection.player_reader import PlayerReader
from mktracker.detection.preview_roster import read_preview_names
from mktracker.detection.race_finish import RaceFinishDetector
from mktracker.detection.race_rank import RaceRankDetector
from mktracker.detection.race_results import RaceResultDetector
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


@pytest.mark.parametrize("filename,box,expected", [
    ("acorn_heights_team_mode.png", (1398, 356, 1621, 395), "Acorn Heights"),
    ("airship_fortress.png", (1383, 355, 1637, 395), "Airship Fortress"),
    ("boo_cinema.png", (1416, 358, 1604, 393), "Boo Cinema"),
    ("cheep_cheep_falls.png", (1375, 355, 1646, 395), "Cheep Cheep Falls"),
    ("mario_bros_circuit.png", (1368, 358, 1653, 393), "Mario Bros. Circuit"),
    ("moo_moo_meadows.png", (1371, 356, 1649, 391), "Moo Moo Meadows"),
    ("peach_stadium.png", (1395, 357, 1625, 392), "Peach Stadium"),
    ("bowsers_castle_24p.png", (1389, 356, 1631, 392), "Bowser's Castle"),
    ("salty_salty_speedway.png", (1346, 355, 1674, 395), "Salty Salty Speedway"),
    ("wario_stadium_team_mode.png", (1398, 359, 1625, 395), "Wario Stadium"),
])
def test_course_banner_reaches_ocr_with_capture_padding(screenshot_ocr, filename, box, expected):
    frame = cv2.imread(str(FIXTURES / "track_select" / filename))
    for padding in PADDING:
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        reader = screenshot_ocr(frame, (320, [(box, expected)]))
        assert TrackSelectDetector(reader).detect(padded)["track_name"] == expected
        reader.assert_finished()


@pytest.mark.parametrize("width,height", [(1920, 1080), (1280, 720)])
def test_countdown_caption_reaches_ocr_with_capture_padding(screenshot_ocr, width, height):
    frame = cv2.imread(str(FIXTURES / "video_analysis/race-start-course-card-24p.jpg"))
    if (width, height) != (1920, 1080):
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    reference = cv2.resize(frame, (1920, 1080)) if width != 1920 else frame
    for padding in PADDING:
        reader = screenshot_ocr(reference, (320, [((70, 292, 500, 365), "SNES Ghost Valley 2")]))
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        assert read_race_start_card_model(padded, reader)[0] == "SNES Ghost Valley 2"
        reader.assert_finished()


def test_rules_ocr_sees_confirmation_and_each_value_in_order(screenshot_ocr):
    frame = cv2.imread(str(FIXTURES / "match_settings/12p-first-frame.jpg"))
    # The rules detector sends pixels in its normalized white-card coordinates.
    canonical = _normalize_settings_card(frame)
    fields = [
        ((960, 378, 1459, 454), "150cc"), ((960, 459, 1459, 540), "Two Teams"),
        ((960, 540, 1459, 621), "Normal."), ((960, 621, 1459, 702), "No COM"),
        ((960, 702, 1459, 783), "12 Races"), ((960, 783, 1459, 864), "10 seconds"),
    ]
    for padding in PADDING:
        reader = screenshot_ocr(canonical, (320, [((653, 1015, 1402, 1064), "The rules have been decided!")]),
                                (320, fields))
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        assert MatchSettingsDetector(reader).detect(padded) == MatchSettings(
            "150cc", "Two Teams", "Normal", "No COM", 12, "10 seconds",
        )
        reader.assert_finished()


def test_map_roster_ocr_sees_occupied_name_cells_in_row_order(screenshot_ocr):
    frame = cv2.imread(str(FIXTURES / "player_reader/race_01_players.png"))
    names = ["nthn", "Azusa", "chko", "Kod49", "Spritz", "Kod49",
             "Ly Raised", "Ly Beury", "Ly Viny", "Ly Bert", "Ly Edu", "Ly Lara"]
    boxes = [(left, top, right, bottom)
             for top, bottom in [(100, 145), (176, 220), (252, 296), (556, 600), (632, 676), (708, 752)]
             for left, right in [(127, 435), (606, 828)]]
    for padding in PADDING:
        reader = screenshot_ocr(frame, (320, list(zip(boxes, names))))
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        assert [player.name for player in PlayerReader(reader).read_players(padded, teams=True)] == names
        reader.assert_finished()


def test_preview_ocr_omits_the_cell_covered_by_voice_chat(screenshot_ocr):
    frame = cv2.imread(str(FIXTURES / "video_analysis/preset-course.png"))
    names = ["Vy Azusa", "Vy Barrett", "Vy zen", "Vy TC!", "Vy Acing",
             "Ly Bert", "Ly TBChuck", "Ly Viny", "Ly Lipix", "Ly Hansry", "Ly Fewings"]
    boxes = [(left, y, right, y + 52)
             for y in (96, 172, 248, 552, 628, 704)
             for left, right in [(141, 465), (645, 967)]
             if (y, left) != (248, 141)]
    for padding in PADDING:
        reader = screenshot_ocr(frame, (320, list(zip(boxes, names))), source_left=48)
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        reads, slots = read_preview_names(padded, reader, return_slots=True)
        assert slots == 12
        assert [name for name, _ in reads] == names
        reader.assert_finished()


def test_final_card_ocr_sees_player_names_scores_and_independent_totals(screenshot_ocr):
    frame = cv2.imread(str(FIXTURES / "match_results/12p-vod-final.jpg"))
    names = ["Ly Raised", "Ly Hansry", "Ly Lipix", "Ly Kuri", "Ly Bert", "Ly Lara",
             "Vy Axis", "Vy Barrett", "Vy Azusa", "Vy TCRapha", "Vy Will", "Vy Fishii"]
    scores = [96, 86, 76, 73, 57, 17, 110, 98, 88, 83, 71, 68]
    name_boxes = [(x1, top, x2, top + 54) for x1, x2 in [(400, 810), (1060, 1490)]
                  for top in (669, 734, 799, 864, 929, 994)]
    score_boxes = [(x1, top, x2, top + 54) for x1, x2 in [(850, 940), (1520, 1605)]
                   for top in (669, 734, 799, 864, 929, 994)]
    for padding in PADDING:
        reader = screenshot_ocr(frame, (64, list(zip(score_boxes, map(str, scores)))),
                                (320, list(zip(name_boxes, names))),
                                (320, [((535, 465, 815, 610), "405"), ((1180, 465, 1510, 610), "518")]),
                                source_left=48)
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        result = MatchResultDetector(color_model=reader).detect(
            padded, teams="Two Teams", player_count=12, model_only=True,
        )
        assert result["results"] == list(zip(names, scores))
        reader.assert_finished()


def test_no_team_final_card_ocr_sees_names_and_scores_in_separate_columns(screenshot_ocr):
    frame = cv2.imread(str(FIXTURES / "match_results/match-standings-no-teams-8p-silver.png"))
    names = ["Cecil", "Azusa", "CubOfJudah", "Goomba", "KT Jiroz", "Stylo", "The Boss", "JacToSeven"]
    scores = [26, 25, 19, 14, 12, 11, 9, 1]
    tops = (188, 257, 326, 395, 464, 533, 602, 671)
    score_cells = [((800, top, 875, top + 54), str(score)) for top, score in zip(tops, scores)]
    name_cells = [((280, top, 790, top + 54), name) for top, name in zip(tops, names)]
    for padding in PADDING:
        reader = screenshot_ocr(frame, (64, score_cells), (320, name_cells))
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        result = MatchResultDetector(dark_model=reader).detect(
            padded, teams="No Teams", player_count=8, model_only=True,
        )
        assert result["results"] == list(zip(names, scores))
        reader.assert_finished()


def test_finish_rank_ocr_sees_the_bottom_right_rank_hud(screenshot_ocr):
    frame = cv2.imread(str(FIXTURES / "race_finish/finish_good.png"))
    for padding in PADDING:
        reader = screenshot_ocr(frame, (320, [((1632, 849, 1811, 1027), "1st")]))
        assert read_finish_rank(cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT),
                                reader, HudPositionReader()) == 1
        reader.assert_finished()


@pytest.mark.parametrize("filename,start,rank_band,name_band,team", [
    ("team_results/race-1.jpg", 1, (1116, 41, 1176, 113), (1259, 53, 1662, 113), True),
    ("video_analysis/race-results-dark-24p-bottom.jpg", 13,
     (1104, 40, 1180, 115), (1267, 48, 1667, 108), False),
])
def test_race_board_ocr_sees_rank_and_name_columns(screenshot_ocr, filename, start,
                                                  rank_band, name_band, team):
    frame = cv2.imread(str(FIXTURES / filename))
    ranks = [str(rank) for rank in range(start, start + 12)]
    names = [f"Player {rank}" for rank in ranks]
    # The dark-grid probe also examines one blank slot underneath this board.
    if not team:
        ranks.append("")
        names.append("")

    def cells(box, labels):
        x1, y1, x2, y2 = box
        return [((x1, y1 + 77*i, x2, y2 + 77*i), label) for i, label in enumerate(labels)]

    for padding in PADDING:
        reader = screenshot_ocr(frame, (64, cells(rank_band, ranks)), (320, cells(name_band, names)),
                                tolerance=4, source_left=48 if team else 0)
        padded = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
        grid = RaceResultDetector().detect(padded, teams=True, model_only=True,
                                           color_model=reader if team else None,
                                           dark_model=None if team else reader)
        assert grid is not None
        assert list(grid["row_centers"]) == list(range(start, start + 12))
        reader.assert_finished()
