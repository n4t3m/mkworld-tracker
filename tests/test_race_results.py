"""Tests for RaceResultDetector placement reading and accumulation.

The fixture frames come from real 12-player no-teams races where the
results scroll in over several frames.  The key regression this file
guards against is an off-by-one in placement assignment that caused
first place to be dropped entirely.
"""
from __future__ import annotations

import os

import cv2
import pytest

from mktracker.detection.race_results import RaceResultDetector
from mktracker.detection.name_model import NameModelReader

# ---- PB race fixtures (first-place player name starts with ">€>") ----
_PB_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "race_results")
_PB_FRAMES = [
    "frame_07.png",   # rows 6-12 visible
    "frame_10a.png",  # rows 1-12 visible (race results, +N)
    "frame_10b.png",  # rows 1-12 visible (race results, +N, diff bg)
    "frame_11.png",   # rows 1-12 visible (overall standings)
]
_PB_EXPECTED = {
    1: "Spritz",
    2: "Aho",
    3: "B",
    4: "mogiSRY",
    6: "Beef Boss",
    9: "amaro",
    12: "Yae",
}

# ---- Dandelion race fixtures (first-place name "KT★" with icon overlap) ----
_DAN_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "race_results_dandelion",
)
_DAN_FRAMES = [
    "frame_06.png",   # rows 6-12 visible
    "frame_09.png",   # rows 1-12 visible (race results, +N)
    "frame_10.png",   # rows 1-12 visible (race results, +N, diff bg)
    "frame_11.png",   # rows 1-12 visible (overall standings)
]
_DAN_EXPECTED = {
    1: "KT",
    2: "mogiSRY",
    3: "Yae",
    5: "Beef Boss",
    6: "aya",
    7: "Spritz",
    10: "B",
    11: "Aho",
    12: "ProTime",
}

# ---- KTB race fixtures (first-place name "bló TDB") ----
_KTB_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "race_results_ktb",
)
_KTB_FRAMES = [
    "frame_03.png",   # rows 6-12 visible
    "frame_09.png",   # rows 1-12 visible (race results, +N)
    "frame_11a.png",  # rows 1-12 visible (race results, +N)
    "frame_11b.png",  # rows 1-12 visible (overall standings)
]
_KTB_EXPECTED = {
    1: "TDB",
    2: "Aho",
    3: "ProTime",
    6: "Spritz",
    7: "Beef Boss",
    8: "mogiSRY",
    9: "aya",
    10: "KT",
    11: "Yae",
    12: "KT viti",
}

# ---- DDJ race fixtures (Dino Dino Jungle — busy background with signs) ----
_DDJ_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "race_results_ddj",
)
_DDJ_FRAMES = [
    "frame_06.png",   # rows 8-12 visible (scrolled, noisy game signs)
    "frame_12a.png",  # rows 1-12 visible (race results, +N)
    "frame_12b.png",  # rows 1-12 visible (race results, +N)
    "frame_13.png",   # rows 1-12 visible (overall standings)
]
_DDJ_EXPECTED = {
    1: "aya",
    2: "Beef Boss",
    3: "Spritz",
    5: "ProTime",
    6: "TDB",
    7: "KT",
    8: "Yae",
    9: "Aho",
    10: "viti",
    11: "B",
    12: "mogiSRY",
}


@pytest.fixture(scope="module")
def detector():
    return RaceResultDetector()


# ---- Gameplay negatives (must NOT be detected as race results) --------
_NEG_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "race_results_negative",
)


@pytest.mark.ocr_inference
def test_trained_reader_reads_no_team_result_rows():
    """The local no-team path should use model ranks and names, including short tags."""
    if not NameModelReader.available():
        pytest.skip("No local trained checkpoint configured")
    reader = NameModelReader()
    try:
        for directory, filename, first_name, last_name in (
            (_DAN_DIR, "frame_09.png", "KT", "ProTime"),
            (_KTB_DIR, "frame_09.png", "TDB", "viti"),
        ):
            frame = cv2.imread(os.path.join(directory, filename))
            assert frame is not None
            grid = RaceResultDetector().detect(
                frame, model_only=True, dark_model=reader,
            )
            assert grid is not None
            result = reader.read(frame, grid)
            names = dict(result["results"])
            assert len(names) == 12
            assert first_name.lower() in names[1].lower()
            assert last_name.lower() in names[12].lower()
            rank_grid = RaceResultDetector().detect(
                frame, model_only=True, dark_model=reader, rank_only=True,
            )
            assert rank_grid is not None
            assert "_model_name_predictions" not in rank_grid
            rank_results = reader.read(frame, rank_grid)
            assert len(rank_results["results"]) == 12
    finally:
        reader.close()


@pytest.mark.ocr_inference
def test_result_grid_keeps_short_name_slots():
    """A one-letter name can be absent from legacy OCR yet still have a row."""
    for directory, filename, rank in (
        (_DAN_DIR, "frame_09.png", 10),
        (_DDJ_DIR, "frame_12a.png", 11),
    ):
        path = os.path.join(directory, filename)
        frame = cv2.imread(path)
        assert frame is not None, f"Could not load {path}"
        result = RaceResultDetector().detect(frame, teams=True)
        assert result is not None and result["type"] == "race"
        assert rank in result["row_centers"]


def _load_frames(data_dir, filenames):
    loaded = []
    for name in filenames:
        path = os.path.join(data_dir, name)
        img = cv2.imread(path)
        assert img is not None, f"Could not load {path}"
        loaded.append(img)
    return loaded


@pytest.fixture(scope="module")
def pb_frames():
    return _load_frames(_PB_DIR, _PB_FRAMES)


@pytest.fixture(scope="module")
def dan_frames():
    return _load_frames(_DAN_DIR, _DAN_FRAMES)


@pytest.fixture(scope="module")
def ktb_frames():
    return _load_frames(_KTB_DIR, _KTB_FRAMES)


@pytest.fixture(scope="module")
def ddj_frames():
    return _load_frames(_DDJ_DIR, _DDJ_FRAMES)


def _accumulate(detector: RaceResultDetector, frames):
    """Simulate the state-machine accumulation loop."""
    placements: dict[int, str] = {}
    quality: dict[int, int] = {}

    for frame in frames:
        result = detector.detect(frame, teams=False)
        if result is None or result["type"] != "race":
            continue
        results = result["results"]
        frame_quality = len(results)
        for placement, name in results:
            if not placement:
                continue
            prev_q = quality.get(placement, 0)
            if placement not in placements:
                placements[placement] = name
                quality[placement] = frame_quality
            elif frame_quality > prev_q:
                placements[placement] = name
                quality[placement] = frame_quality

    return placements


# ------------------------------------------------------------------
# PB race tests
# ------------------------------------------------------------------


@pytest.mark.ocr_inference
class TestPBAccumulation:
    """End-to-end accumulation for the PB race (first-place '>€> Spritz')."""

    @pytest.fixture(autouse=True, scope="class")
    @classmethod
    def _accumulated(cls, detector, pb_frames):
        cls.placements = _accumulate(detector, pb_frames)

    def test_first_place_detected(self):
        assert 1 in self.placements, "first place must not be missing"

    def test_placements_start_at_one(self):
        assert min(self.placements) == 1

    def test_no_placement_exceeds_twelve(self):
        assert max(self.placements) <= 12

    def test_all_twelve_placements(self):
        assert len(self.placements) >= 12

    @pytest.mark.parametrize("placement,expected", list(_PB_EXPECTED.items()))
    def test_expected_name(self, placement, expected):
        actual = self.placements.get(placement, "")
        assert expected.lower() in actual.lower(), (
            f"placement {placement}: expected '{expected}' "
            f"in '{actual}'"
        )


@pytest.mark.ocr_inference
class TestPBSingleFrame:
    """Sanity checks on individual PB frame detection."""

    def test_race_result_frame_returns_race(self, detector, pb_frames):
        result = detector.detect(pb_frames[1], teams=False)
        assert result is not None
        assert result["type"] == "race"

    def test_overall_standings_detected(self, detector, pb_frames):
        result = detector.detect(pb_frames[3], teams=False)
        assert result is not None

    def test_scrolled_frame_has_lower_rows(self, detector, pb_frames):
        result = detector.detect(pb_frames[0], teams=False)
        assert result is not None and result["type"] == "race"
        placements = [p for p, _ in result["results"] if p]
        assert all(p >= 5 for p in placements), (
            f"expected only lower rows, got {placements}"
        )


# ------------------------------------------------------------------
# Dandelion race tests
# ------------------------------------------------------------------


@pytest.mark.ocr_inference
class TestDandelionAccumulation:
    """End-to-end accumulation for the Dandelion race (first-place 'KT★')."""

    @pytest.fixture(autouse=True, scope="class")
    @classmethod
    def _accumulated(cls, detector, dan_frames):
        cls.placements = _accumulate(detector, dan_frames)

    def test_first_place_detected(self):
        assert 1 in self.placements, "first place must not be missing"

    def test_placements_start_at_one(self):
        assert min(self.placements) == 1

    def test_no_placement_exceeds_twelve(self):
        assert max(self.placements) <= 12

    def test_all_twelve_placements(self):
        assert len(self.placements) >= 12

    @pytest.mark.parametrize("placement,expected", list(_DAN_EXPECTED.items()))
    def test_expected_name(self, placement, expected):
        actual = self.placements.get(placement, "")
        assert expected.lower() in actual.lower(), (
            f"placement {placement}: expected '{expected}' "
            f"in '{actual}'"
        )


# ------------------------------------------------------------------
# KTB race tests
# ------------------------------------------------------------------


@pytest.mark.ocr_inference
class TestKTBAccumulation:
    """End-to-end accumulation for the KTB race (first-place 'bló TDB')."""

    @pytest.fixture(autouse=True, scope="class")
    @classmethod
    def _accumulated(cls, detector, ktb_frames):
        cls.placements = _accumulate(detector, ktb_frames)

    def test_first_place_detected(self):
        assert 1 in self.placements, "first place must not be missing"

    def test_placements_start_at_one(self):
        assert min(self.placements) == 1

    def test_no_placement_exceeds_twelve(self):
        assert max(self.placements) <= 12

    def test_all_twelve_placements(self):
        assert len(self.placements) >= 12

    @pytest.mark.parametrize("placement,expected", list(_KTB_EXPECTED.items()))
    def test_expected_name(self, placement, expected):
        actual = self.placements.get(placement, "")
        assert expected.lower() in actual.lower(), (
            f"placement {placement}: expected '{expected}' "
            f"in '{actual}'"
        )


# ------------------------------------------------------------------
# DDJ race tests (Dino Dino Jungle — noisy background with game signs)
# ------------------------------------------------------------------


@pytest.mark.ocr_inference
class TestDDJAccumulation:
    """End-to-end accumulation for the DDJ race (first-place 'A★aya').

    This track has prominent game-world signs (SHY GUY, CHAIN CHOMP) that
    produce spurious OCR rows below the result bars in scrolled frames.
    Placements 1-12 should still be correct; extra noise placements above
    12 are tolerated.
    """

    @pytest.fixture(autouse=True, scope="class")
    @classmethod
    def _accumulated(cls, detector, ddj_frames):
        cls.placements = _accumulate(detector, ddj_frames)

    def test_first_place_detected(self):
        assert 1 in self.placements, "first place must not be missing"

    def test_placements_start_at_one(self):
        assert min(self.placements) == 1

    def test_all_twelve_placements(self):
        assert len([p for p in self.placements if p <= 12]) >= 12

    @pytest.mark.parametrize("placement,expected", list(_DDJ_EXPECTED.items()))
    def test_expected_name(self, placement, expected):
        actual = self.placements.get(placement, "")
        assert expected.lower() in actual.lower(), (
            f"placement {placement}: expected '{expected}' "
            f"in '{actual}'"
        )


# ------------------------------------------------------------------
# Gameplay-frame rejection (has_race_results must return False)
# ------------------------------------------------------------------


class TestGameplayRejection:
    """``has_race_results`` must reject gameplay frames that happen to
    trigger the ``+`` cluster and bar-transition heuristics.

    ``gameplay_mario_kart_arch.png`` — a capture where the right side of
    the frame contained the "8th" placement indicator plus architectural
    scenery (Mario Kart arch, track barriers) that produced enough
    bright clusters and brightness steps in the result-bar ROI to pass
    the count and transition checks.  The frame has no stacked result
    bars, so very few rows in the ROI are horizontally uniform — caught
    by ``_has_uniform_bar_rows``.

    ``gameplay_daisy_rank_badge.png`` — a capture where pink sky and
    stone walls produced many uniform rows, and the "2nd" rank badge
    plus scenery produced enough bright clusters and transitions to
    pass the other three checks.  The cluster y-positions are
    irregular, so the ``_plus_clusters_on_grid`` guard rejects it.
    """

    @pytest.mark.parametrize("fixture", [
        "gameplay_mario_kart_arch.png",
        "gameplay_daisy_rank_badge.png",
    ])
    def test_gameplay_frame_not_detected_as_results(self, detector, fixture):
        path = os.path.join(_NEG_DIR, fixture)
        img = cv2.imread(path)
        assert img is not None, f"Could not load {path}"
        assert not detector.has_race_results(img), (
            f"gameplay frame {fixture} incorrectly classified as race results"
        )
