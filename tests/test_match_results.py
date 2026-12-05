"""Tests for final match standings across 8, 12, and 22–24 players."""
from __future__ import annotations

import os

import cv2
import pytest

from mktracker.detection.match_results import MatchResultDetector

_DATA_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "match_results")

_detector = MatchResultDetector()


@pytest.fixture
def detector_without_expected_ocr(screenshot_ocr):
    reader = screenshot_ocr(None)
    return MatchResultDetector(dark_model=reader, color_model=reader)


def _load(name: str):
    path = os.path.join(_DATA_DIR, name)
    frame = cv2.imread(path)
    assert frame is not None, f"Could not load {path}"
    return frame


# ---------------------------------------------------------------------------
# True positives — no-teams 8-player final match standings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename",
    [
        "match-standings-no-teams-8p-nice-try.png",       # NICE TRY!, 8 players, silver cup (player got 7th)
        "match-standings-no-teams-8p-silver.png",      # CONGRATULATIONS!, 8 players, silver cup (player got 2nd)
        "20260404_151819.png",      # CONGRATULATIONS!, 8 players, same match as above
    ],
)
@pytest.mark.ocr_inference
def test_detects_no_teams_result_screen(filename):
    frame = _load(filename)
    result = _detector.detect(frame, teams="No Teams", player_count=8)
    assert result is not None, f"Expected positive detection for {filename}"
    assert "results" in result
    assert len(result["results"]) > 0


# ---------------------------------------------------------------------------
# False positives (gameplay) — must return None
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename",
    [
        "20260329_131323.png",  # Pure gameplay — golden temple track with yellow scene
        "20260329_144018.png",  # Pure gameplay — race with yellow "1st" badge
        "bad_gameplay_naples.png",  # Naples street track — brick wall red + graffiti yellow
    ],
)
def test_rejects_gameplay_frame(filename, detector_without_expected_ocr):
    frame = _load(filename)
    result = detector_without_expected_ocr.detect(frame, teams="No Teams", player_count=8)
    assert result is None, f"Expected None for gameplay frame {filename}"


# ---------------------------------------------------------------------------
# >12 player final match standings — no-teams two-column layout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename,player_count",
    [
        ("20260329_162559.png", 24),  # CONGRATULATIONS!, 24 players, two-column
        ("20260329_162602.png", 24),  # CONGRATULATIONS!, 24 players, two-column
        ("20260330_190417.png", 24),  # CONGRATULATIONS!, 24 players, two-column (silver cup)
        ("20260403_172613.png", 23),  # NICE TRY!, 23 players, score-only right column
        ("20260403_175939.png", 22),  # NICE TRY!, 22 players, score-only right column
    ],
)
@pytest.mark.ocr_inference
def test_detects_no_teams_large_match_standings(filename, player_count):
    frame = _load(filename)
    result = _detector.detect(frame, teams="No Teams", player_count=player_count)
    assert result is not None, f"Expected positive detection for {filename}"
    assert "results" in result


# ---------------------------------------------------------------------------
# Two-team final standings in the two- and four-column layouts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename,player_count",
    [
        ("twoteams_result.png", 12),       # CONGRATULATIONS!, 12 players, two teams
        ("20260329_163426.png", 24),        # DRAW!, two teams (216 vs 216)
        ("20260329_174714.png", 24),        # CONGRATULATIONS!, two teams
        ("20260329_174922.png", 24),        # CONGRATULATIONS!, two teams (duplicate frame)
    ],
)
@pytest.mark.ocr_inference
def test_detects_two_teams_result_screen(filename, player_count):
    frame = _load(filename)
    result = _detector.detect(frame, teams="Two Teams", player_count=player_count)
    assert result is not None, f"Expected positive detection for {filename}"
    assert "results" in result
    assert len(result["results"]) > 0


# ---------------------------------------------------------------------------
# Wrong teams mode — two-team screens must not match no-teams path
# ---------------------------------------------------------------------------

def test_rejects_two_teams_screen_on_no_teams_path(detector_without_expected_ocr):
    """A two-team result screen must not fire the no-teams detector."""
    frame = _load("twoteams_result.png")
    result = detector_without_expected_ocr.detect(frame, teams="No Teams", player_count=12)
    assert result is None


# ---------------------------------------------------------------------------
# Two-teams banner readiness — Gemini path uses _has_result_banner directly.
# In team mode the banner background is the winning team's colour (red or
# blue) with white text — not the no-teams "yellow text on red stripe" — so
# the readiness check must dispatch to a team-specific detector.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename",
    [
        "twoteams_banner_red_win.png",   # CONGRATULATIONS!, red team won (red banner)
        "twoteams_banner_red_win_alt.png",  # CONGRATULATIONS!, red team won (red banner, different track)
        "twoteams_banner_blue_win.png",  # CONGRATULATIONS!, blue team won (blue banner)
        "twoteams_result.png",           # CONGRATULATIONS!, two teams
        "20260329_174714.png",           # CONGRATULATIONS!, two teams
        "20260329_174922.png",           # CONGRATULATIONS!, two teams
        "20260329_163426.png",           # DRAW!, two teams (dark banner)
    ],
)
def test_two_teams_banner_detected(filename):
    frame = _load(filename)
    assert _detector._has_result_banner(frame, teams="Two Teams"), (
        f"Expected two-team banner to be detected on {filename}"
    )


@pytest.mark.parametrize(
    "filename",
    [
        "20260329_131323.png",   # Pure gameplay — golden temple
        "20260329_144018.png",   # Pure gameplay — yellow "1st" badge
        "match-standings-no-teams-8p-silver.png",   # No-teams final match standings — wrong layout
        "match-standings-no-teams-8p-nice-try.png",    # No-teams final match standings — wrong layout
        "20260329_162559.png",   # No-teams 24-player final match standings
        # Two-team mid-race overall standings — red/blue score panels are
        # present but the banner stripe at the top is gameplay scenery.
        "bad_twoteams_midrace_standings.png",
        # Pre-race player-list screens — scattered blue UI elements in the
        # top strip previously tripped the pixel-fraction coverage check.
        "bad_player_list_06.png",
        "bad_player_list_07.png",
        "bad_player_list_12.png",
        # FINISH! frame with a blue sky — high blue coverage in the top
        # strip but no solid horizontal stripe.
        "bad_finish_banner_blue_sky.png",
    ],
)
def test_two_teams_banner_rejects_non_team_screens(filename):
    frame = _load(filename)
    assert not _detector._has_result_banner(frame, teams="Two Teams"), (
        f"Two-team banner check should reject {filename}"
    )


def test_rejects_two_teams_midrace_standings(detector_without_expected_ocr):
    """Mid-race overall standings must not be detected as a match banner.

    The overall-standings screen during a two-team match shows the red and
    blue team-score panels on top of live gameplay scenery, with no banner
    stripe at the top.  The detector must reject it.
    """
    frame = _load("bad_twoteams_midrace_standings.png")
    result = detector_without_expected_ocr.detect(frame, teams="Two Teams", player_count=12)
    assert result is None


# ---------------------------------------------------------------------------
# 3/4-team banner readiness — winning team's colour drives the banner, so the
# 2-team red-left/blue-right panel signature does not generalise.  These tests
# cover yellow (3-team) and green (4-team) banners, which only appear when the
# yellow/green team wins.  The Gemini path uses ``_has_result_banner`` directly
# for readiness in these modes (full OCR ``detect()`` is not implemented for
# 3/4-team layouts).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename,teams",
    [
        ("threeteams_banner_yellow_win.png", "Three Teams"),
        ("fourteams_banner_green_win.png", "Four Teams"),
        # Banner appeared but team-score panels haven't loaded yet — the
        # state machine waits 1s after this fires before sending to Gemini,
        # so accepting the loading frame is correct.
        ("fourteams_banner_green_win_loading.png", "Four Teams"),
    ],
)
def test_multi_team_banner_detected(filename, teams):
    frame = _load(filename)
    assert _detector._has_result_banner(frame, teams=teams), (
        f"Expected {teams} banner to be detected on {filename}"
    )


@pytest.mark.parametrize(
    "filename",
    [
        "20260329_131323.png",   # Pure gameplay — golden temple
        "20260329_144018.png",   # Pure gameplay — yellow "1st" badge
        "bad_gameplay_naples.png",  # Naples brick wall — heavy red coverage
        "20260329_162559.png",   # No-teams 24-player final match standings
        "bad_twoteams_midrace_standings.png",  # Mid-race standings
        "bad_player_list_06.png",
        "bad_player_list_07.png",
        "bad_player_list_12.png",
        "bad_finish_banner_blue_sky.png",
        "match-standings-no-teams-8p-nice-try.png",    # No-teams final NICE TRY banner (different background)
    ],
)
@pytest.mark.parametrize("teams", ["Three Teams", "Four Teams"])
def test_multi_team_banner_rejects_non_team_screens(filename, teams):
    frame = _load(filename)
    assert not _detector._has_result_banner(frame, teams=teams), (
        f"{teams} banner check should reject {filename}"
    )


# ---------------------------------------------------------------------------
# 3/4-team full-OCR detect() — best-effort name+score reading.  Detection
# is structurally similar to the 2-team layout but with N equal-width
# columns and team-colour-specific binarisation (yellow uses BINARY_INV
# Otsu for dark-on-light text; green reuses the V-channel unsharp+Otsu
# pipeline used for blue).  Tests assert that *some* placements are read
# (>= 75 % of expected) without pinning exact OCR strings — Tesseract on
# small / coloured-bar text is too noisy to spell-check precisely.  The
# loading frame must still return None.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename,teams,player_count,min_results",
    [
        ("threeteams_banner_yellow_win.png", "Three Teams", 24, 18),
        ("fourteams_banner_green_win.png", "Four Teams", 24, 18),
    ],
)
@pytest.mark.ocr_inference
def test_detects_multi_team_result_screen(
    filename, teams, player_count, min_results,
):
    frame = _load(filename)
    result = _detector.detect(
        frame, teams=teams, player_count=player_count,
    )
    assert result is not None, f"Expected positive detection for {filename}"
    assert "results" in result
    assert len(result["results"]) >= min_results, (
        f"{filename}: expected at least {min_results} placements, "
        f"got {len(result['results'])}"
    )


def test_rejects_multi_team_loading_frame_in_detect(detector_without_expected_ocr):
    """The loading frame (banner up, bars not yet rendered) must return
    None from full detect() so the state machine keeps polling."""
    frame = _load("fourteams_banner_green_win_loading.png")
    result = detector_without_expected_ocr.detect(
        frame, teams="Four Teams", player_count=24,
    )
    assert result is None


# Existing 2-team banner cases must still register under the 2-team path,
# and the 3/4-team detector must also accept 2-team banners since the
# winning-team colour is the same family (red/blue/grey).  This protects
# against regressions where extending the stripe palette to yellow/green
# accidentally drops a 2-team red/blue/draw banner.
@pytest.mark.parametrize(
    "filename",
    [
        "twoteams_banner_red_win.png",
        "twoteams_banner_blue_win.png",
        "20260329_163426.png",  # DRAW
    ],
)
@pytest.mark.parametrize("teams", ["Three Teams", "Four Teams"])
def test_multi_team_banner_accepts_two_team_winner_colours(filename, teams):
    frame = _load(filename)
    assert _detector._has_result_banner(frame, teams=teams), (
        f"Multi-team detector should accept 2-team {filename} stripe colour"
    )


