"""Locate final result cards and read their rows with trained local OCR."""

from __future__ import annotations

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
from mktracker.detection.local_text import local_text_reader

# Bar region — vertical extent where player bars appear (below team scores).
_BARS_Y1 = 0.57
_BARS_Y2 = 0.99

# Two-team column boundaries (normalised x).
_LEFT_COL_X1 = 0.005
_LEFT_COL_X2 = 0.485
_RIGHT_COL_X1 = 0.50
_RIGHT_COL_X2 = 0.985

# Hue ranges for bar detection (OpenCV H is 0-179).
_RED_HUE = (0, 35)   # includes gold first-place bar
_BLUE_HUE = (90, 130)

# Bar detection thresholds.
_BAR_HUE_SAT_MIN = 80       # minimum saturation to count as coloured
_BAR_HUE_COVERAGE_MIN = 0.3  # fraction of row that must match hue
_BAR_MIN_HEIGHT = 40         # pixels — filters team-score box edge

# Gold bar — the top portion of the winning team's column.
_GOLD_TOP_FRACTION = 0.20

# Banner readiness check — CONGRATULATIONS! / NICE TRY! banner at the top.
# Real result screens have BOTH yellow text AND a red/orange diagonal stripe.
# Gameplay frames may have incidental yellow (golden tracks, UI badges) but
# never the red stripe.  Both conditions must be met.
_NT_BANNER_Y2 = 0.18        # banner occupies top 18% of frame
_NT_BANNER_X2 = 0.50        # yellow text is always on the left half
_NT_BANNER_H_LO = 20        # yellow hue range (OpenCV H 0-179)
_NT_BANNER_H_HI = 35
_NT_BANNER_SAT_MIN = 150    # yellow must be saturated
_NT_BANNER_VAL_MIN = 150    # yellow must be bright
_NT_BANNER_RATIO_MIN = 0.09  # minimum yellow pixel fraction
# Red/orange diagonal stripe behind the banner text.
_NT_BANNER_RED_SAT_MIN = 120
_NT_BANNER_RED_VAL_MIN = 80
_NT_BANNER_RED_RATIO_MIN = 0.30  # real screens: ~0.40; gameplay: <0.22

# Two-team banner readiness check.  In team mode the banner background takes
# the *winning* team's colour (red or blue) — and is dark grey for DRAW! —
# so the no-teams "yellow text + red stripe" signature does not apply.
# Instead we look at the team score boxes that sit just below the banner:
# a saturated red panel on the left half and a saturated blue panel on the
# right half.  These appear together with the banner regardless of which
# team won (or even on a draw), which makes them a stable readiness signal.
_TT_SCORES_Y1 = 0.15
_TT_SCORES_Y2 = 0.50
_TT_SCORES_SAT_MIN = 120
_TT_SCORES_VAL_MIN = 80
_TT_RED_LEFT_RATIO_MIN = 0.10   # real screens: ~0.17–0.20; gameplay: <0.10
_TT_BLUE_RIGHT_RATIO_MIN = 0.05  # real screens: ~0.10–0.13; gameplay: <0.02

# Two-team banner stripe — the top ~10% of the screen is a solid coloured
# banner on real result screens (red, blue, or dark grey for DRAW).  We
# look for a contiguous run of rows that are ≥85% a single banner colour:
# real banners produce a run covering ≥10% of the top strip (grey DRAW
# banner is the weakest at ~0.10; red/blue winners are ≥0.30).  Scenery
# with scattered red/blue UI elements (player list, FINISH! frame with
# blue sky, mid-race standings) has high total coverage but zero solid
# rows, so row-run is a much cleaner discriminator than pixel fraction.
_TT_BANNER_Y2 = 0.10
_TT_BANNER_SAT_MIN = 120
_TT_BANNER_VAL_MIN = 80
_TT_BANNER_GRAY_SAT_MAX = 60
_TT_BANNER_GRAY_VAL_LO = 30
_TT_BANNER_GRAY_VAL_HI = 100
_TT_BANNER_ROW_COVERAGE_MIN = 0.85   # per-row fraction to count as "solid"
_TT_BANNER_RUN_FRAC_MIN = 0.08       # consecutive solid rows (fraction of strip)

# Extra banner-stripe colours used for 3/4-team modes.  The 3-team banner can
# be yellow (yellow team won) and the 4-team banner can be green (green team
# won), in addition to the red/blue/grey banners possible in 2-team mode.
# Yellow uses a slightly looser V threshold than the no-teams banner check
# because the 3-team yellow banner has heavy graffiti/texture overlay that
# pulls the brightness down on solid-coloured rows.
_TT_BANNER_YELLOW_H_LO = 15
_TT_BANNER_YELLOW_H_HI = 35
_TT_BANNER_YELLOW_VAL_MIN = 120
_TT_BANNER_GREEN_H_LO = 40
_TT_BANNER_GREEN_H_HI = 85
_TT_BANNER_GREEN_SAT_MIN = 100

_MT_BARS_Y1 = {"Three Teams": .50, "Four Teams": .59, "Two Teams": .59}
# Readiness threshold: total saturated-pixel fraction across the bar region.
# The "loading" frame (banner up, no panels yet) sits well below 0.10 because
# the only saturated content is incidental scenery.  Real loaded screens are
# >= 0.30 (most of the bar area is saturated team colour).
_MT_BAR_REGION_SAT_MIN = 0.20


class MatchResultDetector:
    """Detect and read final match results from the CONGRATULATIONS! screen."""

    def __init__(self, dark_model=None, color_model=None) -> None:
        self.dark_model = dark_model
        self.color_model = color_model

    @staticmethod
    def has_two_team_points_panel(frame: np.ndarray, *, row_shift: float = 0) -> bool:
        """Check both columns on the final two-team score panel."""
        h, w = frame.shape[:2]
        y1, y2 = int(h * (_BARS_Y1 + row_shift)), int(h * (_BARS_Y2 + row_shift))
        left = frame[y1:y2, int(w * _LEFT_COL_X1):int(w * _LEFT_COL_X2)]
        right = frame[y1:y2, int(w * _RIGHT_COL_X1):int(w * _RIGHT_COL_X2)]
        return (MatchResultDetector._count_bars(left, _RED_HUE) >= 6
                and MatchResultDetector._count_bars(right, _BLUE_HUE) >= 6)

    @screen_reader
    def detect(
        self,
        frame: np.ndarray,
        *,
        teams: str = "No Teams",
        player_count: int = 12,
        model_only: bool = False,
        allow_missing_names: bool = False,
    ) -> dict | None:
        """Attempt to read match results from *frame*.

        Returns ``{"results": [(name, points), ...]}`` when the screen
        is fully loaded and all players are readable.  Returns ``None``
        when the screen is not ready (still loading, wrong screen, etc.).
        """
        reader = self.dark_model if teams == "No Teams" else self.color_model
        if reader is not None:
            return self._detect_with_model(
                frame, teams=teams, player_count=player_count, reader=reader,
                allow_missing_names=allow_missing_names)
        if model_only:
            return None
        with local_text_reader(color=teams != "No Teams") as reader:
            if reader is None:
                return None
            return self._detect_with_model(
                frame, teams=teams, player_count=player_count, reader=reader,
                allow_missing_names=allow_missing_names)

    def _detect_with_model(self, frame: np.ndarray, *, teams: str,
                           player_count: int, reader, allow_missing_names: bool = False) -> dict | None:
        """Use game-layout crops after the existing non-OCR readiness checks."""
        if getattr(reader, "disabled", False) or not self._has_result_banner(frame, teams=teams):
            return None
        h, w = frame.shape[:2]
        require_complete_card = False
        if teams == "Two Teams" and player_count <= 12:
            y1, y2 = int(h * _BARS_Y1), int(h * _BARS_Y2)
            left = frame[y1:y2, int(w * _LEFT_COL_X1):int(w * _LEFT_COL_X2)]
            right = frame[y1:y2, int(w * _RIGHT_COL_X1):int(w * _RIGHT_COL_X2)]
            per_team = max(player_count // 2, 1)
            # The winning team's background can make adjacent bars look
            # like one region. In that case require every row and the
            # independently read team totals before accepting this card.
            require_complete_card = (self._count_bars(left, _RED_HUE) < per_team
                                     or self._count_bars(right, _BLUE_HUE) < per_team)
        elif teams in ("Three Teams", "Four Teams", "Two Teams"):
            y1 = _MT_BARS_Y1[teams]
            if not self._multi_team_bars_ready(frame[int(h * y1):int(h * _BARS_Y2), :]):
                return None
        from mktracker.detection.match_results_model import read_final_standings_rows
        rows = read_final_standings_rows(
            frame, teams=teams, player_count=player_count, reader=reader,
            allow_missing_names=allow_missing_names)
        minimum_rows = player_count if require_complete_card else min(player_count, max(3, (player_count * 3 + 3) // 4))
        if len(rows) < minimum_rows:
            return None
        return {"results": [(name, score) for _, _, name, score in rows],
                "model_rows": rows}

    @staticmethod
    def _multi_team_bars_ready(bars: np.ndarray) -> bool:
        """Reject the brief load-in window where the banner is visible
        but the team-score panels and player bars haven't appeared yet.

        Real loaded screens have ≥30 % of the bar region in saturated
        colour; the loading frame is well under 10 %.  The 0.20 threshold
        comfortably separates the two without depending on which team
        won (gold bar contributions vary by team)."""
        hsv = cv2.cvtColor(bars, cv2.COLOR_BGR2HSV)
        saturated = (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 80)
        return float(saturated.mean()) >= _MT_BAR_REGION_SAT_MIN

    @staticmethod
    def _count_bars(col_img: np.ndarray, hue_range: tuple[int, int]) -> int:
        """Count coloured bars by scanning row-wise hue coverage."""
        hsv = cv2.cvtColor(col_img, cv2.COLOR_BGR2HSV)
        h_lo, h_hi = hue_range
        hue_mask = (
            (hsv[:, :, 0] >= h_lo)
            & (hsv[:, :, 0] <= h_hi)
            & (hsv[:, :, 1] > _BAR_HUE_SAT_MIN)
        )
        row_coverage = hue_mask.mean(axis=1)

        count = 0
        in_bar = False
        start = 0
        for y, cov in enumerate(row_coverage):
            if cov > _BAR_HUE_COVERAGE_MIN and not in_bar:
                start = y
                in_bar = True
            elif cov <= _BAR_HUE_COVERAGE_MIN and in_bar:
                if y - start > _BAR_MIN_HEIGHT:
                    count += 1
                in_bar = False
        if in_bar and len(row_coverage) - start > _BAR_MIN_HEIGHT:
            count += 1
        return count

    @staticmethod
    def _has_result_banner(
        frame: np.ndarray, *, teams: str = "No Teams",
    ) -> bool:
        """Return True if the CONGRATULATIONS!/NICE TRY!/DRAW! banner is
        present.

        In ``No Teams`` mode the banner has yellow text on a red/orange
        diagonal stripe.  In team modes the banner background instead
        takes the *winning* team's colour (red/blue/yellow/green
        depending on the team count), or is dark grey on a draw, with
        white text — so the no-teams signature does not match.  Team
        modes are delegated to the team-specific banner check.
        """
        if teams == "Two Teams":
            return MatchResultDetector._has_two_team_result_banner(frame)
        if teams in ("Three Teams", "Four Teams"):
            return MatchResultDetector._has_multi_team_result_banner(frame)
        h, w = frame.shape[:2]
        banner = frame[:int(h * _NT_BANNER_Y2), :int(w * _NT_BANNER_X2)]
        hsv = cv2.cvtColor(banner, cv2.COLOR_BGR2HSV)
        yellow_mask = (
            (hsv[:, :, 0] >= _NT_BANNER_H_LO)
            & (hsv[:, :, 0] <= _NT_BANNER_H_HI)
            & (hsv[:, :, 1] > _NT_BANNER_SAT_MIN)
            & (hsv[:, :, 2] > _NT_BANNER_VAL_MIN)
        )
        if float(yellow_mask.mean()) < _NT_BANNER_RATIO_MIN:
            return False
        red_mask = (
            ((hsv[:, :, 0] < 15) | (hsv[:, :, 0] > 160))
            & (hsv[:, :, 1] > _NT_BANNER_RED_SAT_MIN)
            & (hsv[:, :, 2] > _NT_BANNER_RED_VAL_MIN)
        )
        return float(red_mask.mean()) >= _NT_BANNER_RED_RATIO_MIN

    @staticmethod
    def _has_two_team_result_banner(frame: np.ndarray) -> bool:
        """Return True if the two-team CONGRATULATIONS!/NICE TRY!/DRAW!
        screen is showing.

        The banner colour itself varies (red/blue for the winning team,
        dark grey for a draw), so we detect it in two parts:

        1. The giant team-score panels just below the banner — a
           saturated red panel on the left and blue panel on the right.
        2. A solid banner stripe occupying the top ~10% of the screen,
           which must be dominated by a single colour (red, blue, or
           dark grey).  This rejects mid-race overall-standings screens,
           which still show the red/blue score panels but leave gameplay
           scenery visible at the top.
        """
        h, w = frame.shape[:2]
        region = frame[int(h * _TT_SCORES_Y1):int(h * _TT_SCORES_Y2), :]
        rh, rw = region.shape[:2]
        left = region[:, : rw // 2]
        right = region[:, rw // 2:]
        hsv_l = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
        hsv_r = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((hsv_l[:, :, 0] < 15) | (hsv_l[:, :, 0] > 160))
            & (hsv_l[:, :, 1] > _TT_SCORES_SAT_MIN)
            & (hsv_l[:, :, 2] > _TT_SCORES_VAL_MIN)
        )
        blue_mask = (
            (hsv_r[:, :, 0] >= 90) & (hsv_r[:, :, 0] <= 130)
            & (hsv_r[:, :, 1] > _TT_SCORES_SAT_MIN)
            & (hsv_r[:, :, 2] > _TT_SCORES_VAL_MIN)
        )
        if (
            float(red_mask.mean()) < _TT_RED_LEFT_RATIO_MIN
            or float(blue_mask.mean()) < _TT_BLUE_RIGHT_RATIO_MIN
        ):
            return False

        return (
            MatchResultDetector._best_banner_stripe_run(
                frame, include_yellow=False, include_green=False,
            )
            >= _TT_BANNER_RUN_FRAC_MIN
        )

    @staticmethod
    def _has_multi_team_result_banner(frame: np.ndarray) -> bool:
        """Return True if a 3-team or 4-team CONGRATULATIONS!/NICE TRY!/
        DRAW! banner is showing.

        The 2-team panel-spatial check (red on the left half + blue on
        the right half below the banner) does not generalise: 3-team
        layouts split the area into red/blue/yellow panels and 4-team
        layouts add a green panel, and during the brief load-in window
        the panels haven't appeared yet even though the banner is
        already up.  Instead we rely on the same banner-stripe check
        that the 2-team detector uses for its second-pass discriminator,
        extended to cover yellow (3/4-team yellow team) and green
        (4-team green team) winner banners.

        The stripe-run check alone is a strong discriminator: gameplay,
        mid-race standings, player lists, and FINISH frames produce
        zero solid coloured rows in the top strip, while real banners
        produce a continuous solid run covering at least 8% of the strip.
        """
        return (
            MatchResultDetector._best_banner_stripe_run(frame)
            >= _TT_BANNER_RUN_FRAC_MIN
        )

    @staticmethod
    def _best_banner_stripe_run(
        frame: np.ndarray,
        *,
        include_yellow: bool = True,
        include_green: bool = True,
    ) -> float:
        """Longest solid-row run in the top banner strip across the set
        of valid banner colours.

        Always considers red, blue, and dark grey.  ``include_yellow``
        and ``include_green`` add the 3/4-team winner banner colours;
        the 2-team detector keeps them off so a 3-team yellow banner
        cannot be mis-routed to the 2-team OCR path.

        Returned as a fraction of strip height; a row counts as solid
        if at least ``_TT_BANNER_ROW_COVERAGE_MIN`` of its pixels match
        a single colour mask.
        """
        h, w = frame.shape[:2]
        top = frame[:int(h * _TT_BANNER_Y2), :]
        hsv_t = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        gray_t = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        H, S, V = hsv_t[:, :, 0], hsv_t[:, :, 1], hsv_t[:, :, 2]
        top_red = (
            ((H < 15) | (H > 160))
            & (S > _TT_BANNER_SAT_MIN)
            & (V > _TT_BANNER_VAL_MIN)
        )
        top_blue = (
            (H >= 90) & (H <= 130)
            & (S > _TT_BANNER_SAT_MIN)
            & (V > _TT_BANNER_VAL_MIN)
        )
        top_gray = (
            (S < _TT_BANNER_GRAY_SAT_MAX)
            & (gray_t > _TT_BANNER_GRAY_VAL_LO)
            & (gray_t < _TT_BANNER_GRAY_VAL_HI)
        )
        runs = [
            MatchResultDetector._longest_solid_run(top_red),
            MatchResultDetector._longest_solid_run(top_blue),
            MatchResultDetector._longest_solid_run(top_gray),
        ]
        if include_yellow:
            top_yellow = (
                (H >= _TT_BANNER_YELLOW_H_LO) & (H <= _TT_BANNER_YELLOW_H_HI)
                & (S > _TT_BANNER_SAT_MIN)
                & (V > _TT_BANNER_YELLOW_VAL_MIN)
            )
            runs.append(MatchResultDetector._longest_solid_run(top_yellow))
        if include_green:
            top_green = (
                (H >= _TT_BANNER_GREEN_H_LO) & (H <= _TT_BANNER_GREEN_H_HI)
                & (S > _TT_BANNER_GREEN_SAT_MIN)
                & (V > _TT_BANNER_VAL_MIN)
            )
            runs.append(MatchResultDetector._longest_solid_run(top_green))
        return max(runs)

    @staticmethod
    def _longest_solid_run(mask: np.ndarray) -> float:
        """Return the longest run of rows where ≥85% of the row is True,
        as a fraction of the mask's height."""
        row_cov = mask.mean(axis=1)
        best = cur = 0
        for c in row_cov:
            if c > _TT_BANNER_ROW_COVERAGE_MIN:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best / len(row_cov) if len(row_cov) else 0.0

    # ------------------------------------------------------------------
    # Column OCR
    # ------------------------------------------------------------------

    @staticmethod
    def _binarise_red(text_region: np.ndarray) -> np.ndarray:
        """R-channel Otsu for red bars, hybrid threshold for gold bar."""
        r_ch = text_region[:, :, 2]  # Red channel in BGR
        r_blur = cv2.GaussianBlur(r_ch, (3, 3), 0)
        _, binary = cv2.threshold(
            r_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        # The gold first-place bar sits in the top portion.  R-channel
        # Otsu turns the entire gold bar white; replace with the hybrid
        # threshold that cleanly isolates white text from the gold bg.
        gold_h = int(text_region.shape[0] * _GOLD_TOP_FRACTION)
        top = text_region[:gold_h]
        gray_top = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        blue_top = top[:, :, 0]
        binary[:gold_h] = (
            (gray_top > 170) & (blue_top > 100)
        ).astype(np.uint8) * 255

        return binary

    @staticmethod
    def _binarise_blue(text_region: np.ndarray) -> np.ndarray:
        """Unsharp-mask on V channel for blue bars.

        Blue-bar text has only ~10 levels of V-channel contrast with the
        background.  An unsharp mask amplifies local brightness differences
        before Otsu thresholding.
        """
        v = cv2.cvtColor(text_region, cv2.COLOR_BGR2HSV)[:, :, 2]
        blurred = cv2.GaussianBlur(v, (21, 21), 0)
        sharp = cv2.addWeighted(
            v.astype(np.float32), 3.0,
            blurred.astype(np.float32), -2.0, 0,
        )
        sharp = np.clip(sharp, 0, 255).astype(np.uint8)
        _, binary = cv2.threshold(
            sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        return binary

    @staticmethod
    def _binarise_yellow(text_region: np.ndarray) -> np.ndarray:
        """Inverted Otsu for dark text on yellow bars.

        Yellow team bars carry near-black text on a bright yellow
        background, the opposite polarity from red/blue/green where
        text is white-on-colour.  Plain Otsu would emit black text on a
        white background can be inverted, but
        ``THRESH_BINARY_INV`` is more deterministic and avoids the
        thresholding ambiguity when the gold first-place bar is at the
        column top (gold is bright and yellow-ish — Otsu still picks
        the foreground/background split correctly).
        """
        gray = cv2.cvtColor(text_region, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        return binary

    @staticmethod
    def _binarise_green(text_region: np.ndarray) -> np.ndarray:
        """V-channel unsharp + Otsu for green bars.

        Green bars carry white-on-colour text with similar low V-channel
        contrast to blue bars, so the same unsharp-mask + Otsu approach
        applies.  When the green team wins, the gold first-place bar at
        the column top has dark text instead of white — the winning
        player's name is best-effort and may misread.
        """
        v = cv2.cvtColor(text_region, cv2.COLOR_BGR2HSV)[:, :, 2]
        blurred = cv2.GaussianBlur(v, (21, 21), 0)
        sharp = cv2.addWeighted(
            v.astype(np.float32), 3.0,
            blurred.astype(np.float32), -2.0, 0,
        )
        sharp = np.clip(sharp, 0, 255).astype(np.uint8)
        _, binary = cv2.threshold(
            sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        return binary

    @staticmethod
    def _binarise_no_teams(text_region: np.ndarray) -> np.ndarray:
        """Hybrid threshold for white text on grey and gold no-teams bars.

        ``(gray > 170) & (blue > 100)`` isolates white text from both the
        grey player bars and the gold first-place bar without needing a
        separate gold-override pass.
        """
        gray = cv2.cvtColor(text_region, cv2.COLOR_BGR2GRAY)
        blue = text_region[:, :, 0]
        binary = ((gray > 170) & (blue > 100)).astype(np.uint8) * 255
        return binary

    # ------------------------------------------------------------------
    # Word extraction and row parsing
    # ------------------------------------------------------------------
