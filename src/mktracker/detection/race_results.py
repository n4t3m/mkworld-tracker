"""Detect and read race result placements from the post-race results screen.

After a race ends, the game displays each player's placement with a ``+N``
point differential.  When the ``+`` disappears the view transitions to
overall standings.  This module detects which phase is shown and reads
placement numbers and player names from the race-result rows.

Two preprocessing paths are supported:

* **No-teams mode** — grey semi-transparent bars with white text.  A hybrid
  threshold ``(grayscale > 170) & (blue > 100)`` isolates the text while
  filtering the gold first-place bar.

* **Teams mode** — red / blue opaque bars where the text takes on the bar
  colour.  A Gaussian-blur + Otsu on the HSV *V* channel is used for names,
  and an adaptive-threshold cluster check on a narrow strip detects ``+``.

* **Dark fallback** — translucent dark bars with white text.  A regular
  ``+points`` grid locates each row so its rank and name can be read in
  separate crops.
"""

from __future__ import annotations

import logging
import re

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
import pytesseract

logger = logging.getLogger(__name__)

# OCR region — right side of screen where result bars appear.
_ROI_X1 = 0.56
_ROI_X2 = 0.98

# X-position zones (normalised to full frame width).
_PLACEMENT_X_MAX = 0.62  # placement numbers live left of here
_ICON_X_MIN = 0.62       # character icon area (skip)
_ICON_X_MAX = 0.66
_NAME_X_MAX = 0.82       # player names live between ICON_X_MAX and here
_SCORE_X_MIN = 0.82      # +N differentials and totals are right of here

# Minimum detected name-rows to consider the frame as showing overall results.
_MIN_ROWS_FOR_OVERALL = 5

# Plus-column strip for team-mode cluster detection.
_PLUS_STRIP_X1 = 0.84
_PLUS_STRIP_X2 = 0.90
_PLUS_MIN_CLUSTERS = 3

# Result bars are ~77px tall on a 1080p frame — use this to check that
# the ``+N`` clusters lie on a regular vertical grid.
_ROW_SPACING_FRACTION = 77 / 1080
_PLUS_GRID_MIN_RATIO = 0.6


class RaceResultDetector:
    """Detects race-result rows and reads placement / name data."""

    @screen_reader
    def detect(
        self,
        frame: np.ndarray,
        *,
        teams: bool = False,
        model_only: bool = False,
        dark_model=None,
        color_model=None,
        rank_only: bool = False,
    ) -> dict | None:
        """Analyse *frame* for race results.

        Parameters
        ----------
        frame:
            BGR video frame.
        teams:
            When ``True`` use the team-colour preprocessing path
            (red/blue bars instead of grey).

        Returns
        -------
        dict or None
            ``{"type": "race", "results": [(placement, name), ...]}``
            when race results with ``+`` differentials are visible.

            ``{"type": "overall"}`` when overall standings are shown
            (result bars without any ``+`` sign).

            ``None`` when no result rows are detected.
        """
        dark = None
        if teams:
            from mktracker.detection.team_results import _bands, read_team_grid_for_model, read_team_results
            bands = _bands(frame)
            if model_only:
                if len(bands) >= 3:
                    return read_team_grid_for_model(
                        frame, bands, rank_reader=color_model, rank_only=rank_only)
            else:
                colored = read_team_results(frame)
                if colored is not None or len(bands) >= 3:
                    return colored
            from mktracker.detection.dark_results import (
                add_highlighted_row, has_dark_bar_contrast, read_dark_grid_for_model,
                read_dark_results,
            )
            starts = self._plus_cluster_starts(frame)
            grid_rows = self._plus_clusters_on_grid(starts, frame.shape[0])
            step = None
            if grid_rows < 4 and has_dark_bar_contrast(frame):
                # Some 24-player team rooms place the +points farther right
                # and use an 81px row pitch. Require most of the visible
                # score column to form a grid before using that layout.
                wide_starts = self._plus_cluster_starts(frame, x1=.90, x2=.96)
                wide_grid = self._plus_clusters_on_grid(
                    wide_starts, frame.shape[0], spacing=81 / 1080)
                if wide_grid >= 9 and wide_grid >= len(wide_starts) * .7:
                    starts, grid_rows, step = wide_starts, wide_grid, round(frame.shape[0] * 81 / 1080)
            if (grid_rows >= 4
                    and has_dark_bar_contrast(frame)):
                if model_only:
                    grid = read_dark_grid_for_model(frame, starts, step=step,
                                                    rank_reader=dark_model,
                                                    rank_only=rank_only)
                    if grid:
                        self._set_dark_format(grid, step)
                    return grid
                dark = read_dark_results(frame, starts, step=step)
                if dark is not None and grid_rows >= 7:
                    self._set_dark_format(add_highlighted_row(dark, frame), step)
                    return dark
            if model_only:
                return None
        elif model_only:
            from mktracker.detection.dark_results import (
                has_dark_bar_contrast, read_dark_grid_for_model,
            )
            starts = self._plus_cluster_starts(frame)
            if (dark_model is not None
                    and self._plus_clusters_on_grid(starts, frame.shape[0]) >= 4
                    and has_dark_bar_contrast(frame)):
                return read_dark_grid_for_model(
                    frame, starts, rank_reader=dark_model, rank_only=rank_only)
            return None
        h, w = frame.shape[:2]
        x1 = int(w * _ROI_X1)
        x2 = int(w * _ROI_X2)
        roi = frame[:, x1:x2]

        if teams:
            binary = self._binarise_teams(roi)
            has_plus = self._has_plus_clusters(frame)
        else:
            binary = self._binarise_default(roi)
            has_plus = None  # determined from OCR below

        ocr_input = cv2.resize(binary, None, fx=2, fy=2,
                               interpolation=cv2.INTER_CUBIC)

        data = pytesseract.image_to_data(
            ocr_input, config="--psm 6",
            output_type=pytesseract.Output.DICT,
        )

        words = self._extract_words(data, x1, w, h)
        rows = self._group_into_rows(words)

        parsed_rows: list[tuple[int, int | None, str]] = []

        for row_words in rows:
            y_center, placement, name, row_has_plus = self._parse_row(
                row_words,
            )
            # In default mode, derive has_plus from the OCR output.
            if has_plus is None and row_has_plus:
                has_plus = True
            if name:
                parsed_rows.append((y_center, placement, name))

        if has_plus is None:
            has_plus = False

        if not parsed_rows:
            if dark is not None:
                from mktracker.detection.dark_results import add_highlighted_row
                return add_highlighted_row(dark, frame)
            return None

        results = self._fix_placements(parsed_rows)

        if has_plus and len(results) >= 3:
            race = {"type": "race", "results": results}
            # The generic grey-table path also has a fixed 77px row grid.
            # Locate it from independently read rank digits so a model can
            # inspect rows whose legacy name OCR returned no text.
            anchors = [(y, rank) for y, rank, _ in parsed_rows if rank is not None]
            step = h * _ROW_SPACING_FRACTION
            if len(anchors) >= 3:
                phases = np.array([y - (rank - 1) * step for y, rank in anchors])
                phase = float(np.median(phases))
                if int(np.count_nonzero(np.abs(phases - phase) <= step * .2)) >= 3:
                    low, high = min(y for y, _ in anchors), max(y for y, _ in anchors)
                    race["row_centers"] = {
                        rank: round(phase + (rank - 1) * step)
                        for rank in range(1, 25)
                        if low - step * .6 <= phase + (rank - 1) * step <= high + step * .6
                    }
            if teams:
                from mktracker.detection.dark_results import add_highlighted_row
                if dark is not None:
                    # The row-specific dark-screen reader has both a tighter crop
                    # and real OCR confidences. Keep the legacy pass only for
                    # ranks absent from that reader (usually a scrolling tail).
                    merged = dict(race["results"])
                    merged.update(dark["results"])
                    race["results"] = sorted(merged.items())
                    race["confidences"] = dark["confidences"]
                    race["row_centers"] = dark["row_centers"]
                return add_highlighted_row(race, frame)
            return race

        if dark is not None:
            from mktracker.detection.dark_results import add_highlighted_row
            return add_highlighted_row(dark, frame)

        if len(results) >= _MIN_ROWS_FOR_OVERALL:
            return {"type": "overall"}

        return None

    # ------------------------------------------------------------------
    # Binarisation strategies
    # ------------------------------------------------------------------

    @staticmethod
    def _set_dark_format(result: dict, wide_step: int | None) -> None:
        if wide_step:
            result["result_format"] = "team"
        elif result.get("highlighted_rank_source") in ("grid", "ocr_confident"):
            result["result_format"] = "individual"

    @staticmethod
    def _binarise_default(roi: np.ndarray) -> np.ndarray:
        """Hybrid threshold for grey / gold bars (no-teams mode)."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blue = roi[:, :, 0]
        return ((gray > 170) & (blue > 100)).astype(np.uint8) * 255

    @staticmethod
    def _binarise_teams(roi: np.ndarray) -> np.ndarray:
        """Blur + Otsu on V channel for coloured team bars.

        The gold first-place bar is the same regardless of team mode, so
        the top portion also gets the default hybrid threshold OR'd in.
        """
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        v_blur = cv2.GaussianBlur(v, (5, 5), 0)
        _, binary = cv2.threshold(
            v_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        # The gold first-place bar sits in roughly the top 10% of the ROI.
        # The V-channel Otsu turns the entire gold bar white (V ≈ 240 for
        # both text and background), making text unreadable.  Replace the
        # top portion with the hybrid threshold which cleanly isolates
        # the white text from the gold background.
        gold_h = int(roi.shape[0] * 0.10)
        top = roi[:gold_h]
        gray_top = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        blue_top = top[:, :, 0]
        binary[:gold_h] = ((gray_top > 170) & (blue_top > 100)).astype(
            np.uint8,
        ) * 255

        return binary

    @staticmethod
    def _plus_cluster_starts(frame: np.ndarray, *, x1: float = _PLUS_STRIP_X1,
                             x2: float = _PLUS_STRIP_X2) -> list[int]:
        """Return y-coordinates of ``+N`` clusters in the plus column."""
        h, w = frame.shape[:2]
        strip = frame[:, int(w * x1):int(w * x2)]
        v = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)[:, :, 2]
        binary = cv2.adaptiveThreshold(
            v, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, -15,
        )
        bright_per_row = binary.mean(axis=1)

        starts: list[int] = []
        in_cluster = False
        cluster_start = 0
        for y in range(h):
            if bright_per_row[y] > 30 and not in_cluster:
                cluster_start = y
                in_cluster = True
            elif bright_per_row[y] <= 30 and in_cluster:
                if y - cluster_start >= 8:
                    starts.append(cluster_start)
                in_cluster = False
        if in_cluster and h - cluster_start >= 8:
            starts.append(cluster_start)
        return starts

    @classmethod
    def _has_plus_clusters(cls, frame: np.ndarray) -> bool:
        """Detect ``+N`` text in the plus column via adaptive-V clusters.

        Works for both team and non-team frames.  The ``+`` column is a
        narrow vertical strip; each ``+N`` creates a bright cluster in
        the adaptive-threshold output.  Three or more clusters indicate
        race results.
        """
        return len(cls._plus_cluster_starts(frame)) >= _PLUS_MIN_CLUSTERS

    @staticmethod
    def _plus_clusters_on_grid(starts: list[int], frame_h: int,
                               *, spacing: float = _ROW_SPACING_FRACTION) -> int:
        """Count cluster starts that fit a regular vertical grid.

        Race results place one ``+N`` cluster per row, so cluster y
        positions lie on a periodic grid with period ≈ one row height
        (~77px on 1080p).  Gameplay frames produce clusters at
        irregular y positions (scenery, HUD, rank badge), so only a
        small fraction fit any common grid.
        """
        if len(starts) < _PLUS_MIN_CLUSTERS:
            return 0
        period = frame_h * spacing
        tolerance = max(8.0, period * 0.13)
        best_count = 0
        for base in starts:
            count = 0
            for s in starts:
                d = abs(s - base) % period
                d = min(d, period - d)
                if d <= tolerance:
                    count += 1
            if count > best_count:
                best_count = count
        return best_count

    @staticmethod
    def _has_bar_transitions(frame: np.ndarray) -> bool:
        """Check for sharp horizontal brightness transitions in the result
        bar region.  Result bars create distinct brightness steps between
        adjacent rows; gameplay frames have smooth gradients instead.
        """
        h, w = frame.shape[:2]
        roi = frame[:, int(w * _ROI_X1):int(w * _ROI_X2)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        row_means = gray.mean(axis=1)
        diffs = np.abs(np.diff(row_means))
        return int(np.sum(diffs > 15)) >= 8

    @staticmethod
    def _has_uniform_bar_rows(frame: np.ndarray) -> bool:
        """Check that the result-bar column contains enough horizontally
        uniform rows.  Result bars have solid-colour backgrounds, so many
        rows show low horizontal pixel variation.  Gameplay scenery in the
        same x-range varies along each row, so very few rows are uniform.
        """
        h, w = frame.shape[:2]
        roi = frame[:, int(w * _ROI_X1):int(w * _ROI_X2)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        row_std = gray.std(axis=1)
        uniform_rows = int(np.sum(row_std < 20))
        return uniform_rows >= int(h * 0.08)

    @screen_reader
    def has_race_results(self, frame: np.ndarray) -> bool:
        """Return ``True`` if the frame shows race results with ``+`` signs.

        Combines four cheap checks to reject gameplay frames that would
        otherwise cause false positives:

        * ``_plus_cluster_starts`` / ``_plus_clusters_on_grid`` — enough
          ``+N`` clusters in the differential column, AND most of them
          lie on a regular ~one-row-height grid.  Gameplay produces many
          clusters at irregular positions (scenery, HUD, rank badge)
          that fail the grid check even when the count passes.
        * ``_has_bar_transitions`` — sharp row-to-row brightness steps
          from the stacked result bars.
        * ``_has_uniform_bar_rows`` — enough horizontally uniform rows,
          since bar backgrounds are solid-colour while gameplay scenery
          varies along each row.
        """
        starts = self._plus_cluster_starts(frame)
        if len(starts) >= _PLUS_MIN_CLUSTERS:
            on_grid = self._plus_clusters_on_grid(starts, frame.shape[0])
            if (on_grid >= _PLUS_MIN_CLUSTERS and
                    on_grid / len(starts) >= _PLUS_GRID_MIN_RATIO and
                    self._has_bar_transitions(frame) and
                    self._has_uniform_bar_rows(frame)):
                return True
        # The 12-player colored board puts its +points outside the older
        # generic strip. Its solid team bars and compact yellow +point
        # lettering supply an independent, non-OCR result signal.
        return self.has_colored_race_results(frame)

    @screen_reader
    def has_colored_race_results(self, frame: np.ndarray, *, min_rows: int = 3) -> bool:
        """Require actual team bars before trusting the colored +points signal."""
        from mktracker.detection.team_results import _bands, _layout_shift, _plus_rows
        bands = _bands(frame)
        return (len(bands) >= min_rows and
                _plus_rows(frame, bands, _layout_shift(frame, bands)) >= 2)

    # ------------------------------------------------------------------
    # Word extraction and row parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_words(
        data: dict,
        x_offset: int,
        frame_w: int,
        frame_h: int = 0,
    ) -> list[dict]:
        words = []
        # Result bars never appear in the topmost or bottommost rows;
        # anything there is sky noise or game-world text (signs, HUD).
        min_y = frame_h * 0.02
        max_y = frame_h * 0.92
        for i in range(len(data["text"])):
            text = data["text"][i].strip()
            conf = int(data["conf"][i])
            if not text or conf < 20:
                continue
            ox = data["left"][i] // 2 + x_offset
            oy = data["top"][i] // 2
            oh = data["height"][i] // 2
            y_mid = oy + oh // 2
            if y_mid < min_y or y_mid > max_y:
                continue
            ow = data["width"][i] // 2
            # Use the horizontal centre for zone classification so that
            # names starting near the icon boundary are not misclassified.
            cx = ox + ow // 2
            words.append({
                "text": text,
                "x": ox,
                "nx": cx / frame_w,
                "y": oy + oh // 2,
                "conf": conf,
            })
        return words

    @staticmethod
    def _group_into_rows(words: list[dict]) -> list[list[dict]]:
        if not words:
            return []
        words.sort(key=lambda w: w["y"])
        rows: list[list[dict]] = [[words[0]]]
        for w in words[1:]:
            if abs(w["y"] - rows[-1][-1]["y"]) > 25:
                rows.append([w])
            else:
                rows[-1].append(w)
        return rows

    @staticmethod
    def _parse_row(
        row_words: list[dict],
    ) -> tuple[int, int | None, str | None, bool]:
        """Return ``(y_center, placement, name, has_plus)``."""
        row_words.sort(key=lambda w: w["x"])
        placement: int | None = None
        name_parts: list[str] = []
        has_plus = False
        y_center = sum(w["y"] for w in row_words) // len(row_words)

        for w in row_words:
            text = w["text"]
            nx = w["nx"]

            # Score / plus area
            if nx >= _SCORE_X_MIN:
                if re.match(r"^[+#]\d+$", text):
                    has_plus = True
                continue

            # Icon area — skip
            if _ICON_X_MIN <= nx < _ICON_X_MAX:
                continue

            # Placement number area
            if nx < _PLACEMENT_X_MAX:
                clean = re.sub(r"[^0-9]", "", text)
                if clean and placement is None:
                    try:
                        num = int(clean)
                        if 1 <= num <= 24:
                            placement = num
                    except ValueError:
                        pass
                continue

            # Name area (ICON_X_MAX .. NAME_X_MAX)
            clean = re.sub(r"[^A-Za-z0-9\s'\-.]", "", text).strip()
            # Skip all-digit artefacts and single-char lowercase noise
            if not clean or clean.isdigit():
                continue
            if len(clean) == 1 and not clean[0].isupper():
                continue
            name_parts.append(clean)

        name = " ".join(name_parts) if name_parts else None
        return y_center, placement, name, has_plus

    # ------------------------------------------------------------------
    # Placement correction
    # ------------------------------------------------------------------

    @staticmethod
    def _fix_placements(
        parsed_rows: list[tuple[int, int | None, str]],
    ) -> list[tuple[int, str]]:
        """Infer missing placements using sequential numbering.

        Result rows are always consecutive (e.g. 1-13, 8-20), but OCR may
        miss some rows entirely, leaving gaps in the detected list.  This
        method uses the y-position spacing to detect those gaps and assign
        correct placement numbers even when rows are missing.
        """
        parsed_rows.sort(key=lambda r: r[0])
        n = len(parsed_rows)
        if n < 2:
            return [(p if p else 0, name) for _, p, name in parsed_rows]

        # ---- estimate row spacing from the y-positions ------------------
        # Each inter-row gap is a candidate for the single-row spacing.
        # Try every unique gap value and keep whichever yields the most
        # anchor agreements.  On ties, prefer lower candidate_first
        # (earlier placement) to avoid systematic off-by-one shifts.
        gaps = [
            parsed_rows[i + 1][0] - parsed_rows[i][0] for i in range(n - 1)
        ]

        best_first: int | None = None
        best_score = -1
        best_max_idx = float("inf")
        best_gap = 1

        y0 = parsed_rows[0][0]

        for gap in set(gaps):
            if gap <= 0:
                continue

            row_indices = [
                round((r[0] - y0) / gap) for r in parsed_rows
            ]
            max_idx = max(row_indices)

            for i, (_, p, _) in enumerate(parsed_rows):
                if p is None:
                    continue
                candidate = p - row_indices[i]
                if candidate < 1:
                    continue
                score = sum(
                    1
                    for j, (_, pp, _) in enumerate(parsed_rows)
                    if pp is not None and pp == candidate + row_indices[j]
                )
                # Prefer: higher score > lower candidate > smaller max index
                # (smaller max index avoids over-segmentation from tiny gaps).
                better = (
                    score > best_score
                    or (score == best_score and score > 0 and (
                        best_first is None
                        or candidate < best_first
                        or (candidate == best_first and max_idx < best_max_idx)
                    ))
                )
                if better:
                    best_score = score
                    best_first = candidate
                    best_max_idx = max_idx
                    best_gap = gap

        if best_first is not None and best_score >= 1:
            # Recompute row indices with the winning gap.
            row_indices = [
                round((r[0] - y0) / best_gap) for r in parsed_rows
            ]
            return [
                (best_first + row_indices[i], name)
                for i, (_, _, name) in enumerate(parsed_rows)
                if 1 <= best_first + row_indices[i] <= 24
            ]

        # Fallback — keep whatever placements were detected.
        return [(p if p else 0, name) for _, p, name in parsed_rows]
