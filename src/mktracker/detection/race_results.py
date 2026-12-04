"""Locate race result boards and read their ranks and names with local OCR."""

from __future__ import annotations

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
from mktracker.detection.local_text import local_text_reader

# OCR region — right side of screen where result bars appear.
_ROI_X1 = 0.56
_ROI_X2 = 0.98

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
        from mktracker.detection.dark_results import has_dark_bar_contrast, read_dark_grid_for_model
        from mktracker.detection.team_results import _bands, read_team_grid_for_model, read_team_results

        if teams and len(bands := _bands(frame)) >= 3:
            if model_only:
                return read_team_grid_for_model(frame, bands, rank_reader=color_model, rank_only=rank_only)
            return read_team_results(frame)

        if not has_dark_bar_contrast(frame):
            return None
        h = frame.shape[0]
        starts = self._plus_cluster_starts(frame)
        grid_rows = self._plus_clusters_on_grid(starts, h)
        wide_step = None
        if teams and grid_rows < 4:
            wide_starts = self._plus_cluster_starts(frame, x1=.90, x2=.96)
            wide_grid = self._plus_clusters_on_grid(wide_starts, h, spacing=81 / 1080)
            if wide_grid >= 9 and wide_grid >= len(wide_starts) * .7:
                starts, grid_rows = wide_starts, wide_grid
                wide_step = round(h * 81 / 1080)
        if model_only:
            if grid_rows < 4:
                return None
            grid = read_dark_grid_for_model(frame, starts, step=wide_step,
                                            rank_reader=dark_model, rank_only=rank_only)
            if grid and teams:
                self._set_dark_format(grid, wide_step)
            return grid

        if dark_model is not None:
            return self._read_dark_board(frame, starts, grid_rows, wide_step, dark_model, teams)
        with local_text_reader() as reader:
            if reader is None:
                return None
            return self._read_dark_board(frame, starts, grid_rows, wide_step, reader, teams)

    def _read_dark_board(self, frame, starts, grid_rows, wide_step, reader, teams):
        from mktracker.detection.dark_results import read_dark_grid_for_model

        grid = None
        if grid_rows >= 4:
            grid = read_dark_grid_for_model(frame, starts, step=wide_step, rank_reader=reader)
        if grid is None:
            starts = self._plus_cluster_starts(frame, x1=.575, x2=.615)
            grid = read_dark_grid_for_model(frame, starts, rank_reader=reader)
        if grid is None:
            return None
        h, w = frame.shape[:2]
        left, right = (.887, .942) if wide_step else (.858, .904)
        score_crops = [frame[max(0, y - round(h * .020)):min(h, y + round(h * .036)),
                             round(w * left):round(w * right)]
                       for y in grid["row_centers"].values()]
        scores = reader.predict_crops(score_crops, width=64)
        if len(scores) != len(score_crops):
            return None
        plus_count = sum(text.lstrip().startswith("+") and confidence >= .5
                         for text, confidence in scores)
        if plus_count < 2:
            return {"type": "overall"} if len(grid["row_centers"]) >= 5 else None
        if teams:
            self._set_dark_format(grid, wide_step)
        return reader.read(frame, grid)

    @staticmethod
    def _set_dark_format(result: dict, wide_step: int | None) -> None:
        if wide_step:
            result["result_format"] = "team"
        elif result.get("highlighted_rank_source") in ("grid", "ocr_confident"):
            result["result_format"] = "individual"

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
