"""Detect the FINISH! screen that appears when a race ends."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader

logger = logging.getLogger(__name__)

# Tight ROI around where the FINISH! text sits (x1, y1, x2, y2 normalised).
_CENTER_ROI = (0.15, 0.33, 0.82, 0.58)

# HSV range for the orange-yellow FINISH text.
_HUE_LOW, _HUE_HIGH = 15, 35
_SAT_MIN = 150
_VAL_MIN = 180
_BRIGHT_FILL_VAL_MIN = 225
_WARM_SCENE_RATIO_MAX = 0.45

# Orange pixel ratio bounds — the full text sits in a narrow band;
# partial animations (overlapping letters) push the ratio above the max.
_PIXEL_RATIO_MIN = 0.20
_PIXEL_RATIO_MAX = 0.35

# The ROI is split into 5 vertical strips; at least _STRIP_REQUIRED of them
# must exceed the threshold so that scattered orange (GO!, environment) is
# rejected while allowing slight horizontal shifts of the text.
_STRIP_COUNT = 5
_STRIP_REQUIRED = 4
_STRIP_MIN = 0.08

# The FINISH text has a red outline (H 0-10).  Require a minimum red ratio
# in the ROI to reject desert sand / boost effects that produce diffuse
# orange without the characteristic red border.
_RED_HUE_LOW, _RED_HUE_HIGH = 0, 10
_RED_SAT_MIN = 100
_RED_VAL_MIN = 100
_RED_RATIO_MIN = 0.08
# The red outline of FINISH! reaches at least one outer quarter of the ROI.
# Require red adjacent to the yellow lettering so warm scenery does not give
# a narrow GO! banner the same apparent width.
_OUTER_OUTLINE_MIN = 0.01
_OUTLINE_SAT_MIN = 170
_OUTLINE_VAL_MIN = 140

# Horizontal spread check: FINISH! spans ~7 characters while GO! spans ~3.
# Split the ROI into finer strips and require a minimum number of contiguous
# strips with significant orange to reject narrow text like GO!.
_FINE_STRIP_COUNT = 10
_FINE_STRIP_MIN = 0.15
_FINE_CONTIGUOUS_REQUIRED = 5
# The centred FINISH! text never reaches the outermost ROI columns;
# environment orange (lava, sand) often does.
_EDGE_STRIP_MAX = 0.15

# The FINISH! text lives in a bounded horizontal band (~2/3 of ROI height).
# Tall gameplay shapes (gliders, terrain) fill nearly the entire ROI vertically.
_ROW_DENSITY_MIN = 0.15
# Relaxed enough to accept genuine FINISH! banners rendered over orange
# environments (desert tracks, pink flooring with orange signage) where
# background orange pushes the ROI's vertical orange coverage high.
# Gliders and sustained gameplay orange still get rejected via the
# centroid-y and top-quartile-row-density checks below.
_ROW_HEIGHT_RATIO_MAX = 0.95

# The FINISH! banner's letter rows are each densely filled with orange (the
# filled letter bodies span most of the banner width).  Background signs
# combine with scattered scenery orange to produce the same overall ratio
# but a thinner peak — require the 75th-percentile row density (i.e. the
# densest quartile of rows) to be at least this high.
_TOP_QUARTILE_ROW_DENSITY_MIN = 0.385

# The FINISH! banner sits in the upper portion of the ROI.  Environment orange
# (lava, fire, sand) accumulates in the lower half because it is below the
# horizon line — so the orange centroid should be in the upper half of the ROI.
_CENTROID_Y_MAX = 0.50


class RaceFinishDetector:
    """Detects the FINISH! banner displayed at the end of a race."""

    @screen_reader
    def is_active(self, frame: np.ndarray) -> bool:
        """Return True if *frame* shows the fully-displayed FINISH! text."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (
            int(w * _CENTER_ROI[0]),
            int(h * _CENTER_ROI[1]),
            int(w * _CENTER_ROI[2]),
            int(h * _CENTER_ROI[3]),
        )
        roi = frame[y1:y2, x1:x2]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([_HUE_LOW, _SAT_MIN, _VAL_MIN]),
            np.array([_HUE_HIGH, 255, 255]),
        )

        ratio = float(np.count_nonzero(mask)) / mask.size
        if self._matches_banner(hsv, mask, ratio):
            return True
        if not _PIXEL_RATIO_MIN <= ratio <= _WARM_SCENE_RATIO_MAX:
            return False

        # Bright letter fill persists when orange sand or walls bleed into
        # the surrounding strips. Check the same word geometry on that fill
        # and require an adjacent red outline at both ends of the banner.
        bright_fill = cv2.bitwise_and(mask, cv2.inRange(hsv[:, :, 2], _BRIGHT_FILL_VAL_MIN, 255))
        bright_ratio = float(np.count_nonzero(bright_fill)) / bright_fill.size
        return self._matches_banner(hsv, bright_fill, bright_ratio, require_both_ends=True)

    @staticmethod
    def _matches_banner(hsv: np.ndarray, mask: np.ndarray, ratio: float,
                        *, require_both_ends: bool = False) -> bool:
        if not _PIXEL_RATIO_MIN <= ratio <= _PIXEL_RATIO_MAX:
            return False

        # Verify the orange is spread across most of the text width.
        strip_w = mask.shape[1] // _STRIP_COUNT
        passing_strips = 0
        for i in range(_STRIP_COUNT):
            strip = mask[:, i * strip_w : (i + 1) * strip_w]
            if float(np.count_nonzero(strip)) / strip.size >= _STRIP_MIN:
                passing_strips += 1

        if passing_strips < _STRIP_REQUIRED:
            return False

        # Reject narrow text (GO!) and one-sided environment orange by
        # requiring the orange to span enough contiguous fine strips AND
        # start in the left half of the ROI (FINISH! is always centred).
        fine_w = mask.shape[1] // _FINE_STRIP_COUNT
        best_run = 0
        best_start = 0
        current_run = 0
        run_start = 0
        for i in range(_FINE_STRIP_COUNT):
            fine_strip = mask[:, i * fine_w : (i + 1) * fine_w]
            if float(np.count_nonzero(fine_strip)) / fine_strip.size >= _FINE_STRIP_MIN:
                if current_run == 0:
                    run_start = i
                current_run += 1
                if current_run > best_run:
                    best_run = current_run
                    best_start = run_start
            else:
                current_run = 0
        if best_run < _FINE_CONTIGUOUS_REQUIRED or best_start > 2:
            return False

        # Reject environment orange that bleeds into the ROI edges.
        edge_left = mask[:, :fine_w]
        edge_right = mask[:, -fine_w:]
        if (float(np.count_nonzero(edge_left)) / edge_left.size > _EDGE_STRIP_MAX
                or float(np.count_nonzero(edge_right)) / edge_right.size > _EDGE_STRIP_MAX):
            return False

        # Reject tall shapes (gliders, terrain) that span most of the ROI
        # vertically. The FINISH! banner lives in a bounded horizontal band.
        row_density = np.count_nonzero(mask, axis=1) / mask.shape[1]
        rows_with_orange = int(np.count_nonzero(row_density >= _ROW_DENSITY_MIN))
        if rows_with_orange > _ROW_HEIGHT_RATIO_MAX * mask.shape[0]:
            return False

        # Background signage can produce a banner-shaped overall orange
        # ratio but without the concentrated peak that filled banner letters
        # create.  Require the top-quartile row density to exceed a floor.
        if float(np.percentile(row_density, 75)) < _TOP_QUARTILE_ROW_DENSITY_MIN:
            return False

        # FINISH! text sits in the upper half of the ROI; environment orange
        # (lava, fire) accumulates below the horizon and pushes the centroid low.
        ys = np.where(mask > 0)[0]
        if len(ys) > 0 and ys.mean() / mask.shape[0] > _CENTROID_Y_MAX:
            return False

        # The FINISH text has a red outline that gameplay orange lacks.
        red_mask = cv2.inRange(
            hsv,
            np.array([_RED_HUE_LOW, _RED_SAT_MIN, _RED_VAL_MIN]),
            np.array([_RED_HUE_HIGH, 255, 255]),
        )
        red_ratio = float(np.count_nonzero(red_mask)) / red_mask.size
        if red_ratio < _RED_RATIO_MIN:
            return False
        kernel_size = max(3, round(mask.shape[1] / 100)) | 1
        saturated_red = cv2.inRange(
            hsv, (_RED_HUE_LOW, _OUTLINE_SAT_MIN, _OUTLINE_VAL_MIN), (_RED_HUE_HIGH, 255, 255),
        )
        letter_outline = cv2.bitwise_and(
            saturated_red, cv2.dilate(mask, np.ones((kernel_size, kernel_size), dtype=np.uint8)),
        )
        quarter = mask.shape[1] // 4
        outlines = [np.count_nonzero(edge) / edge.size for edge in (
            letter_outline[:, :quarter], letter_outline[:, -quarter:],
        )]
        coverage = min(outlines) if require_both_ends else max(outlines)
        return coverage >= _OUTER_OUTLINE_MIN
