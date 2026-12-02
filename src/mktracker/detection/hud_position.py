"""Local, conservative shape matching for the single-player race-position HUD.

Templates include the ordinal suffix, so ordinary numbers in menus/results
are not accepted. No network calls or writes are made while reading frames.
"""
from pathlib import Path

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
from mktracker.detection.template_correlation import TemplateCorrelator


@screen_reader
def position_masks(frame: np.ndarray, *, faded: bool = False) -> list[np.ndarray]:
    """Find numeral/suffix silhouettes within a broad lower-right search area."""
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    # Search for aligned numeral/suffix shapes instead of requiring the
    # baseline or right edge to match one recording's black borders.
    roi = frame[int(h * .65):h, int(w * .65):w]
    roi = cv2.resize(roi, (round(roi.shape[1] * 378 / roi.shape[0]), 378),
                     interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    blue = (hue >= 80) & (hue <= 115)
    warm = (hue <= 35) | (hue >= 140)
    if faded:
        # Alpha blending both desaturates the fill and changes its hue. On
        # bright backgrounds the translucent outline can join numeral and
        # suffix; brighter thresholds separate the fill from that outline.
        colors = [((hue >= 80) & (hue <= 150), 10, 40),
                  ((hue >= 70) & (hue <= 150), 15, 40),
                  ((hue >= 70) & (hue <= 105), 40, 40)]
        colors += [(color, 40, brightness)
                   for color in (blue, warm) for brightness in (150, 180, 200)]
    else:
        colors = [((hue >= 80) & (hue <= 103) & (sat > 150), 90, 100),
                  (blue, 90, 100), (warm, 65, 150),
                  ((hue <= 18) | (hue >= 170), 90, 150),
                  ((hue <= 18) | (hue >= 170), 90, 180),
                  ((hue <= 18) | (hue >= 170), 90, 200),
                  ((hue <= 18) | (hue >= 170), 90, 100), (hue <= 30, 90, 100)]
    results = []
    for color, saturation, brightness in colors:
        mask = (color & (sat > saturation) & (val > brightness)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        digits = [i for i in range(1, n)
                  if 90 <= stats[i, 3] <= 220 and 18 <= stats[i, 2] <= 260
                  and stats[i, 4] >= 500 and stats[i, 1] > 0
                  and stats[i, 1] + stats[i, 3] < 377
                  and stats[i, 0] > 0 and stats[i, 0] + stats[i, 2] < roi.shape[1] - 1]
        if not digits:
            continue
        right = max(stats[i, 0] + stats[i, 2] for i in digits)
        bottom = max(stats[i, 1] + stats[i, 3] for i in digits)
        suffix = [i for i in range(1, n) if i not in digits
                  and 23 <= stats[i, 3] <= 85 and stats[i, 4] >= 400
                  and stats[i, 2] <= 100 and stats[i, 0] + stats[i, 2] < roi.shape[1] - 1
                  and abs(stats[i, 1] + stats[i, 3] - bottom) <= 15
                  and right - 70 <= stats[i, 0] <= right + 55
                  and bottom - 90 <= stats[i, 1] <= bottom + 10]
        if not suffix:
            continue
        selected = digits + suffix
        silhouette = np.isin(labels, selected).astype(np.uint8) * 255
        ys, xs = np.where(silhouette)
        # Tiny compression bridges can attach a background speck to a digit.
        # Ink quantiles prevent that speck from changing the normalized scale.
        top, bottom = np.quantile(ys, [.015, .995]).astype(int)
        left, right = np.quantile(xs, [.005, .995]).astype(int)
        cut = silhouette[top:bottom+1, left:right+1]
        # Small aspect variations compensate for padding followed by capture
        # resizing. Keep the range narrow so 1st and 11th stay distinct.
        for aspect in (.9, .95, 1., 1.05, 1.1):
            scale = min(120 / (cut.shape[1] * aspect), 100 / cut.shape[0])
            resized = cv2.resize(cut, (max(1, round(cut.shape[1]*scale*aspect)),
                                      max(1, round(cut.shape[0]*scale))))
            canvas = np.zeros((108, 128), np.uint8)
            canvas[4:4+resized.shape[0], 4:4+resized.shape[1]] = resized
            results.append(canvas)
    return results


class HudPositionReader:
    """Read 1st–24th in a single-player HUD; reject missing/ambiguous shapes.

    Templates cover the colored 12-player recordings and orange 24-player
    footage. Other layouts need reference footage before being supported.
    """

    def __init__(self) -> None:
        self.templates = []
        template_dir = Path(__file__).parent / "position_templates"
        for path in sorted(template_dir.glob("*.png")):
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            self.templates.append((int(path.stem.split("-")[0]), mask > 127))
        # Pastel 2nd/3rd fills in the neutral HUD merge with the background
        # under color thresholding. Their dark outlines remain distinct.
        self.edge_templates = []
        for path in sorted((template_dir / "neutral_edges").glob("*.png")):
            edge = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            self.edge_templates.append((int(path.stem.split("-")[0]),
                                        cv2.resize(edge, None, fx=.5, fy=.5,
                                                   interpolation=cv2.INTER_AREA)))
        self._edge_ranks = []
        candidates = []
        for rank, template in self.edge_templates:
            for scale in np.arange(.85, 1.151, .025):
                self._edge_ranks.append(rank)
                candidates.append(cv2.resize(template, None, fx=scale, fy=scale,
                                             interpolation=cv2.INTER_AREA))
        self._edge_correlator = TemplateCorrelator(candidates)

    @screen_reader
    def read(self, frame: np.ndarray) -> int | None:
        rank = self._match(position_masks(frame), minimum=.76, margin=.065)
        if rank is not None:
            # During a blue 11th-place flash, one leading digit can disappear
            # from the saturated mask while the broader mask still contains
            # both digits. Do not accept that partial silhouette as 1st.
            if rank == 1:
                faded_rank = self._match(position_masks(frame, faded=True),
                                         minimum=.78, margin=.10)
                if faded_rank == 11:
                    return faded_rank
            return rank
        # This is new evidence from the current frame, never a held-over rank.
        # Broader color masks require stronger shape agreement and separation.
        rank = self._match(position_masks(frame, faded=True), minimum=.78, margin=.10)
        return rank if rank is not None else self._match_neutral_edges(frame)

    def _match_neutral_edges(self, frame: np.ndarray) -> int | None:
        """Read solid pastel 2nd/3rd outlines when color masks cannot isolate them."""
        if frame is None or frame.size == 0 or not self.edge_templates:
            return None
        h, w = frame.shape[:2]
        roi = frame[int(h * .65):, int(w * .65):]
        roi = cv2.resize(roi, (round(roi.shape[1] * 378 / roi.shape[0]), 378),
                         interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 80, 160)
        edges = cv2.resize(edges, None, fx=.5, fy=.5,
                           interpolation=cv2.INTER_AREA)
        scores = {}
        # The outline supplies evidence even when added padding changes HUD
        # scale. Search every original location and scale, sharing the image
        # transform and normalization across all reference templates.
        for rank, values in zip(self._edge_ranks, self._edge_correlator.scores(edges)):
            score = cv2.minMaxLoc(values)[1]
            scores[rank] = max(score, scores.get(rank, 0))
        ranked = sorted(scores, key=scores.get, reverse=True)
        if (not ranked or scores[ranked[0]] < .60 or
                len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < .12):
            return None
        return ranked[0]

    def _match(self, masks: list[np.ndarray], *, minimum: float, margin: float) -> int | None:
        scores = {}
        for mask in masks:
            mask = mask > 127
            for rank, template in self.templates:
                union = np.count_nonzero(mask | template)
                score = np.count_nonzero(mask & template) / max(1, union)
                scores[rank] = max(score, scores.get(rank, 0))
        ranked = sorted(scores, key=scores.get, reverse=True)
        if not ranked:
            return None
        best = ranked[0]
        if scores[best] < minimum or (len(ranked) > 1 and scores[best] - scores[ranked[1]] < margin):
            return None
        return best
