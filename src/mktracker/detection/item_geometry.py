"""Locate the reserve-slot outline independently of the displayed item art."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ItemGeometry:
    x: float
    y: float
    scale: float
    score: float

    def align(self, frame: np.ndarray, *, dx: int = 0, dy: int = 0) -> np.ndarray:
        factor = 1 / self.scale
        transform = np.float32([[factor, 0, 90 - self.x * factor + dx],
                                [0, factor, 35 - self.y * factor + dy]])
        return cv2.warpAffine(frame, transform, (1920, 1080))


class ItemHudLocator:
    """Find the small rounded slot's outer edges, not a particular item icon.

    The location may be reused as a search hint, but is revalidated on every
    frame. No item reading or hidden HUD is carried over between frames.
    """

    def __init__(self) -> None:
        self.templates = [cv2.dilate(cv2.imread(str(path), 0), np.ones((3, 3), np.uint8))
                          for path in sorted((Path(__file__).parent / "item_slot_templates").glob("*.png"))
                          if not path.stem.endswith("-main")]
        self.main_templates = [cv2.dilate(cv2.imread(str(path), 0), np.ones((3, 3), np.uint8))
                               for path in sorted((Path(__file__).parent / "item_slot_templates").glob("*-main.png"))]
        self.main_mask = np.zeros((210, 215), np.uint8)
        self.main_mask[30:180, 175:210] = 255
        self.main_mask[170:205, 30:180] = 255
        self.mask = np.zeros((130, 125), np.uint8)
        self.mask[20:105, 100:125] = 255
        self.mask[100:130, 15:105] = 255
        self.mask[:25, 15:105] = 255
        self.mask[20:105, :20] = 255
        self.mask_values = (self.mask > 0).astype(np.float32)
        self.features = [(template > 0).astype(np.float32) * self.mask_values
                         for template in self.templates]
        self.small_mask = cv2.resize(self.mask_values, (62, 65), interpolation=cv2.INTER_NEAREST)
        self.small_features = [cv2.resize((template > 0).astype(np.float32), (62, 65),
                                         interpolation=cv2.INTER_AREA) * self.small_mask
                               for template in self.templates]
        self.hint: tuple[tuple[int, ...], ItemGeometry] | None = None

    @staticmethod
    def _scores(binary, features, mask):
        # The same masked image norm is shared by every reference. OpenCV's
        # masked NCC recomputes it for each template; binary edge maps let us
        # reuse it without changing the correlation score.
        energy = np.maximum(cv2.matchTemplate(binary * binary, mask, cv2.TM_CCORR), 0)
        for template in features:
            numerator = cv2.matchTemplate(binary, template, cv2.TM_CCORR)
            denominator = np.sqrt(energy * (template * template).sum())
            scores = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                               where=energy >= 4)
            yield scores

    def _full_match(self, edges: np.ndarray) -> tuple[float, int, int]:
        if edges.shape[0] < 130 or edges.shape[1] < 125:
            return 0., 0, 0
        best = (0., 0, 0)
        for scores in self._scores((edges > 0).astype(np.float32), self.features, self.mask_values):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > best[0]:
                best = score, x, y
        return best

    def _match(self, image: np.ndarray, *, coarse: bool = False) -> tuple[float, int, int]:
        edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 100)
        if not coarse or edges.shape[0] < 260 or edges.shape[1] < 250:
            return self._full_match(edges)
        small = cv2.resize(edges, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) / np.float32(255)
        rx, ry = edges.shape[1] / small.shape[1], edges.shape[0] / small.shape[0]
        best = (0., 0, 0)
        for scores in self._scores(small, self.small_features, self.small_mask):
            _, _, _, (x, y) = cv2.minMaxLoc(scores)
            left, top = max(0, round(x * rx) - 6), max(0, round(y * ry) - 6)
            score, dx, dy = self._full_match(edges[top:top + 142, left:left + 137])
            if score > best[0]:
                best = score, left + dx, top + dy
        return best

    def locate(self, frame: np.ndarray) -> ItemGeometry | None:
        h, w = frame.shape[:2]
        if h < 360 or w < 640 or not self.templates:
            return None
        # A validated local hint avoids a scale pyramid during normal playback.
        if self.hint is not None and self.hint[0] == frame.shape:
            hint = self.hint[1]
            x0, y0 = max(0, round(hint.x - 8 * hint.scale)), max(0, round(hint.y - 8 * hint.scale))
            region = frame[y0:round(hint.y + 138 * hint.scale),
                           x0:round(hint.x + 133 * hint.scale)]
            scaled = cv2.resize(region, None, fx=1 / hint.scale, fy=1 / hint.scale)
            score, x, y = self._match(scaled)
            if score >= .32:
                found = ItemGeometry(x0 + x * hint.scale, y0 + y * hint.scale, hint.scale, score)
                self.hint = frame.shape, found
                return found
        base = min(w / 1920, h / 1080)
        scales = {round(base * factor, 4) for factor in (.9, .95, 1., 1.05, 1.1)}
        if .8 <= base <= 1.25:
            scales.add(1.)
        search = frame[:round(h * .35), :round(w * .4)]
        best: ItemGeometry | None = None
        best_support = 0.
        for scale in sorted(scales):
            image = cv2.resize(search, None, fx=1 / scale, fy=1 / scale,
                               interpolation=cv2.INTER_AREA)
            score, x, y = self._match(image, coarse=True)
            if score >= .32:
                found = ItemGeometry(x * scale, y * scale, scale, score)
                # Both slot frames must fit the same scale/translation. Item
                # artwork can partly cover one outline; its remaining edge
                # still disambiguates an oversized reserve-slot match.
                support = score + .25 * self._main_support(frame, found)
                if best is None or support > best_support:
                    best, best_support = found, support
        self.hint = (frame.shape, best) if best is not None else None
        return best

    def _main_support(self, frame: np.ndarray, geometry: ItemGeometry) -> float:
        scale = 1 / geometry.scale
        transform = np.float32([[scale, 0, -125 - geometry.x * scale],
                                [0, scale, -5 - geometry.y * scale]])
        patch = cv2.warpAffine(frame, transform, (215, 210))
        edges = cv2.Canny(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 40, 100)
        scores = [float(cv2.matchTemplate(edges, template, cv2.TM_CCORR_NORMED,
                                         mask=self.main_mask)[0, 0])
                  for template in self.main_templates]
        return max((score for score in scores if np.isfinite(score)), default=0.)
