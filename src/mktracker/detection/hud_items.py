"""Local, frame-independent reading of the full-screen item HUD."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


ITEM_NAMES = {
    "banana": "Banana", "triple_banana": "Triple Banana",
    "blooper": "Blooper", "boo": "Boo", "bullet_bill": "Bullet Bill",
    "double_mushroom": "Double Mushroom", "triple_mushroom": "Triple Mushroom",
    "golden_mushroom": "Golden Mushroom",
    "green_shell": "Green Shell", "double_green_shell": "Two Green Shells",
    "triple_green_shell": "Triple Green Shell",
    "hammer": "Hammer",
    "ice_flower": "Ice Flower", "lightning": "Lightning",
    "mega_mushroom": "Mega Mushroom", "mushroom": "Mushroom",
    "red_shell": "Red Shell", "triple_red_shell": "Triple Red Shell",
    "star": "Star", "super_horn": "Super Horn",
}


class HudItemReader:
    """Read the large, upper-left item slot in 1080p single-player footage.

    Templates are real icon crops from separate recordings. A reading requires
    both the cyan slot edge and a close, unambiguous appearance match. Unknown
    icons and hidden HUDs return None; a visible, dark vacant slot returns
    ``empty``. No state is carried between frames or seeks.
    """

    def __init__(self) -> None:
        self.templates = []
        for path in sorted((Path(__file__).parent / "item_templates").glob("*.png")):
            name = path.stem.split("_", 2)[2]
            image = cv2.imread(str(path))
            if image is not None:
                self.templates.append((name, self._feature(image)))
        self.secondary_templates = []
        for path in sorted((Path(__file__).parent / "item_templates_secondary").glob("*.png")):
            name = path.stem.split("_", 2)[2]
            image = cv2.imread(str(path))
            if image is not None:
                self.secondary_templates.append((name, self._feature(image)))

    @staticmethod
    def _feature(crop: np.ndarray) -> np.ndarray:
        small = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)

    @staticmethod
    def _match(feature: np.ndarray, templates: list[tuple[str, np.ndarray]],
               limit: float) -> str | None:
        scores = sorted((float(np.abs(feature - template).mean()), name)
                        for name, template in templates)
        if not scores or scores[0][0] > limit:
            return None
        best_score, best_name = scores[0]
        other = min((score for score, name in scores if name != best_name), default=100.)
        return best_name if other - best_score >= 3.5 else None

    @staticmethod
    def _slot_border_present(frame: np.ndarray) -> bool:
        """Require the large slot's right and bottom outlines for Empty."""
        height, width = frame.shape[:2]
        right = frame[round(height * 70 / 1080):round(height * 205 / 1080),
                      round(width * 395 / 1920):round(width * 420 / 1920)]
        bottom = frame[round(height * 215 / 1080):round(height * 245 / 1080),
                       round(width * 245 / 1920):round(width * 395 / 1920)]
        if right.shape[1] < 3 or bottom.shape[0] < 3:
            return False
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY).astype(np.int16)
        bottom_gray = cv2.cvtColor(bottom, cv2.COLOR_BGR2GRAY).astype(np.int16)
        right_edges = np.abs(np.diff(right_gray, axis=1)).max(axis=1)
        bottom_edges = np.abs(np.diff(bottom_gray, axis=0)).max(axis=0)
        return ((right_edges > 15).mean() >= .6 and
                (bottom_edges > 15).mean() >= .6)

    def read(self, frame: np.ndarray) -> str | None:
        height, width = frame.shape[:2]
        if width < 640 or height < 360:
            return None
        # The reference source is a full-screen 1920x1080 capture with its
        # original 48-pixel capture-card bar. Scale with the video dimensions.
        x0, x1 = round(width * 235 / 1920), round(width * 400 / 1920)
        y0, y1 = round(height * 60 / 1080), round(height * 225 / 1080)
        crop = frame[y0:y1, x0:x1]
        if crop.shape[0] < 60 or crop.shape[1] < 60:
            return None
        crop = cv2.resize(crop, (165, 165), interpolation=cv2.INTER_AREA)
        edge = cv2.cvtColor(crop[20:145, 153:165], cv2.COLOR_BGR2HSV)
        cyan = ((edge[:, :, 0] >= 80) & (edge[:, :, 0] <= 115)
                & (edge[:, :, 1] >= 50)).mean()
        center = crop[15:145, 15:150]
        value = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)[:, :, 2]
        if (cyan >= .68 and edge[:, :, 2].mean() <= 115
                and value.mean() < 85 and (value > 110).mean() < .22
                and self._slot_border_present(frame)):
            return "empty"
        return self._match(self._feature(crop), self.templates, 15)

    def read_secondary(self, frame: np.ndarray) -> str | None:
        """Read a known item in the smaller reserve slot, if visible."""
        height, width = frame.shape[:2]
        if width < 640 or height < 360:
            return None
        x0, x1 = round(width * 100 / 1920), round(width * 205 / 1920)
        y0, y1 = round(height * 50 / 1080), round(height * 155 / 1080)
        crop = frame[y0:y1, x0:x1]
        if crop.shape[0] < 40 or crop.shape[1] < 40:
            return None
        return self._match(self._feature(crop), self.secondary_templates, 16)
