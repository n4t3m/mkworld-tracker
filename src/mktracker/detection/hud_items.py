"""Local, frame-independent reading of the full-screen item HUD."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
from mktracker.detection.item_geometry import ItemHudLocator


ITEM_NAMES = {
    "banana": "Banana", "double_banana": "Two Bananas",
    "triple_banana": "Triple Banana",
    "blooper": "Blooper", "boo": "Boo", "bullet_bill": "Bullet Bill",
    "bob_omb": "Bob-omb", "boomerang_flower": "Boomerang Flower",
    "coin": "Coin", "coin_shell": "Coin Shell",
    "dash_food": "Dash Food",
    "double_mushroom": "Double Mushroom", "triple_mushroom": "Triple Mushroom",
    "double_red_shell": "Two Red Shells",
    "fire_flower": "Fire Flower", "feather": "Feather",
    "golden_mushroom": "Golden Mushroom",
    "green_shell": "Green Shell", "double_green_shell": "Two Green Shells",
    "triple_green_shell": "Triple Green Shell",
    "hammer": "Hammer", "kamek": "Kamek", "question_block": "? Block",
    "ice_flower": "Ice Flower", "lightning": "Lightning",
    "mega_mushroom": "Mega Mushroom", "mushroom": "Mushroom",
    "red_shell": "Red Shell", "spiny_shell": "Spiny Shell",
    "triple_red_shell": "Triple Red Shell",
    "star": "Star", "super_horn": "Super Horn",
}


class HudItemReader:
    """Read the large, upper-left item slot in 1080p single-player footage.

    Held-out HUD crops and compact icon references cover the known slot art.
    A reading requires a close, unambiguous appearance match. Hidden or
    uncertain icons return None; a visible, dark vacant slot returns ``empty``.
    No state is carried between frames or seeks.
    """

    def __init__(self) -> None:
        self.locator = ItemHudLocator()
        self.templates = []
        self.golden_flash_templates = []
        for path in sorted((Path(__file__).parent / "item_templates").glob("*.png")):
            name = path.stem.split("_", 2)[2]
            image = cv2.imread(str(path))
            if image is not None:
                feature = self._feature(image)
                if name == "golden_mushroom_flash":
                    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                      40, 100)
                    self.golden_flash_templates.append(
                        (feature, edges, cv2.dilate(edges, np.ones((3, 3), np.uint8))))
                else:
                    self.templates.append((name, feature))
        self.secondary_templates = []
        for path in sorted((Path(__file__).parent / "item_templates_secondary").glob("*.png")):
            name = path.stem.split("_", 2)[2]
            image = cv2.imread(str(path))
            if image is not None:
                self.secondary_templates.append((name, self._feature(image)))
        self.icon_templates = {slot: [] for slot in ("main", "reserve")}
        icon_paths = (sorted((Path(__file__).parent / "item_icons").glob("*.png")) +
                      sorted((Path(__file__).parent / "item_food_icons").glob("*.png")))
        for path in icon_paths:
            name = ("dash_food" if path.parent.name == "item_food_icons" else
                    path.stem.split("_", 1)[1])
            icon = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if icon is None or icon.shape[2] != 4:
                continue
            for slot, (size, dx, dy) in {
                "main": (188, -14, -22), "reserve": (170, -5, -10),
            }.items():
                scaled = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
                canvas = np.zeros((165, 165, 4), np.uint8)
                x0, y0 = max(dx, 0), max(dy, 0)
                x1, y1 = min(dx + size, 165), min(dy + size, 165)
                canvas[y0:y1, x0:x1] = scaled[y0-dy:y1-dy, x0-dx:x1-dx]
                feature = self._feature(canvas[:, :, :3])
                mask = cv2.resize(canvas[:, :, 3], (48, 48),
                                  interpolation=cv2.INTER_AREA) > 225
                self.icon_templates[slot].append((name, feature, mask))
        self.golden_mask = next((mask for name, _, mask in self.icon_templates["main"]
                                 if name == "golden_mushroom"), None)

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

    def _match_icon(self, crop: np.ndarray, slot: str, border: bool = True) -> str | None:
        feature = self._feature(crop)
        scores = sorted((float(np.abs(feature - reference)[mask].mean()), name)
                        for name, reference, mask in self.icon_templates[slot])
        if not scores:
            return None
        best_score, best_name = scores[0]
        if best_score > (21 if slot == "main" else 20):
            return None
        # Flashing white loss silhouettes can resemble the pale food artwork.
        if best_name == "dash_food" and best_score > 12:
            return None
        if not border and best_score > 12:
            return None
        other = min((score for score, name in scores if name != best_name), default=100.)
        return best_name if other - best_score >= 5 else None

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

    def _read_main_fixed(self, frame: np.ndarray) -> str | None:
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
        matched = self._match(self._feature(crop), self.templates, 15)
        if matched is not None:
            return matched
        border = self._slot_border_present(frame)
        matched = self._match_icon(crop, "main", border)
        if matched is not None:
            return matched
        # Repeated Golden Mushroom uses briefly wash the icon almost white.
        # Compare its bright center and crowned outline; the slot background
        # changes independently during the effect.
        if self.golden_mask is not None and self.golden_flash_templates:
            feature = self._feature(crop)
            edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 40, 100)
            dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8))
            for reference, reference_edges, reference_dilated in self.golden_flash_templates:
                if float(np.abs(feature - reference)[self.golden_mask].mean()) > 9:
                    continue
                precision = (np.count_nonzero(edges & reference_dilated) /
                             max(1, np.count_nonzero(edges)))
                recall = (np.count_nonzero(reference_edges & dilated) /
                          max(1, np.count_nonzero(reference_edges)))
                if 2 * precision * recall / max(precision + recall, 1e-6) >= .45:
                    return "golden_mushroom"
        return None

    def _read_secondary_fixed(self, frame: np.ndarray) -> str | None:
        """Read a known item in the smaller reserve slot, if visible."""
        height, width = frame.shape[:2]
        if width < 640 or height < 360:
            return None
        x0, x1 = round(width * 100 / 1920), round(width * 205 / 1920)
        y0, y1 = round(height * 50 / 1080), round(height * 155 / 1080)
        crop = frame[y0:y1, x0:x1]
        if crop.shape[0] < 40 or crop.shape[1] < 40:
            return None
        matched = self._match(self._feature(crop), self.secondary_templates, 16)
        if matched is not None:
            return matched
        return self._match_icon(cv2.resize(crop, (165, 165),
                                           interpolation=cv2.INTER_AREA), "reserve")

    def _read_located(self, frame: np.ndarray, *, reserve: bool, locate=None) -> str | None:
        read = self._read_secondary_fixed if reserve else self._read_main_fixed
        value = read(frame)
        if value is not None:
            return value
        geometry = locate() if locate is not None else self.locator.locate(frame)
        if geometry is None:
            return None
        value = read(geometry.align(frame))
        if value is not None or geometry.score < .45:
            return value
        # Strong outline evidence may locate a rasterized edge a pixel away.
        # Require agreement across nearby crops rather than choosing any hit.
        votes = [value for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                 if (value := read(geometry.align(frame, dx=dx, dy=dy))) is not None]
        return votes[0] if len(votes) >= 3 and len(set(votes)) == 1 else None

    @screen_reader
    def read(self, frame: np.ndarray) -> str | None:
        """Read the main item using the current frame's slot geometry."""
        return self._read_located(frame, reserve=False)

    @screen_reader
    def read_secondary(self, frame: np.ndarray) -> str | None:
        """Read the reserve item using the current frame's slot geometry."""
        return self._read_located(frame, reserve=True)

    @screen_reader
    def read_pair(self, frame: np.ndarray) -> tuple[str | None, str | None]:
        """Read both slots while validating their shared geometry only once."""
        checked = False
        geometry = None

        def locate():
            nonlocal checked, geometry
            if not checked:
                geometry = self.locator.locate(frame)
                checked = True
            return geometry

        return (self._read_located(frame, reserve=False, locate=locate),
                self._read_located(frame, reserve=True, locate=locate))

    @screen_reader
    def aligned_frame(self, frame: np.ndarray) -> np.ndarray | None:
        """Use the same visible slot frames for recorded roulette-motion cues."""
        geometry = self.locator.locate(frame)
        return geometry.align(frame) if geometry is not None else None
