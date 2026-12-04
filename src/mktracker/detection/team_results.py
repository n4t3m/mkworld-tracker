"""Read colored result rows independently, excluding avatars and scores."""
from __future__ import annotations

import cv2
import numpy as np
from mktracker.frame_geometry import screen_reader
from mktracker.detection.local_text import local_text_reader
from mktracker.detection.result_grid import rank_origin


def _team_color(hue: np.ndarray, sat: np.ndarray, val: np.ndarray) -> np.ndarray:
    team_hue = ((hue < 12) | (hue > 170) | ((hue > 95) & (hue < 125)) |
                ((hue >= 14) & (hue <= 36)) | ((hue >= 40) & (hue <= 90)))
    return team_hue & (sat > 140) & (val > 100)


def _bands(frame: np.ndarray) -> list[tuple[int, int]]:
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame[:, int(w * .59):int(w * .99)], cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    mask = _team_color(hue, sat, val).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, max(3, int(w * .034))), np.uint8))
    rows = mask.mean(axis=1) > 180
    diff = np.diff(np.r_[False, rows, False].astype(int))
    runs = [(int(a), int(b)) for a, b in zip(np.where(diff == 1)[0], np.where(diff == -1)[0])
            if h * .045 < b - a < h * .18 and a >= h * .01 and b <= h * .93]
    normal = [(a, b) for a, b in runs if b - a < h * .09]
    bands = list(normal)
    if len(normal) >= 3:
        height = float(np.median([b - a for a, b in normal]))
        for a, b in runs:
            # Adjacent opaque result bars can remain connected in the broad
            # HSV strip even across their thin border. Restore two row bands
            # only when their combined height matches the same page's rows.
            if 1.8 * height <= b - a <= 2.2 * height:
                middle = round((a + b) / 2)
                bands.extend(((a, middle), (middle, b)))
    bands.sort()
    if not bands:
        return []
    # Scrolling can omit a row, but distant scenery is not part of the table.
    # Only infer ranks within the largest connected group of row bands.
    height = float(np.median([b-a for a, b in bands]))
    groups = [[]]
    for band in bands:
        if groups[-1] and band[0]-groups[-1][-1][0] > height*2.5:
            groups.append([])
        groups[-1].append(band)
    return max(groups, key=len)


def _layout_shift(frame: np.ndarray, bands: list[tuple[int, int]]) -> float:
    """Locate the rounded bar edge; 24-player tables shift left ~50px."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    colored = _team_color(hue, sat, val)
    centers = [round((a + b) / 2) for a, b in bands]
    left, right = round(w * .50), round(w * .70)
    coverage = colored[centers, left:right].mean(axis=0)
    columns = np.flatnonzero(coverage >= .70)
    if not len(columns):
        return 0.0
    edge = (left + int(columns[0])) / w
    shift = edge - 1100 / 1920
    if abs(shift) < .003 or abs(shift) > .045:
        return 0.0
    return shift


def _plus_rows(frame: np.ndarray, bands: list[tuple[int, int]], shift: float) -> int:
    h, w = frame.shape[:2]
    count = 0
    for a, b in bands:
        zone = cv2.cvtColor(frame[a:b, int(w * (.89 + shift)):int(w * (.945 + shift))],
                            cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(zone, np.array([18, 100, 140]), np.array([42, 255, 255]))
        pixels = np.count_nonzero(yellow)
        # Yellow team's bar fills the whole score zone. Count only compact
        # +point lettering on non-yellow bars.
        if h * w * .000015 < pixels < zone.shape[0] * zone.shape[1] * .15:
            count += 1
    return count


def _band_team_color(frame: np.ndarray, band: tuple[int, int], shift: float) -> str | None:
    """Read the solid team colour behind a result row without text OCR."""
    h, w = frame.shape[:2]
    a, b = band
    margin = max(2, round((b - a) * .2))
    cell = frame[a + margin:b - margin,
                 round(w * (.80 + shift)):round(w * (.85 + shift))]
    if cell.size == 0:
        return None
    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    visible = (sat > 85) & (val > 75)
    if visible.mean() < .4:
        return None
    masks = {
        "red": (hue < 15) | (hue >= 170),
        "yellow": (hue >= 15) & (hue < 40),
        "green": (hue >= 40) & (hue < 90),
        "blue": (hue >= 90) & (hue < 145),
    }
    scores = {name: float((visible & mask).mean()) for name, mask in masks.items()}
    color, coverage = max(scores.items(), key=lambda item: item[1])
    return color if coverage >= .35 else None


def _binary(cell: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 70) & (hsv[:, :, 2] > 210)
    if white.mean() > .035:
        return (~white).astype(np.uint8) * 255
    return cv2.threshold(hsv[:, :, 2], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _sheet(frame: np.ndarray, bands: list[tuple[int, int]], x1: float, x2: float, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    cells = []
    for a, b in bands:
        pad = max(2, round((b - a) * .07))
        cell = _binary(frame[a + pad:b - pad, int(w * x1):int(w * x2)])
        scale = min(width / cell.shape[1], 120 / cell.shape[0])
        cell = cv2.resize(cell, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        top = (160 - cell.shape[0]) // 2
        cells.append(cv2.copyMakeBorder(cell, top, 160 - cell.shape[0] - top,
                                       10, width + 10 - cell.shape[1], cv2.BORDER_CONSTANT, value=255))
    return np.vstack(cells)


def _deslant(image: np.ndarray) -> np.ndarray:
    # The game's italic lettering turns B into P (and t into e) in OCR.
    # Undo its lean before recognition, preserving each row's own baseline.
    h, w = image.shape[:2]
    matrix = np.float32([[1, .18, -.09 * h], [0, 1, 0]])
    return cv2.warpAffine(image, matrix, (w, h), borderValue=255)


@screen_reader
def read_team_results(frame: np.ndarray) -> dict | None:
    with local_text_reader(color=True) as reader:
        if reader is None:
            return None
        result = read_team_grid_for_model(frame, rank_reader=reader)
        if result is None or result["type"] != "race":
            return result
        return reader.read(frame, result)


def read_team_grid_for_model(frame: np.ndarray, bands: list[tuple[int, int]] | None = None,
                             rank_reader=None, *, rank_only: bool = False) -> dict | None:
    """Locate colored result rows without reading names that the model replaces."""
    bands = _bands(frame) if bands is None else bands
    if len(bands) < 3:
        return None
    h, w = frame.shape[:2]
    shift = _layout_shift(frame, bands)
    plus_rows = _plus_rows(frame, bands, shift)
    if plus_rows < 2:
        return {"type": "overall"} if len(bands) >= 5 else None

    if rank_reader is None:
        with local_text_reader(color=True) as reader:
            if reader is None:
                return None
            return read_team_grid_for_model(frame, bands, rank_reader=reader, rank_only=rank_only)

    from mktracker.detection.color_name_postprocess import trim_yellow_green_pattern
    rank_crops = [frame[a:b, int(w * (.606 + shift)):int(w * (.637 + shift))]
                  for a, b in bands]
    name_crops = []
    if not rank_only:
        for a, b in bands:
            center = (a + b) // 2
            y1 = max(0, round(center - h * 24 / 1080))
            y2 = min(h, round(center + h * 36 / 1080))
            crop = frame[y1:y2, round(w * (.68 + shift)):round(w * (.89 + shift))]
            name_crops.append(trim_yellow_green_pattern(crop))
    if getattr(rank_reader, "supports_narrow_ranks", False):
        ranks = rank_reader.predict_crops(rank_crops, width=64)
        names = rank_reader.predict_crops(name_crops) if name_crops else []
        predictions = ranks + names
    else:
        predictions = rank_reader.predict_crops(rank_crops + name_crops)
    if len(predictions) != len(bands) + len(name_crops):
        return None
    ranks = predictions[:len(bands)]
    model_names = predictions[len(bands):] if name_crops else None
    parsed = [int(text) if text.isdecimal() and 1 <= int(text) <= 24 and conf >= .5 else None
              for text, conf in ranks]
    strong = [int(text) if text.isdecimal() and 1 <= int(text) <= 24 and conf >= .85 else None
              for text, conf in ranks]
    step = float(np.median([b - a for a, b in bands])) + h * .003
    indices = [round((a - bands[0][0]) / step) for a, _ in bands]
    origin = rank_origin(list(zip(indices, parsed)))
    if origin is None:
        return None
    first, support = origin
    centers = {}
    precomputed = {}
    team_colors = {}
    # During the 24-player scroll, adjacent visible rows can move farther
    # apart for a frame. Geometry may then invent an empty slot even though
    # the rank model reads two consecutive numbers on those same rows. Keep
    # such independently corroborated digits; ignore isolated conflicts.
    direct = {
        i for i, rank in enumerate(strong) if rank is not None and (
            (i > 0 and strong[i - 1] == rank - 1) or
            (i + 1 < len(strong) and strong[i + 1] == rank + 1)
        )
    }
    assigned = [
        parsed[i] if i in direct or support < 2 else first + indices[i]
        for i in range(len(bands))
    ]
    duplicates = {rank for rank in assigned if rank is not None and
                  assigned.count(rank) > 1}
    for i, (a, b) in enumerate(bands):
        rank = assigned[i]
        if rank is not None and rank not in duplicates and 1 <= rank <= 24:
            centers[rank] = (a + b) // 2
            color = _band_team_color(frame, (a, b), shift)
            if color is not None:
                team_colors[rank] = color
            if model_names is not None:
                precomputed[rank] = model_names[i]
    if len(centers) < 3:
        return None
    result = {"type": "race", "results": [], "row_centers": centers, "result_format": "team",
            # Include the left edge of the clan tag. At .689 the italic L/V
            # starts outside the crop on native 1080p colored result rows.
            "name_crop_x": (.68 + shift, .89 + shift),
            # The top page of a 24-player board can look identical to a
            # 12-player board. Capture offsets cannot establish room size.
            "grid_capacity": 24 if max(centers) > 12 else None}
    if model_names is not None:
        result["_model_name_predictions"] = precomputed
    if team_colors:
        result["team_colors"] = team_colors
    return result
