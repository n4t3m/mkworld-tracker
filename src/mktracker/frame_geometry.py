"""Shared capture-border alignment for complete game screenshots.

Screen readers use game-image coordinates, not capture-container coordinates.
Small OCR cells and sparse reconstructed HUD fixtures are deliberately left
alone: their black surroundings do not prove where the game viewport lies.
"""
from __future__ import annotations

from functools import wraps
import inspect

import cv2
import numpy as np


FRAME_GEOMETRY_VERSION = 1


class _GameFrame(np.ndarray):
    """Mark an aligned frame so nested screen readers do not align it again."""

    def __array_finalize__(self, parent) -> None:
        self.capture_origin = getattr(parent, "capture_origin", (0, 0))


def game_frame(frame: np.ndarray | None) -> np.ndarray | None:
    """Remove evidenced dark capture borders, preserving uncertain inputs.

    The game is 16:9. A small missing strip on one edge is allowed, because
    some recordings shift the image while clipping its opposite edge. Missing
    pixels remain black; they are never reconstructed or used as OCR evidence.
    """
    if frame is None or isinstance(frame, _GameFrame) or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    if frame.ndim != 3 or h < 360 or w < 640:
        return frame
    def active(pixels):
        if pixels.dtype == np.uint8 and pixels.shape[2] == 3:
            return cv2.inRange(pixels, (0, 0, 0), (16, 16, 16)) == 0
        return pixels.max(axis=2) > 16

    sample = active(frame[::4, ::4])
    if sample.mean() < .25:
        return frame
    if w * 9 == h * 16:
        # These use the same evidence thresholds as the complete row/column
        # search below. Active outer edges prove its bounds are already full.
        sides = active(frame[::4, :][:, [0, w - 1]]).mean(axis=0)
        ends = active(frame[[0, h - 1], ::4]).mean(axis=1)
        if np.all(sides > .02) and np.all(ends > .02):
            return frame.view(_GameFrame)
    columns = np.flatnonzero(active(frame[::4]).mean(axis=0) > .02)
    rows = np.flatnonzero(active(frame[:, ::4]).mean(axis=1) > .02)
    if not len(columns) or not len(rows):
        return frame
    x, y = int(columns[0]), int(rows[0])
    width, height = int(columns[-1]) + 1 - x, int(rows[-1]) + 1 - y
    if width < .55 * w or height < .55 * h:
        return frame
    aspect = width / height / (16 / 9)
    if not .96 <= aspect <= 1.04:
        return frame
    # Use the larger evidenced dimension to avoid stretching a clipped edge.
    viewport_width = max(width, round(height * 16 / 9))
    viewport_height = max(height, round(width * 9 / 16))
    if x == y == 0 and (viewport_width, viewport_height) == (w, h):
        return frame.view(_GameFrame)
    canvas = np.zeros((viewport_height, viewport_width, 3), dtype=frame.dtype)
    copy_width = min(viewport_width, w - x)
    copy_height = min(viewport_height, h - y)
    canvas[:copy_height, :copy_width] = frame[y:y + copy_height, x:x + copy_width]
    aligned = canvas.view(_GameFrame)
    aligned.capture_origin = (x, y)
    return aligned


def _grid_coordinates(grid: dict, *, from_width: int, to_width: int,
                      dx: int, dy: int) -> dict:
    """Translate pixel rows and relative column bounds without mutating a grid."""
    if from_width == to_width and dx == dy == 0:
        return grid
    if not isinstance(grid, dict) or not any(key in grid for key in ("row_centers", "name_crop_x")):
        return grid
    mapped = dict(grid)
    if "row_centers" in grid:
        mapped["row_centers"] = {rank: center + dy for rank, center in grid["row_centers"].items()}
    if grid.get("name_crop_x") is not None:
        mapped["name_crop_x"] = tuple((value * from_width + dx) / to_width
                                      for value in grid["name_crop_x"])
    return mapped


def screen_reader(function):
    """Align the named full-frame argument at public screen-reader boundaries.

    Coordinate metadata stays in the caller's frame coordinates. Internally,
    aligned pipeline frames skip conversion; standalone screenshot calls map
    their input/output row grids so follow-up crops still address the source.
    """
    parameters = tuple(inspect.signature(function).parameters)
    position = parameters.index("frame")
    grid_position = parameters.index("result") if "result" in parameters else None

    @wraps(function)
    def aligned(*args, **kwargs):
        source = args[position] if len(args) > position else kwargs.get("frame")
        frame = game_frame(source)
        if len(args) > position:
            args = (*args[:position], frame, *args[position + 1:])
        elif "frame" in kwargs:
            kwargs["frame"] = frame
        convert = source is not None and not isinstance(source, _GameFrame) and isinstance(frame, _GameFrame)
        original_grid = mapped_grid = None
        if convert:
            x, y = frame.capture_origin
            if grid_position is not None:
                options = dict(from_width=source.shape[1], to_width=frame.shape[1], dx=-x, dy=-y)
                if len(args) > grid_position:
                    original_grid = args[grid_position]
                    mapped_grid = _grid_coordinates(original_grid, **options)
                    args = (*args[:grid_position], mapped_grid,
                            *args[grid_position + 1:])
                elif "result" in kwargs:
                    original_grid = kwargs["result"]
                    mapped_grid = _grid_coordinates(original_grid, **options)
                    kwargs["result"] = mapped_grid
        result = function(*args, **kwargs)
        if convert and isinstance(result, dict):
            returned_input = result is mapped_grid
            result = _grid_coordinates(result, from_width=frame.shape[1], to_width=source.shape[1], dx=x, dy=y)
            if returned_input and isinstance(original_grid, dict):
                original_grid.update(result)
                return original_grid
        return result

    return aligned
