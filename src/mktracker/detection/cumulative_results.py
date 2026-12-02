"""Read the settled two-team scoreboard shown after the last race."""
from __future__ import annotations

from collections import Counter

import numpy as np

from mktracker.detection.name_consensus import name_key
from mktracker.detection.team_results import _bands, _band_team_color, _layout_shift, _plus_rows
from mktracker.frame_geometry import screen_reader
from mktracker.team_scoring import points_for_place


@screen_reader
def read_cumulative_rows(
    frame: np.ndarray, reader, race_count: int,
) -> list[tuple[int, int, str, int]]:
    """Read a complete, settled scoreboard with all match points accounted for."""
    bands = _bands(frame)
    if len(bands) != 12:
        return []
    shift = _layout_shift(frame, bands)
    if _plus_rows(frame, bands, shift):
        return []
    colors = [_band_team_color(frame, band, shift) for band in bands]
    if Counter(colors) != {"red": 6, "blue": 6}:
        return []
    width = frame.shape[1]
    x1, x2 = [round(width * (fraction + shift)) for fraction in (.923, .992)]
    scores = reader.predict_crops([frame[top + 4:bottom - 4, x1:x2]
                                   for top, bottom in bands], width=64)
    if len(scores) != len(bands) or any(
        not score.isascii() or not score.isdecimal() or confidence < .9
        for score, confidence in scores
    ):
        return []
    values = [int(score) for score, _ in scores]
    race_points = sum(points_for_place(rank, 12) for rank in range(1, 13))
    if sum(values) != race_count * race_points or max(values) > race_count * 15:
        return []

    # The cumulative board can reorder rows, including tied ranks. The row
    # index ties pixels and score together without interpreting the rank art.
    grid = {
        "type": "race", "results": [],
        "row_centers": {i: (top + bottom) // 2 for i, (top, bottom) in enumerate(bands, 1)},
        "name_crop_x": (.68 + shift, .89 + shift),
    }
    names = dict(reader.read(frame, grid)["results"])
    if len(names) != 12 or len({name_key(name) for name in names.values()}) != 12:
        return []
    rows = []
    for column, color in enumerate(("red", "blue")):
        team = sorted(((names[i], score) for i, (row_color, score)
                       in enumerate(zip(colors, values), 1) if row_color == color),
                      key=lambda item: -item[1])
        rows.extend((column, row, name, score) for row, (name, score) in enumerate(team))
    return rows
