"""
Matching cars to spots: the step that turns "there is a car at these pixels"
into "spot S12 is occupied".

For every box the detector found:
  1. pick one point of the box that represents where the car stands
     (the "anchor point"),
  2. look up which spot outline that point falls inside,
  3. mark that spot as occupied.

Spots that no car's point landed in are free. A car driving down the lane
lands in no outline, so it is ignored automatically.
"""

from __future__ import annotations

import numpy as np


def anchor_point(box: list[float], anchor_y: float) -> tuple[int, int]:
    """
    The single point that stands for the car.

    Horizontally it is the middle of the box. Vertically it is anchor_y of the
    way down: 0.0 = top edge, 0.5 = centre, 1.0 = bottom edge.
    """
    x1, y1, x2, y2 = box[:4]
    x = (x1 + x2) / 2
    y = y1 + anchor_y * (y2 - y1)
    return int(round(x)), int(round(y))


def occupied_spots(detections: list[list[float]], lookup: np.ndarray,
                   min_conf: float, anchor_y: float) -> dict[int, float]:
    """
    Returns {spot_id: confidence} for every spot that has a car in it.

    lookup is the paint-by-numbers image from spots.paint_lookup_image():
    lookup[y, x] is the id of the spot that pixel belongs to, or 0.
    """
    height, width = lookup.shape
    found: dict[int, float] = {}
    for detection in detections:
        confidence = detection[4]
        if confidence < min_conf:
            continue                      # the detector was not sure enough
        x, y = anchor_point(detection, anchor_y)
        x = min(max(x, 0), width - 1)     # keep the point inside the image
        y = min(max(y, 0), height - 1)
        spot_id = int(lookup[y, x])
        if spot_id == 0:
            continue                      # the point is not inside any spot
        found[spot_id] = max(confidence, found.get(spot_id, 0.0))
    return found


def raw_states(spot_ids: list[int], detections: list[list[float]], lookup: np.ndarray,
               min_conf: float, anchor_y: float) -> dict[int, bool]:
    """{spot_id: True if occupied} for every spot, judged from this one frame."""
    occupied = occupied_spots(detections, lookup, min_conf, anchor_y)
    return {spot_id: (spot_id in occupied) for spot_id in spot_ids}
