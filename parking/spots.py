"""
The spot map: which part of the camera's picture is which parking spot.

This is the "outlines drawn once per camera" idea. The map is a small JSON
file you can open and read:

    {
      "lot": "UFPR04",
      "image_size": [1280, 720],
      "spots": [
        {"id": 1, "name": "S01", "polygon": [[278, 230], [290, 186], ...]},
        ...
      ]
    }

For the prototype we copy the outlines from the dataset's XML files.
For your basement you will produce exactly the same file by clicking the
corners of each spot on a still frame, and put the pillar label (H3, ...)
in "name". Nothing else in the system needs to change.

When the camera gets moved
    "Drawn once" is only true while the camera stays exactly where it is. If
    somebody knocks it or re-aims it, every spot lands on different pixels and
    the old outlines point at the wrong patch of floor. The system then looks
    for each car in the place its spot used to be, and reports "free" for
    spots that plainly have a car in them.

    So the map can hold more than one set of outlines. "spots" is the set that
    was right at the start. Each later camera position adds an entry to
    "moves", with the moment it started to apply:

      "moves": [
        {"from": "2012-12-28T07:35:10", "reference_frame": "...", "spots": [...]}
      ]

    Every frame is matched against the outlines that were in force when it
    was taken. A camera that never moved has no "moves" at all.

Bays the dataset does not label
    PKLot marks only some of the bays a camera can see. The rest can be
    marked by hand in extra_spots/<LOT>.json; add_extra_spots() puts them in
    the map with "labelled": false, for every camera position.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .dataset import Frame, read_annotation

# Outline corners that differ by more than this many pixels between two frames
# mean the camera was moved (not that someone redrew a line slightly).
MOVE_PIXELS = 5

# Lining up two camera positions (view_change) needs at least this many
# details of the scene that agree on how the picture moved.
MIN_VIEW_MATCHES = 40


def build_spot_map(frames: list[Frame], lot: str) -> dict:
    """
    Make the spot map from the dataset.

    We read every XML file in time order. As long as the outlines stay where
    they were, the frames belong to the same camera position, and we keep the
    XML that lists the most spots (a few files are missing some). When the
    outlines jump, the camera was moved, and a new position starts there.

    For each position we also note its quietest daytime frame (fewest cars).
    That is the best picture of the bare car park from that position, which
    add_extra_spots needs to line the positions up with each other.
    """
    if not frames:
        raise ValueError("No frames found, so there is nothing to build a spot map from.")

    positions: list[dict] = []
    for frame in frames:
        outlines = read_annotation(frame.xml_path)
        if not outlines:
            continue                      # damaged or empty XML
        if not positions or _camera_moved(positions[-1]["outlines"], outlines):
            positions.append({"since": frame.time, "frame": frame, "outlines": outlines,
                              "quiet": frame, "quiet_cars": None})
        elif len(outlines) > len(positions[-1]["outlines"]):
            positions[-1].update(frame=frame, outlines=outlines)

        position = positions[-1]
        cars = sum(bool(spot["occupied"]) for spot in outlines.values())
        if 10 <= frame.time.hour < 16 and (position["quiet_cars"] is None
                                           or cars < position["quiet_cars"]):
            position.update(quiet=frame, quiet_cars=cars)
    if not positions:
        raise ValueError("None of the XML files could be read, so there are no outlines.")

    image = cv2.imread(str(positions[0]["frame"].image_path))
    height, width = image.shape[:2]

    digits = max(2, len(str(max(max(p["outlines"]) for p in positions))))

    def as_spots(outlines: dict) -> list[dict]:
        return [{"id": spot_id, "name": f"S{spot_id:0{digits}d}",
                 "polygon": outlines[spot_id]["polygon"]} for spot_id in sorted(outlines)]

    spot_map = {
        "lot": lot,
        "image_size": [width, height],
        "reference_frame": positions[0]["frame"].key,
        "quiet_frame": positions[0]["quiet"].key,
        "spots": as_spots(positions[0]["outlines"]),
    }
    if len(positions) > 1:
        spot_map["moves"] = [
            {"from": position["since"].isoformat(),
             "reference_frame": position["frame"].key,
             "quiet_frame": position["quiet"].key,
             "spots": as_spots(position["outlines"])}
            for position in positions[1:]
        ]
    return spot_map


def add_extra_spots(spot_map: dict, extra: dict, marked_position: int,
                    view_changes: dict[int, np.ndarray]) -> list[str]:
    """
    Add spots that were marked by hand to a spot map made from the dataset.

    PKLot only labels some of the bays a camera can see (28 for UFPR04). The
    others, such as the bays under the trees, have no outline in any XML
    file, so the map built from the XML files simply does not know they
    exist. extra is the content of extra_spots/<LOT>.json: outlines somebody
    drew on one still frame, which is exactly how you will make the whole map
    for your own cameras.

    The corners were marked on one camera position (marked_position, 0 = the
    first). view_changes[n] says how the picture changed between that
    position and position n (see view_change), and is used to work out where
    each hand-marked spot sits in position n. A spot that slid out of the
    picture in some position is left out of that position, and so is every
    extra spot of a position that has no entry in view_changes.

    Each added spot gets "labelled": false. There is no label to check it
    against, so it is shown on the dashboard but never counted in accuracy.
    Returns notes about spots that are not visible from every position.
    """
    positions = camera_positions(spot_map)
    width, height = spot_map["image_size"]
    first_id = max(spot["id"] for position in positions for spot in position["spots"]) + 1
    notes = []

    for number, position in enumerate(positions):
        if number != marked_position and number not in view_changes:
            notes.append(f"camera position {number + 1} could not be lined up with the frame "
                         "the corners were marked on, so it has no extra spots")
            continue
        for offset, spot in enumerate(extra["spots"]):
            corners = np.array(spot["polygon"], dtype=np.float64)
            if number != marked_position:
                corners = cv2.perspectiveTransform(corners.reshape(-1, 1, 2),
                                                   view_changes[number]).reshape(-1, 2)
            centre_x, centre_y = corners.mean(axis=0)
            if not (0 <= centre_x < width and 0 <= centre_y < height):
                notes.append(f"{spot['name']} is outside the picture in camera position {number + 1}")
                continue
            position["spots"].append({
                "id": first_id + offset,
                "name": spot["name"],
                "polygon": [[int(round(x)), int(round(y))] for x, y in corners],
                "labelled": False,
            })
    return notes


def view_change(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """
    How the picture changed when the camera was moved.

    before and after are two photos of the same car park, one from each
    camera position. OpenCV finds small distinctive details in both (a kerb
    corner, a drain cover, the end of a painted line) and pairs up the ones
    that look alike. Things that do not move, like kerbs and markings, all
    shift in one consistent way; cars, shadows and leaves do not, and get
    thrown out as outliers. What is left gives a "homography": a 3x3 matrix
    that tells you where any point of the first photo is in the second.

    Raises ValueError if the two photos cannot be lined up reliably.
    """
    finder = cv2.SIFT_create(nfeatures=6000)
    points_a, look_a = finder.detectAndCompute(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), None)
    points_b, look_b = finder.detectAndCompute(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), None)
    if look_a is None or look_b is None:
        raise ValueError("no details found to compare")

    # Keep a pair only if it is clearly better than the runner-up.
    candidates = cv2.BFMatcher().knnMatch(look_a, look_b, k=2)
    pairs = [c[0] for c in candidates if len(c) == 2 and c[0].distance < 0.75 * c[1].distance]
    if len(pairs) < MIN_VIEW_MATCHES:
        raise ValueError(f"only {len(pairs)} matching details")

    was = np.float32([points_a[pair.queryIdx].pt for pair in pairs])
    now = np.float32([points_b[pair.trainIdx].pt for pair in pairs])
    matrix, agrees = cv2.findHomography(was, now, cv2.RANSAC, 3.0)
    if matrix is None or int(agrees.sum()) < MIN_VIEW_MATCHES:
        raise ValueError("the matching details do not agree on one movement")
    return matrix


def _camera_moved(before: dict, after: dict) -> bool:
    """True if any spot's outline sits somewhere else in the second set."""
    shared = before.keys() & after.keys()
    if not shared:
        return True
    for spot_id in shared:
        old, new = before[spot_id]["polygon"], after[spot_id]["polygon"]
        if len(old) != len(new):
            return True
        if np.abs(np.array(old) - np.array(new)).max() > MOVE_PIXELS:
            return True
    return False


def save_spot_map(spot_map: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spot_map, indent=1))


def load_spot_map(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run step1_make_spot_map.py first.")
    return json.loads(path.read_text())


def camera_positions(spot_map: dict) -> list[dict]:
    """
    Every set of outlines in the map, oldest first.

    Each entry is {"from": when it started to apply (None for the first),
    "reference_frame": ..., "spots": [...]}.
    """
    positions = [{"from": None, "reference_frame": spot_map.get("reference_frame"),
                  "quiet_frame": spot_map.get("quiet_frame"), "spots": spot_map["spots"]}]
    for move in spot_map.get("moves", []):
        positions.append({**move, "from": datetime.fromisoformat(move["from"])})
    return positions


def all_spot_ids(spot_map: dict, labelled: bool | None = None) -> list[int]:
    """
    Every spot id in the map, whichever camera position it can be seen from.

    labelled=True gives only the spots the dataset has labels for,
    labelled=False only the ones marked by hand (extra_spots/<LOT>.json).
    """
    return sorted({spot["id"]
                   for position in camera_positions(spot_map) for spot in position["spots"]
                   if labelled is None or spot.get("labelled", True) == labelled})


def position_at(spot_map: dict, when: datetime) -> int:
    """Which camera position (0 = the first) was in force at this moment."""
    index = 0
    for number, move in enumerate(spot_map.get("moves", []), start=1):
        if when >= datetime.fromisoformat(move["from"]):
            index = number
    return index


def outlines_at(spot_map: dict, when: datetime) -> list[dict]:
    """The spot outlines that were right when a frame was taken."""
    return camera_positions(spot_map)[position_at(spot_map, when)]["spots"]


def paint_lookup_image(spot_map: dict, spots: list[dict] | None = None) -> np.ndarray:
    """
    Turn the outlines into a "lookup image".

    Start with an image the same size as the camera frame, filled with 0.
    Then fill each spot's outline with that spot's id, like painting by
    numbers. Afterwards, answering "which spot is pixel (x, y) in?" is just
    reading one pixel: lookup[y, x]. 0 means "not in any spot" (a driving
    lane, a wall, ...).

    This does the same job as a point-inside-polygon test, but is instant.

    spots lets you paint one particular camera position; left out, it is the
    first one.

    Hand-marked extra spots are painted first and the dataset's own spots on
    top, so where two outlines overlap the pixel belongs to the labelled one
    and adding extra spots can never change a measured result.
    """
    width, height = spot_map["image_size"]
    lookup = np.zeros((height, width), dtype=np.int32)
    spots = spot_map["spots"] if spots is None else spots
    for spot in sorted(spots, key=lambda spot: spot.get("labelled", True)):
        corners = np.array(spot["polygon"], dtype=np.int32)
        cv2.fillPoly(lookup, [corners], int(spot["id"]))
    return lookup


class Lookups:
    """
    One lookup image per camera position.

    lookups.at(frame.time) hands back the one painted from the outlines that
    were right at that moment. For a camera that never moved there is only
    one, and at() always returns it.
    """

    def __init__(self, spot_map: dict):
        self.spot_map = spot_map
        self.images = [paint_lookup_image(spot_map, position["spots"])
                       for position in camera_positions(spot_map)]

    def at(self, when: datetime) -> np.ndarray:
        return self.images[position_at(self.spot_map, when)]
