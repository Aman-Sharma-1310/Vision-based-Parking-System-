"""
Small checks of the logic. Run with:  python -m pytest tests

They need no dataset, no GPU and no detector. Each test builds a tiny
made-up situation and checks the code gives the answer you would expect.
Reading them is a good way to see exactly what each piece does.
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parking.dataset import Frame, list_frames, read_annotation  # noqa: E402
from parking.evaluate import Counts, evaluate, split_days, sweep  # noqa: E402
from parking.matching import anchor_point, occupied_spots, raw_states  # noqa: E402
from parking.smoothing import SpotSmoother  # noqa: E402
from parking.spots import (Lookups, add_extra_spots, all_spot_ids,  # noqa: E402
                           build_spot_map, camera_positions, outlines_at,
                           paint_lookup_image, position_at, view_change)

# Two square spots side by side in a 200 x 100 image.
SPOT_MAP = {
    "lot": "TEST",
    "image_size": [200, 100],
    "spots": [
        {"id": 1, "name": "S01", "polygon": [[10, 20], [90, 20], [90, 90], [10, 90]]},
        {"id": 2, "name": "S02", "polygon": [[110, 20], [190, 20], [190, 90], [110, 90]]},
    ],
}

# The same camera after someone knocked it at noon on 3 January 2030: both
# spots now appear 60 pixels further right in the picture.
MOVED_SPOT_MAP = {
    **SPOT_MAP,
    "moves": [{
        "from": "2030-01-03T12:00:00",
        "reference_frame": "Sunny/2030-01-03/2030-01-03_12_00_00.jpg",
        "spots": [
            {"id": 1, "name": "S01", "polygon": [[70, 20], [100, 20], [100, 90], [70, 90]]},
            {"id": 2, "name": "S02", "polygon": [[170, 20], [199, 20], [199, 90], [170, 90]]},
        ],
    }],
}

PKLOT_XML = """<?xml version="1.0"?>
<parking id="ufpr04">
  <space id="1" occupied="1">
    <rotatedRect><center x="300" y="207"/><size w="55" h="32"/><angle d="-74"/></rotatedRect>
    <contour>
      <point x="278" y="230"/><point x="290" y="186"/><point x="324" y="185"/><point x="308" y="230"/>
    </contour>
  </space>
  <space id="2" occupied="0">
    <contour>
      <Point x="10" y="10"/><Point x="20" y="10"/><Point x="20" y="20"/><Point x="10" y="20"/>
    </contour>
  </space>
  <space id="3">
    <contour>
      <point x="30" y="10"/><point x="40" y="10"/><point x="40" y="20"/><point x="30" y="20"/>
    </contour>
  </space>
</parking>
"""


# ---- reading the dataset ----------------------------------------------------

def test_xml_is_read_with_outline_and_label(tmp_path):
    xml = tmp_path / "frame.xml"
    xml.write_text(PKLOT_XML)
    spots = read_annotation(xml)
    assert spots[1]["polygon"] == [[278, 230], [290, 186], [324, 185], [308, 230]]
    assert spots[1]["occupied"] is True
    assert spots[2]["occupied"] is False          # also checks the "Point" spelling
    assert spots[3]["occupied"] is None           # unlabelled spot


def test_damaged_xml_does_not_crash(tmp_path):
    xml = tmp_path / "broken.xml"
    xml.write_text("<parking><space id='1'")
    assert read_annotation(xml) == {}


def test_frames_are_listed_in_time_order(tmp_path):
    folder = tmp_path / "UFPR04" / "Sunny" / "2012-12-11"
    folder.mkdir(parents=True)
    for stem in ["2012-12-11_15_16_58", "2012-12-11_09_00_00"]:
        (folder / f"{stem}.jpg").write_bytes(b"x")
        (folder / f"{stem}.xml").write_text(PKLOT_XML)
    (folder / "2012-12-11_10_00_00.jpg").write_bytes(b"x")     # no XML: must be skipped
    frames = list_frames(tmp_path / "UFPR04")
    assert [f.time.hour for f in frames] == [9, 15]
    assert frames[0].weather == "Sunny"
    assert frames[0].key == "Sunny/2012-12-11/2012-12-11_09_00_00.jpg"


# ---- matching cars to spots -------------------------------------------------

def test_anchor_point_moves_down_the_box():
    box = [100, 0, 140, 80, 0.9, 2]
    assert anchor_point(box, 0.0) == (120, 0)     # top edge
    assert anchor_point(box, 0.5) == (120, 40)    # centre
    assert anchor_point(box, 1.0) == (120, 80)    # bottom edge


def test_car_in_a_spot_marks_only_that_spot():
    lookup = paint_lookup_image(SPOT_MAP)
    car_in_spot_1 = [20, 30, 80, 80, 0.9, 2]
    assert raw_states([1, 2], [car_in_spot_1], lookup, 0.25, 0.5) == {1: True, 2: False}


def test_car_in_the_lane_is_ignored():
    lookup = paint_lookup_image(SPOT_MAP)
    car_between_spots = [92, 30, 108, 80, 0.9, 2]      # its centre is in the gap
    assert occupied_spots([car_between_spots], lookup, 0.25, 0.5) == {}


def test_unsure_detections_are_ignored():
    lookup = paint_lookup_image(SPOT_MAP)
    weak = [20, 30, 80, 80, 0.10, 2]
    assert occupied_spots([weak], lookup, 0.25, 0.5) == {}
    assert occupied_spots([weak], lookup, 0.05, 0.5) == {1: 0.10}


def test_anchor_height_decides_between_neighbouring_rows():
    # A tall box that starts above spot 1 and ends inside it: the top of the
    # box is outside every spot, the bottom is inside spot 1. This is the
    # low-camera situation where you want the anchor near the bottom.
    lookup = paint_lookup_image(SPOT_MAP)
    tall = [30, 0, 70, 60, 0.9, 2]
    assert occupied_spots([tall], lookup, 0.25, 0.0) == {}
    assert occupied_spots([tall], lookup, 0.25, 1.0) == {1: 0.9}


def test_box_partly_outside_the_image_is_safe():
    lookup = paint_lookup_image(SPOT_MAP)
    assert occupied_spots([[150, 60, 400, 300, 0.9, 2]], lookup, 0.25, 1.0) == {}


# ---- a camera that was moved ------------------------------------------------

def _write_frame(lot_dir: Path, stamp: str, shift: int, spot_ids=(1, 2)) -> None:
    """One 200 x 100 photo and its XML, with every outline shifted right by `shift` pixels."""
    import cv2
    import numpy as np

    folder = lot_dir / "Sunny" / stamp[:10]
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{stamp}.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))
    spaces = []
    for spot_id in spot_ids:
        left = 10 + 60 * (spot_id - 1) + shift
        corners = [(left, 20), (left + 40, 20), (left + 40, 90), (left, 90)]
        points = "".join(f'<point x="{x}" y="{y}"/>' for x, y in corners)
        spaces.append(f'<space id="{spot_id}" occupied="0"><contour>{points}</contour></space>')
    (folder / f"{stamp}.xml").write_text(f"<parking>{''.join(spaces)}</parking>")


def test_spot_map_of_a_camera_that_never_moved_has_no_moves(tmp_path):
    lot_dir = tmp_path / "CAM"
    _write_frame(lot_dir, "2030-01-01_08_00_00", shift=0, spot_ids=(1,))   # this XML misses spot 2
    _write_frame(lot_dir, "2030-01-01_08_05_00", shift=0)
    _write_frame(lot_dir, "2030-01-02_08_00_00", shift=2)                  # 2 px: a redrawn line, not a move
    spot_map = build_spot_map(list_frames(lot_dir), "CAM")
    assert "moves" not in spot_map
    assert [spot["id"] for spot in spot_map["spots"]] == [1, 2]            # took the fuller XML
    assert spot_map["image_size"] == [200, 100]


def test_spot_map_starts_a_new_position_when_the_outlines_jump(tmp_path):
    lot_dir = tmp_path / "CAM"
    _write_frame(lot_dir, "2030-01-01_08_00_00", shift=0)
    _write_frame(lot_dir, "2030-01-02_08_00_00", shift=0)
    _write_frame(lot_dir, "2030-01-03_12_00_00", shift=30)                 # the camera was knocked
    _write_frame(lot_dir, "2030-01-04_08_00_00", shift=30)
    spot_map = build_spot_map(list_frames(lot_dir), "CAM")
    assert spot_map["spots"][0]["polygon"][0] == [10, 20]
    assert len(spot_map["moves"]) == 1
    move = spot_map["moves"][0]
    assert move["from"] == "2030-01-03T12:00:00"
    assert move["spots"][0]["polygon"][0] == [40, 20]
    assert move["reference_frame"] == "Sunny/2030-01-03/2030-01-03_12_00_00.jpg"


def test_each_moment_gets_the_outlines_that_were_right_then():
    before = datetime(2030, 1, 3, 11, 59)
    after = datetime(2030, 1, 3, 12, 0)
    assert position_at(MOVED_SPOT_MAP, before) == 0
    assert position_at(MOVED_SPOT_MAP, after) == 1
    assert outlines_at(MOVED_SPOT_MAP, before)[0]["polygon"][0] == [10, 20]
    assert outlines_at(MOVED_SPOT_MAP, after)[0]["polygon"][0] == [70, 20]
    assert len(camera_positions(MOVED_SPOT_MAP)) == 2
    assert position_at(SPOT_MAP, after) == 0                # a camera that never moved


def test_a_car_is_still_found_in_its_spot_after_the_camera_moved():
    # After the move, spot 1 appears at x = 70-100. A car standing in it has
    # its centre at x = 96, which the old outlines put in the gap between the
    # two spots. This is the "car is plainly there but shown as free" mistake.
    lookups = Lookups(MOVED_SPOT_MAP)
    car_in_spot_1_after_move = [92, 30, 100, 80, 0.9, 2]    # centre x = 96
    before = datetime(2030, 1, 3, 9, 0)
    after = datetime(2030, 1, 4, 9, 0)
    assert raw_states([1, 2], [car_in_spot_1_after_move], lookups.at(before), 0.25, 0.5) \
        == {1: False, 2: False}                             # old outlines: the car is "in the lane"
    assert raw_states([1, 2], [car_in_spot_1_after_move], lookups.at(after), 0.25, 0.5) \
        == {1: True, 2: False}                              # outlines for the new position: found


def test_evaluate_uses_the_outlines_for_each_frames_camera_position():
    lookups = Lookups(MOVED_SPOT_MAP)
    frames = [_frame("2030-01-02", 0), _frame("2030-01-04", 0)]          # one before the move, one after
    car_before = [20, 30, 80, 80, 0.9, 2]                                 # spot 1, old position
    car_after = [92, 30, 100, 80, 0.9, 2]                                 # spot 1, new position
    detections = {frames[0].key: [car_before], frames[1].key: [car_after]}
    truth = {frame.key: {1: True, 2: False} for frame in frames}
    result = evaluate(frames, detections, truth, [1, 2], lookups, 0.25, 0.5)
    assert (result.overall.hit, result.overall.missed, result.overall.false_alarm) == (2, 0, 0)

    # With only the first set of outlines, the frame after the move is wrong.
    stale = evaluate(frames, detections, truth, [1, 2], Lookups(SPOT_MAP), 0.25, 0.5)
    assert (stale.overall.hit, stale.overall.missed) == (1, 1)


# ---- spots marked by hand (the dataset has no outline for them) -------------

# One bay the dataset does not label, in the gap above both spots, marked on a
# frame taken before the camera was moved.
EXTRA = {"spots": [{"name": "X1", "polygon": [[10, 2], [60, 2], [60, 16], [10, 16]]},
                   {"name": "X2", "polygon": [[150, 2], [190, 2], [190, 16], [150, 16]]}]}


def _moved_60_right():
    """The view change of MOVED_SPOT_MAP: everything appears 60 pixels further right."""
    import numpy as np
    return np.array([[1.0, 0.0, 60.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def test_extra_spots_are_added_to_every_camera_position():
    import copy
    spot_map = copy.deepcopy(MOVED_SPOT_MAP)
    notes = add_extra_spots(spot_map, EXTRA, marked_position=0, view_changes={1: _moved_60_right()})

    first, second = camera_positions(spot_map)
    added = [spot for spot in first["spots"] if spot.get("labelled") is False]
    assert [(spot["id"], spot["name"]) for spot in added] == [(3, "X1"), (4, "X2")]   # ids carry on after 1, 2
    assert added[0]["polygon"] == [[10, 2], [60, 2], [60, 16], [10, 16]]              # as marked

    moved = {spot["name"]: spot for spot in second["spots"] if spot.get("labelled") is False}
    assert moved["X1"]["polygon"] == [[70, 2], [120, 2], [120, 16], [70, 16]]         # carried 60 px right
    assert moved["X1"]["id"] == 3                                                     # same spot, same id
    assert "X2" not in moved                              # its centre is now at x = 230, off the 200 px picture
    assert notes == ["X2 is outside the picture in camera position 2"]

    assert all_spot_ids(spot_map) == [1, 2, 3, 4]
    assert all_spot_ids(spot_map, labelled=True) == [1, 2]
    assert all_spot_ids(spot_map, labelled=False) == [3, 4]


def test_a_position_that_cannot_be_lined_up_gets_no_extra_spots():
    import copy
    spot_map = copy.deepcopy(MOVED_SPOT_MAP)
    notes = add_extra_spots(spot_map, EXTRA, marked_position=0, view_changes={})
    assert len(spot_map["spots"]) == 4
    assert len(spot_map["moves"][0]["spots"]) == 2
    assert "could not be lined up" in notes[0]


def test_a_car_in_an_extra_spot_is_found_and_labelled_spots_win_overlaps():
    import copy
    spot_map = copy.deepcopy(SPOT_MAP)
    overlapping = {"spots": [{"name": "X1", "polygon": [[10, 2], [60, 2], [60, 40], [10, 40]]}]}
    add_extra_spots(spot_map, overlapping, marked_position=0, view_changes={})
    lookup = paint_lookup_image(spot_map)
    assert lookup[10, 30] == 3          # only the extra spot covers this pixel
    assert lookup[30, 30] == 1          # both cover it: the labelled spot keeps it
    car_in_extra = [20, 4, 50, 16, 0.9, 2]
    assert raw_states([1, 2, 3], [car_in_extra], lookup, 0.25, 0.5) == {1: False, 2: False, 3: True}


def test_evaluate_ignores_spots_that_have_no_label():
    import copy
    spot_map = copy.deepcopy(SPOT_MAP)
    add_extra_spots(spot_map, EXTRA, marked_position=0, view_changes={})
    frame = _frame("2030-01-01", 0)
    car_in_extra = [20, 4, 50, 16, 0.9, 2]
    truth = {frame.key: {1: False, 2: False}}             # the dataset knows nothing about spots 3 and 4
    result = evaluate([frame], {frame.key: [car_in_extra]}, truth, all_spot_ids(spot_map),
                      Lookups(spot_map), 0.25, 0.5)
    assert result.overall.total == 2 and result.overall.correct_free == 2


def test_view_change_finds_how_far_the_picture_moved():
    import cv2
    import numpy as np

    # A made-up "car park": blurry random blobs give plenty of distinctive details.
    rng = np.random.default_rng(3)
    scene = np.full((420, 640, 3), 90, dtype=np.uint8)
    for _ in range(260):
        x, y = int(rng.integers(0, 640)), int(rng.integers(0, 420))
        colour = [int(v) for v in rng.integers(0, 255, 3)]
        if rng.random() < 0.5:
            cv2.circle(scene, (x, y), int(rng.integers(4, 14)), colour, -1)
        else:
            cv2.rectangle(scene, (x, y), (x + int(rng.integers(6, 30)), y + int(rng.integers(6, 30))),
                          colour, -1)
    scene = cv2.GaussianBlur(scene, (5, 5), 0)
    before = scene[20:380, 60:600]
    after = scene[8:368, 30:570]              # the camera turned: everything is 30 px right, 12 px down

    matrix = view_change(before, after)
    corner = cv2.perspectiveTransform(np.array([[[100.0, 100.0]]]), matrix)[0, 0]
    assert abs(corner[0] - 130) < 1.5 and abs(corner[1] - 112) < 1.5


def test_view_change_refuses_two_unrelated_pictures():
    import numpy as np
    import pytest

    rng = np.random.default_rng(5)
    one = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    other = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        view_change(one, other)


# ---- smoothing --------------------------------------------------------------

def test_first_frame_is_accepted_immediately():
    smoother = SpotSmoother([1], confirm_frames=3)
    assert smoother.update({1: True}) == []
    assert smoother.snapshot() == {1: True}


def test_one_wrong_frame_does_not_flip_the_spot():
    smoother = SpotSmoother([1], confirm_frames=2)
    smoother.update({1: True})
    assert smoother.update({1: False}) == []        # one frame says free: not believed
    assert smoother.update({1: True}) == []         # back to occupied: counter resets
    assert smoother.update({1: False}) == []        # one frame again
    assert smoother.snapshot() == {1: True}


def test_change_is_confirmed_after_enough_frames():
    smoother = SpotSmoother([1], confirm_frames=2)
    smoother.update({1: True})
    smoother.update({1: False})
    assert smoother.update({1: False}) == [(1, False)]
    assert smoother.snapshot() == {1: False}


def test_confirm_frames_of_one_means_no_smoothing():
    smoother = SpotSmoother([1], confirm_frames=1)
    smoother.update({1: True})
    assert smoother.update({1: False}) == [(1, False)]


# ---- measuring accuracy -----------------------------------------------------

def test_counts_arithmetic():
    counts = Counts()
    for truth, shown in [(True, True), (True, True), (True, False), (False, True),
                         (False, False), (False, False), (False, False), (False, False)]:
        counts.add(truth, shown)
    assert (counts.hit, counts.missed, counts.false_alarm, counts.correct_free) == (2, 1, 1, 4)
    assert counts.accuracy == 6 / 8
    assert counts.precision == 2 / 3
    assert counts.recall == 2 / 3


def _frame(day: str, minute: int) -> Frame:
    when = datetime.fromisoformat(f"{day}T08:{minute:02d}:00")
    key = f"Sunny/{day}/{when:%Y-%m-%d_%H_%M_%S}.jpg"
    return Frame(key, Path(key), Path(key).with_suffix(".xml"), when, "Sunny")


def test_days_are_split_without_overlap():
    frames = [_frame(f"2030-01-{d:02d}", m) for d in range(1, 7) for m in range(3)]
    tuning, test = split_days(frames)
    tuning_days = {f.day for f in tuning}
    test_days = {f.day for f in test}
    assert tuning_days == {"2030-01-01", "2030-01-04"}
    assert not (tuning_days & test_days)
    assert len(tuning) + len(test) == len(frames)


def test_evaluate_counts_hits_misses_and_false_alarms():
    lookup = Lookups(SPOT_MAP)
    frames = [_frame("2030-01-01", 0), _frame("2030-01-01", 5)]
    car_1 = [20, 30, 80, 80, 0.9, 2]
    car_2 = [120, 30, 180, 80, 0.9, 2]
    detections = {frames[0].key: [car_1], frames[1].key: [car_2]}
    truth = {frames[0].key: {1: True, 2: False},        # both right
             frames[1].key: {1: True, 2: None}}         # spot 1 missed, spot 2 unlabelled
    result = evaluate(frames, detections, truth, [1, 2], lookup, 0.25, 0.5)
    assert result.overall.total == 3                    # the unlabelled spot is not counted
    assert result.overall.hit == 1
    assert result.overall.correct_free == 1
    assert result.overall.missed == 1
    assert result.errors_per_frame[frames[1].key] == 1


def test_sweep_finds_the_threshold_that_removes_a_false_alarm():
    lookup = Lookups(SPOT_MAP)
    frame = _frame("2030-01-01", 0)
    real_car = [20, 30, 80, 80, 0.9, 2]
    ghost = [120, 30, 180, 80, 0.2, 2]                  # weak false detection in spot 2
    rows = sweep([frame], {frame.key: [real_car, ghost]}, {frame.key: {1: True, 2: False}},
                 [1, 2], lookup, min_confs=[0.1, 0.3], anchor_ys=[0.5])
    assert rows[0]["min_conf"] == 0.3 and rows[0]["accuracy"] == 1.0
    assert rows[1]["min_conf"] == 0.1 and rows[1]["accuracy"] == 0.5
