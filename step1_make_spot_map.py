"""
STEP 1 - Make the spot map.

What it does
    Reads the parking-spot outlines for one camera and saves them to
    output/<LOT>/spots.json. Also saves spots_preview.jpg, a frame with the
    outlines drawn on it, so you can see what the system "knows" about the
    camera's view.

Why
    The detector only says where cars are in the picture. The spot map is
    what turns a position in the picture into a spot name. In your basement
    you will make this file by clicking spot corners on a still frame; here
    we copy the outlines that come with the dataset.

    If the camera was moved during the recording, the old outlines no longer
    sit on the spots, so the map gets a fresh set from the moment of each
    move. You get one preview image per camera position.

Run
    python step1_make_spot_map.py
"""

import argparse
import json

import cv2

import config
from parking import paths
from parking.dataset import find_lot_dir, list_frames
from parking.draw import draw_spot_map
from parking.spots import (add_extra_spots, build_spot_map, camera_positions, position_at,
                           save_spot_map, view_change)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--lot", help="camera folder to use instead of config.LOT")
    args = parser.parse_args()
    if args.lot:
        config.LOT = args.lot

    lot_dir = find_lot_dir(paths.dataset_root(), config.LOT)
    frames = list_frames(lot_dir)
    days = sorted({frame.day for frame in frames})
    print(f"Camera folder : {lot_dir}")
    print(f"Frames found  : {len(frames)} across {len(days)} days "
          f"({days[0]} to {days[-1]})" if frames else "Frames found  : 0")

    print("Reading the outlines in every XML file ...")
    spot_map = build_spot_map(frames, config.LOT)
    labelled = len(spot_map["spots"])

    # Bays the camera can see but the dataset has no outline for, marked by hand.
    extra_path = paths.extra_spots_path()
    if extra_path.exists():
        extra = json.loads(extra_path.read_text())
        marked_on = next((frame for frame in frames if frame.key == extra["marked_on"]), None)
        if marked_on is None:
            raise SystemExit(f"{extra_path} says its corners were marked on "
                             f"{extra['marked_on']}, but there is no such frame.")
        # The corners were marked on one camera position. For each of the
        # others, line its quietest frame up with the frame they were marked on.
        marked_position = position_at(spot_map, marked_on.time)
        marked_image = cv2.imread(str(marked_on.image_path))
        view_changes, problems = {}, []
        for number, position in enumerate(camera_positions(spot_map)):
            if number == marked_position:
                continue
            try:
                view_changes[number] = view_change(
                    marked_image, cv2.imread(str(lot_dir / position["quiet_frame"])))
            except ValueError as problem:
                problems.append(f"camera position {number + 1}: {problem}")
        notes = add_extra_spots(spot_map, extra, marked_position, view_changes)
        print(f"Extra spots   : {len(extra['spots'])} marked by hand in {extra_path.name} "
              "(no labels, so not counted in accuracy)")
        for note in problems + notes:
            print(f"                {note}")

    save_spot_map(spot_map, paths.spot_map_path())
    print(f"Spots         : {len(spot_map['spots'])} ({labelled} from the dataset)")
    print(f"Saved         : {paths.spot_map_path()}")

    # One preview per camera position, each drawn on a frame from that position.
    positions = camera_positions(spot_map)
    if len(positions) > 1:
        print(f"Camera moved  : {len(positions) - 1} time(s) during the recording. "
              "The map holds one set of outlines per position:")
    for number, position in enumerate(positions, start=1):
        reference = cv2.imread(str(lot_dir / position["reference_frame"]))
        name = "spots_preview.jpg" if number == 1 else f"spots_preview_{number}.jpg"
        preview_path = paths.output_dir() / name
        cv2.imwrite(str(preview_path), draw_spot_map(reference, position["spots"]))
        if len(positions) > 1:
            since = "the start" if position["from"] is None else f"{position['from']:%d %b %Y, %H:%M}"
            print(f"  position {number}, from {since}: {preview_path}")
        else:
            print(f"Preview image : {preview_path}  <- open this to see the outlines")
    if len(positions) > 1:
        print("Open the previews to check each set of outlines sits on its spots.")


if __name__ == "__main__":
    main()
