"""
STEP 2 - Run the vehicle detector on the frames and save what it finds.

What it does
    Loads the pretrained YOLO model, shows it every frame of the chosen
    camera, and writes the boxes it finds to output/<LOT>/detections.json.
    Also saves detections_preview.jpg so you can see the detector's raw
    output on one frame.

Why
    This is the only slow step and the only one that needs the GPU. Saving
    the boxes means steps 3 and 4 can reuse them instantly. If you stop the
    script (Ctrl+C) and start it again, it continues where it left off.

Run
    python step2_run_detector.py              all frames
    python step2_run_detector.py --limit 200  first 200 frames (quick try)
    python step2_run_detector.py --every 4    every 4th frame (4x faster)
"""

import argparse
import json
import time

import cv2

import config
from parking import paths
from parking.dataset import find_lot_dir, list_frames
from parking.detector import YoloDetector, load_detections, save_detections
from parking.draw import draw_detections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--lot", help="camera folder to use instead of config.LOT")
    parser.add_argument("--limit", type=int, help="only process the first N frames")
    parser.add_argument("--every", type=int, default=1, help="process every Nth frame")
    args = parser.parse_args()
    if args.lot:
        config.LOT = args.lot

    lot_dir = find_lot_dir(paths.dataset_root(), config.LOT)
    frames = list_frames(lot_dir)[:: max(1, args.every)]
    if args.limit:
        frames = frames[: args.limit]

    detections = load_detections(paths.detections_path())
    _stop_if_settings_changed(detections)
    todo = [frame for frame in frames if frame.key not in detections]
    print(f"{len(frames)} frames selected, {len(frames) - len(todo)} already done, "
          f"{len(todo)} to go.")
    if not todo:
        print("Nothing to do. Delete output/<LOT>/detections.json to start over.")
        return

    print(f"Loading model {config.MODEL} (downloads on first use) ...")
    detector = YoloDetector(config.MODEL, config.IMAGE_SIZE, config.DETECT_CONF_FLOOR,
                            config.VEHICLE_CLASSES, config.DEVICE)
    _report_device()

    started = time.time()
    preview_done = (paths.output_dir() / "detections_preview.jpg").exists()
    try:
        for count, frame in enumerate(todo, start=1):
            image = cv2.imread(str(frame.image_path))
            if image is None:
                continue                      # unreadable file; skip it
            found = detector.detect(image)
            detections[frame.key] = found

            if not preview_done and len(found) >= 3:
                preview = draw_detections(image, found, config.MIN_CONF, config.ANCHOR_Y)
                cv2.imwrite(str(paths.output_dir() / "detections_preview.jpg"), preview)
                preview_done = True

            if count % 50 == 0 or count == len(todo):
                speed = count / (time.time() - started)
                remaining = (len(todo) - count) / speed
                print(f"  {count}/{len(todo)} frames  "
                      f"{speed:.1f} frames/s  about {remaining / 60:.1f} min left")
            if count % 500 == 0:
                save_detections(detections, paths.detections_path())   # safety save
    except KeyboardInterrupt:
        print("\nStopped early. Progress is saved; run again to continue.")
    finally:
        save_detections(detections, paths.detections_path())
        meta = {"model": config.MODEL, "image_size": config.IMAGE_SIZE,
                "conf_floor": config.DETECT_CONF_FLOOR, "frames": len(detections)}
        (paths.output_dir() / "detections_meta.json").write_text(json.dumps(meta, indent=1))

    print(f"Saved  : {paths.detections_path()}")
    print(f"Preview: {paths.output_dir() / 'detections_preview.jpg'}  "
          "<- boxes the detector drew on one frame")


def _stop_if_settings_changed(detections: dict) -> None:
    """
    Saved boxes are only reusable if they were made with today's settings.

    Without this check, changing MODEL or IMAGE_SIZE in config.py and running
    step 2 again would say "nothing to do" and steps 3 and 4 would quietly
    keep using the old boxes.
    """
    meta_path = paths.output_dir() / "detections_meta.json"
    if not detections or not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text())
    now = {"model": config.MODEL, "image_size": config.IMAGE_SIZE,
           "conf_floor": config.DETECT_CONF_FLOOR}
    changed = [f"{name}: saved with {meta[name]}, config.py now says {value}"
               for name, value in now.items() if name in meta and meta[name] != value]
    if changed:
        raise SystemExit(
            "The saved detections were made with different settings:\n  "
            + "\n  ".join(changed)
            + f"\nDelete {paths.detections_path()} to run the detector again with the new "
              "settings, or put config.py back.")


def _report_device() -> None:
    """Tell the user whether the GPU is actually being used."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("No GPU visible to PyTorch, running on the CPU (slower). "
                  "See 'GPU not used' in GUIDE.md.")
    except Exception:
        pass


if __name__ == "__main__":
    main()
