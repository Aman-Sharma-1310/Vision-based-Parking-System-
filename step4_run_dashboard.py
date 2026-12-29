"""
STEP 4 - Run the live dashboard.

What it does
    Starts a small web server on your PC. A background loop plays the dataset
    back one frame at a time, as if each frame had just arrived from a CCTV
    camera, and pushes it through the whole pipeline:

        frame -> detector boxes -> match to spots -> smoothing -> current state

    The web page at http://127.0.0.1:8000 asks the server for the current
    state about once a second and redraws itself.

Why
    This is the part people will look at. It also has the same shape as the
    real system: to go live, the only piece you replace is "where the next
    frame comes from" (a camera stream instead of a folder of files).

Run
    python step4_run_dashboard.py
    python step4_run_dashboard.py --day 2012-12-11    start from a chosen day
    python step4_run_dashboard.py --live              ignore saved detections and
                                                      run the detector on every frame
    python step4_run_dashboard.py --port 8001         if port 8000 is already taken
Stop with Ctrl+C.
"""

import argparse
import threading
import time
from collections import deque

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

import config
from parking import paths
from parking.dataset import find_lot_dir, list_frames, read_annotation
from parking.detector import load_detections
from parking.matching import raw_states
from parking.smoothing import SpotSmoother
from parking.spots import Lookups, all_spot_ids, camera_positions, load_spot_map, position_at


class Replay:
    """Plays frames back in time order and keeps the current state of every spot."""

    def __init__(self, frames, spot_map, saved_detections, params, use_saved=True):
        self.frames = frames
        self.spot_map = spot_map
        self.lookups = Lookups(spot_map)     # one lookup image per camera position
        self.positions = camera_positions(spot_map)
        # A spot near the edge can be in the picture from one camera position
        # and out of it from another, so each position has its own list.
        self.visible = [[spot["id"] for spot in position["spots"]] for position in self.positions]
        self.names = {spot["id"]: spot["name"]
                      for position in self.positions for spot in position["spots"]}
        self.spot_ids = sorted(self.names)
        self.saved = saved_detections if use_saved else {}
        self.params = params
        self.detector = None                 # loaded only if a frame has no saved detections

        self.lock = threading.Lock()         # the web server and the loop share this object
        self.interval = config.REPLAY_SECONDS
        self.paused = False
        self.index = -1
        self.day = None
        self.smoother = SpotSmoother(self.spot_ids, config.CONFIRM_FRAMES)
        self.since = {}                      # spot id -> time of its last change
        self.labels = {}                     # spot id -> the dataset's label for the current frame
        self.events = deque(maxlen=40)       # most recent changes, newest first
        self.checks = 0                      # spot checks compared with labels so far
        self.matches = 0
        self.source = "saved detections"

    # -- one step of the pipeline -------------------------------------------
    def detections_for(self, frame):
        if frame.key in self.saved:
            self.source = "saved detections"
            return self.saved[frame.key]
        if self.detector is None:
            from parking.detector import YoloDetector
            print(f"Loading detector {config.MODEL} for live detection ...")
            self.detector = YoloDetector(config.MODEL, config.IMAGE_SIZE, config.DETECT_CONF_FLOOR,
                                         config.VEHICLE_CLASSES, config.DEVICE)
        import cv2
        self.source = "live detector"
        return self.detector.detect(cv2.imread(str(frame.image_path)))

    def advance(self) -> None:
        """Take the next frame and update every spot."""
        index = (self.index + 1) % len(self.frames)
        frame = self.frames[index]

        found = self.detections_for(frame)                               # 1. where are the cars?
        lookup = self.lookups.at(frame.time)                             #    (outlines for where the camera was)
        raw = raw_states(self.spot_ids, found, lookup,                   # 2. which spots are they in?
                         self.params["min_conf"], self.params["anchor_y"])
        annotation = read_annotation(frame.xml_path)                     # the dataset's answers

        with self.lock:
            if frame.day != self.day:
                # A new day (or the replay wrapped around): start from scratch.
                self.smoother = SpotSmoother(self.spot_ids, config.CONFIRM_FRAMES)
                self.since = {}
                self.day = frame.day
            changes = self.smoother.update(raw)                          # 3. smooth out flicker
            stamp = frame.time.isoformat()
            for spot_id in self.spot_ids:
                self.since.setdefault(spot_id, stamp)
            for spot_id, now_occupied in changes:
                self.since[spot_id] = stamp
                self.events.appendleft({"time": stamp, "spot": self.names[spot_id],
                                        "occupied": now_occupied})

            state = self.smoother.snapshot()
            self.labels = {spot_id: annotation.get(spot_id, {}).get("occupied")
                           for spot_id in self.spot_ids}
            for spot_id, label in self.labels.items():
                if label is not None:
                    self.checks += 1
                    self.matches += (label == state[spot_id])
            self.index = index

    def run_forever(self) -> None:
        while True:
            if not self.paused:
                try:
                    self.advance()
                except Exception as error:          # keep the dashboard alive on a bad frame
                    print(f"Skipped a frame: {error}")
                    with self.lock:
                        self.index = (self.index + 1) % len(self.frames)
            time.sleep(self.interval)

    # -- what the web page asks for -----------------------------------------
    def state(self) -> dict:
        with self.lock:
            if self.index < 0:
                return {"ready": False}
            frame = self.frames[self.index]
            position = position_at(self.spot_map, frame.time)
            everything = self.smoother.snapshot()
            current = {spot_id: everything[spot_id] for spot_id in self.visible[position]}
            occupied = sum(current.values())
            return {
                "ready": True,
                "lot": self.spot_map["lot"],
                "frame_index": self.index,
                "frame_count": len(self.frames),
                # Which set of outlines fits this frame. The page redraws the
                # outlines when this number changes (the camera was moved).
                "position": position,
                "time": frame.time.isoformat(),
                "weather": frame.weather,
                "paused": self.paused,
                "interval": self.interval,
                "source": self.source,
                "confirm_frames": config.CONFIRM_FRAMES,
                "counts": {"occupied": occupied, "free": len(current) - occupied,
                           "total": len(current)},
                "spots": {str(spot_id): {"occupied": current[spot_id],
                                         "since": self.since.get(spot_id),
                                         "label": self.labels.get(spot_id)}
                          for spot_id in current},
                "agreement": {"checks": self.checks, "matches": self.matches},
                "events": list(self.events),
            }


def create_app(replay: Replay) -> Flask:
    app = Flask(__name__, static_folder=None)
    dashboard = paths.PROJECT / "dashboard"

    @app.get("/")
    def index():
        return send_from_directory(dashboard, "index.html")

    @app.get("/api/spots")
    def spots():
        # The outlines only change when the camera was moved, so the page asks
        # once per camera position: /api/spots?position=1
        number = request.args.get("position", default=0, type=int)
        if not 0 <= number < len(replay.positions):
            abort(404)
        return jsonify({"lot": replay.spot_map["lot"],
                        "image_size": replay.spot_map["image_size"],
                        "spots": replay.positions[number]["spots"]})

    @app.get("/api/state")
    def state():
        return jsonify(replay.state())

    @app.get("/api/frame/<int:index>.jpg")
    def frame(index: int):
        if not 0 <= index < len(replay.frames):
            abort(404)
        return send_file(replay.frames[index].image_path, mimetype="image/jpeg", max_age=3600)

    @app.post("/api/control")
    def control():
        body = request.get_json(silent=True) or {}
        if "paused" in body:
            replay.paused = bool(body["paused"])
        if "interval" in body:
            replay.interval = min(10.0, max(0.2, float(body["interval"])))
        return jsonify({"paused": replay.paused, "interval": replay.interval})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--lot", help="camera folder to use instead of config.LOT")
    parser.add_argument("--day", help="start the replay from this day, e.g. 2012-12-11")
    parser.add_argument("--live", action="store_true",
                        help="run the detector on every frame instead of using saved detections")
    parser.add_argument("--port", type=int, help="port to serve on instead of config.PORT")
    args = parser.parse_args()
    if args.lot:
        config.LOT = args.lot
    if args.port:
        config.PORT = args.port

    lot_dir = find_lot_dir(paths.dataset_root(), config.LOT)
    spot_map = load_spot_map(paths.spot_map_path())
    frames = list_frames(lot_dir)
    saved = load_detections(paths.detections_path())
    if not args.live:
        with_saved = [frame for frame in frames if frame.key in saved]
        if with_saved:
            frames = with_saved
        else:
            print("No saved detections found; the detector will run on each frame as it is shown.")
    if not frames:
        raise SystemExit("No frames found. Check DATASET_ROOT and LOT in config.py.")

    # Start from the requested day, or else the day with the most frames.
    days = {}
    for frame in frames:
        days[frame.day] = days.get(frame.day, 0) + 1
    start_day = args.day if args.day in days else max(days, key=days.get)
    if args.day and args.day not in days:
        print(f"No frames for {args.day}; starting from {start_day} instead.")
    first = next(i for i, frame in enumerate(frames) if frame.day == start_day)
    frames = frames[first:] + frames[:first]

    params = paths.matching_params()
    print(f"Camera {config.LOT}: {len(all_spot_ids(spot_map))} spots, {len(frames)} frames, "
          f"starting at {start_day}")
    print(f"Matching settings ({params['source']}): min_conf={params['min_conf']}, "
          f"anchor_y={params['anchor_y']}")

    replay = Replay(frames, spot_map, saved, params, use_saved=not args.live)
    threading.Thread(target=replay.run_forever, daemon=True).start()

    print(f"\nDashboard: http://{config.HOST}:{config.PORT}   (Ctrl+C to stop)\n")
    create_app(replay).run(host=config.HOST, port=config.PORT, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
