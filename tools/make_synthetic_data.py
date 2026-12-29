"""
Make a small FAKE dataset, to check that the software runs on your machine
before you download the real 4.6 GB dataset.

What it makes
    data/synthetic/SYNTHETIC/...      computer-drawn frames in the same folder
                                      layout and XML format as PKLot
    output/SYNTHETIC/detections.json  simulated detector output (boxes placed
                                      on the drawn cars, with some deliberate
                                      misses and false alarms)

This proves nothing about accuracy. It only lets you try steps 1, 3 and 4
without a GPU, a detector or a download:

    python tools/make_synthetic_data.py
    python step1_make_spot_map.py --lot SYNTHETIC
    python step3_evaluate.py --lot SYNTHETIC
    python step4_run_dashboard.py --lot SYNTHETIC
"""

import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from parking import paths  # noqa: E402

WIDTH, HEIGHT = 1280, 720
DAYS = [("2030-01-06", "Sunny"), ("2030-01-07", "Cloudy"), ("2030-01-08", "Rainy"),
        ("2030-01-09", "Sunny"), ("2030-01-10", "Cloudy"), ("2030-01-11", "Sunny")]
FRAMES_PER_DAY = 72           # one every 5 minutes, 07:00 to 13:00
CAR_COLOURS = [(60, 60, 70), (200, 200, 205), (150, 40, 40), (40, 60, 150),
               (235, 235, 235), (30, 30, 30), (90, 120, 90)]


def make_spots() -> dict[int, list[list[int]]]:
    """Two rows of slanted spots, like bays seen from a camera off to one side."""
    spots, spot_id = {}, 1
    for top, bottom, lean, count, left, pitch in [(170, 300, 26, 12, 150, 84),
                                                  (430, 600, -30, 12, 120, 90)]:
        for i in range(count):
            x = left + i * pitch
            spots[spot_id] = [[x + lean, top], [x + lean + pitch - 10, top],
                              [x + pitch - 10, bottom], [x, bottom]]
            spot_id += 1
    return spots


def draw_frame(spots, occupied, colours, weather, rng) -> np.ndarray:
    shade = {"Sunny": 150, "Cloudy": 120, "Rainy": 95}[weather]
    image = np.full((HEIGHT, WIDTH, 3), shade, dtype=np.uint8)
    cv2.rectangle(image, (0, 330), (WIDTH, 400), (shade - 25,) * 3, -1)        # driving lane
    for spot_id, polygon in spots.items():
        corners = np.array(polygon, dtype=np.int32)
        cv2.polylines(image, [corners], True, (235, 235, 235), 2, cv2.LINE_AA)
        if occupied[spot_id]:
            centre = corners.mean(axis=0)
            body = (centre + (corners - centre) * 0.78).astype(np.int32)
            cv2.fillPoly(image, [body], colours[spot_id], cv2.LINE_AA)
            glass = (centre + (corners - centre) * 0.42).astype(np.int32)
            cv2.fillPoly(image, [glass], (60, 50, 40), cv2.LINE_AA)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def write_xml(path: Path, spots, occupied) -> None:
    lines = ['<?xml version="1.0"?>', '<parking id="synthetic">']
    for spot_id, polygon in spots.items():
        lines.append(f'  <space id="{spot_id}" occupied="{int(occupied[spot_id])}">')
        lines.append("    <contour>")
        lines += [f'      <point x="{x}" y="{y}" />' for x, y in polygon]
        lines += ["    </contour>", "  </space>"]
    lines.append("</parking>")
    path.write_text("\n".join(lines))


def simulate_detections(spots, occupied, rng, py_rng) -> list[list[float]]:
    """Pretend to be the detector: mostly right, sometimes wrong."""
    found = []
    for spot_id, polygon in spots.items():
        corners = np.array(polygon, dtype=np.float32)
        centre = corners.mean(axis=0)
        body = centre + (corners - centre) * 0.8
        x1, y1 = body.min(axis=0) + rng.normal(0, 4, 2)
        x2, y2 = body.max(axis=0) + rng.normal(0, 4, 2)
        if occupied[spot_id] and py_rng.random() > 0.05:            # 5% of cars missed
            found.append([round(float(x1), 1), round(float(y1), 1), round(float(x2), 1),
                          round(float(y2), 1), round(py_rng.uniform(0.35, 0.95), 3), 2])
        elif not occupied[spot_id] and py_rng.random() < 0.02:      # 2% false alarms
            found.append([round(float(x1), 1), round(float(y1), 1), round(float(x2), 1),
                          round(float(y2), 1), round(py_rng.uniform(0.06, 0.45), 3), 2])
    if py_rng.random() < 0.3:                                        # a car driving past
        x = py_rng.uniform(100, 1100)
        found.append([x, 335.0, x + 110, 395.0, round(py_rng.uniform(0.5, 0.9), 3), 2])
    return found


def main() -> None:
    config.LOT = "SYNTHETIC"
    rng = np.random.default_rng(7)
    py_rng = random.Random(7)
    spots = make_spots()
    lot_dir = paths.dataset_root() / "synthetic" / "SYNTHETIC"
    detections = {}

    for day, weather in DAYS:
        folder = lot_dir / weather / day
        folder.mkdir(parents=True, exist_ok=True)
        occupied = {spot_id: py_rng.random() < 0.15 for spot_id in spots}
        colours = {spot_id: py_rng.choice(CAR_COLOURS) for spot_id in spots}
        moment = datetime.fromisoformat(day + "T07:00:00")
        for step in range(FRAMES_PER_DAY):
            # Cars mostly arrive in the first half of the day and leave in the second.
            arrive = 0.10 if step < FRAMES_PER_DAY * 0.5 else 0.02
            leave = 0.01 if step < FRAMES_PER_DAY * 0.5 else 0.07
            for spot_id in spots:
                if occupied[spot_id] and py_rng.random() < leave:
                    occupied[spot_id] = False
                elif not occupied[spot_id] and py_rng.random() < arrive:
                    occupied[spot_id] = True
                    colours[spot_id] = py_rng.choice(CAR_COLOURS)
            stem = moment.strftime("%Y-%m-%d_%H_%M_%S")
            cv2.imwrite(str(folder / f"{stem}.jpg"), draw_frame(spots, occupied, colours, weather, rng))
            write_xml(folder / f"{stem}.xml", spots, occupied)
            detections[f"{weather}/{day}/{stem}.jpg"] = simulate_detections(spots, occupied, rng, py_rng)
            moment += timedelta(minutes=5)

    out = paths.output_dir("SYNTHETIC")
    (out / "detections.json").write_text(json.dumps(detections))
    (out / "detections_meta.json").write_text(json.dumps(
        {"model": "simulated (no real detector)", "image_size": WIDTH, "frames": len(detections)}))
    print(f"Wrote {len(detections)} synthetic frames to {lot_dir}")
    print(f"Wrote simulated detections to {out / 'detections.json'}")
    print("Next: python step1_make_spot_map.py --lot SYNTHETIC")


if __name__ == "__main__":
    main()
