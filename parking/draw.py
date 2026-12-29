"""Drawing results on top of a frame, so you can check them with your own eyes."""

from __future__ import annotations

import base64

import cv2
import numpy as np

from .matching import anchor_point

# OpenCV colours are (blue, green, red), not (red, green, blue).
FREE = (117, 158, 29)       # teal
OCCUPIED = (48, 90, 216)    # coral
WRONG = (0, 215, 255)       # yellow
BOX = (255, 255, 255)       # white


def draw_spot_map(image: np.ndarray, spots: list[dict]) -> np.ndarray:
    """Outlines and names only. Used for the preview in step 1."""
    canvas = image.copy()
    for spot in spots:
        corners = np.array(spot["polygon"], dtype=np.int32)
        cv2.polylines(canvas, [corners], True, WRONG, 2)
        _label(canvas, spot["name"], corners)
    return canvas


def draw_detections(image: np.ndarray, detections: list, min_conf: float,
                    anchor_y: float) -> np.ndarray:
    """Detector boxes with their confidence and anchor point. Preview for step 2."""
    canvas = image.copy()
    for detection in detections:
        if detection[4] < min_conf:
            continue
        x1, y1, x2, y2 = (int(v) for v in detection[:4])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX, 1)
        cv2.circle(canvas, anchor_point(detection, anchor_y), 4, WRONG, -1)
        cv2.putText(canvas, f"{detection[4]:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, BOX, 1, cv2.LINE_AA)
    return canvas


def draw_result(image: np.ndarray, spots: list[dict], predicted: dict[int, bool],
                truth: dict[int, bool | None] | None = None,
                detections: list | None = None, min_conf: float = 0.0,
                anchor_y: float = 0.5) -> np.ndarray:
    """
    The full picture: each spot tinted by what the system decided
    (teal = free, coral = occupied). If the correct answers are given, spots
    the system got wrong get a thick yellow outline.

    spots is the list of outlines that were right for this frame
    (spots.outlines_at).
    """
    canvas = image.copy()
    tint = image.copy()
    for spot in spots:
        corners = np.array(spot["polygon"], dtype=np.int32)
        colour = OCCUPIED if predicted.get(spot["id"]) else FREE
        cv2.fillPoly(tint, [corners], colour)
    canvas = cv2.addWeighted(tint, 0.38, canvas, 0.62, 0)

    for spot in spots:
        corners = np.array(spot["polygon"], dtype=np.int32)
        colour = OCCUPIED if predicted.get(spot["id"]) else FREE
        cv2.polylines(canvas, [corners], True, colour, 2, cv2.LINE_AA)
        if truth is not None:
            answer = truth.get(spot["id"])
            if answer is not None and answer != bool(predicted.get(spot["id"])):
                cv2.polylines(canvas, [corners], True, WRONG, 4, cv2.LINE_AA)

    if detections:
        for detection in detections:
            if detection[4] < min_conf:
                continue
            x1, y1, x2, y2 = (int(v) for v in detection[:4])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX, 1)
            cv2.circle(canvas, anchor_point(detection, anchor_y), 3, BOX, -1)
    return canvas


def to_data_uri(image: np.ndarray, width: int = 960, quality: int = 80) -> str:
    """Shrink an image and turn it into text that can sit inside an HTML file."""
    height = int(image.shape[0] * width / image.shape[1])
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode()


def _label(canvas: np.ndarray, text: str, corners: np.ndarray) -> None:
    cx, cy = corners.mean(axis=0).astype(int)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.putText(canvas, text, (cx - w // 2, cy + h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (cx - w // 2, cy + h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (255, 255, 255), 1, cv2.LINE_AA)
