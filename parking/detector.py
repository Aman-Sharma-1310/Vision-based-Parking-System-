"""
The vehicle detector: a pretrained YOLO model that finds cars in a frame.

"Pretrained" means someone already trained it on a large public photo
collection (COCO) containing cars, trucks, buses and many other objects.
We do not train anything. We hand it an image and it hands back boxes.

Each detection we return is a plain list:
    [x1, y1, x2, y2, confidence, class_number]
(x1, y1) is the top-left corner of the box and (x2, y2) the bottom-right, in
pixels. confidence is 0 to 1. class_number says what it thinks it is
(2 = car, 3 = motorcycle, 5 = bus, 7 = truck).
"""

from __future__ import annotations

import json
from pathlib import Path


class YoloDetector:
    def __init__(self, model_name: str, image_size: int, conf_floor: float,
                 classes: list[int], device=None):
        # Imported here, not at the top of the file, so that the scripts which
        # do not need the detector (evaluation, dashboard with saved
        # detections) still work on a machine without PyTorch.
        from ultralytics import YOLO

        self.model = YOLO(model_name)   # downloads the weights on first use
        self.image_size = image_size
        self.conf_floor = conf_floor
        self.classes = classes
        self.device = device

    def detect(self, image) -> list[list[float]]:
        """image is what cv2.imread returns (a numpy array)."""
        results = self.model.predict(
            image,
            imgsz=self.image_size,   # resize so the longer side is this many pixels
            conf=self.conf_floor,    # throw away boxes below this confidence
            classes=self.classes,    # only keep vehicle types
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes     # one image in, so one result out
        corners = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_numbers = boxes.cls.cpu().numpy()
        return [
            [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1),
             round(float(c), 3), int(k)]
            for (x1, y1, x2, y2), c, k in zip(corners, confidences, class_numbers)
        ]


# ---------------------------------------------------------------------------
# Saving detections to disk
# ---------------------------------------------------------------------------
# Running the detector is the slow part. Everything after it (matching cars to
# spots, smoothing, measuring accuracy) is fast. So we run the detector once,
# save its boxes for every frame in a JSON file, and reuse them. That lets you
# try different settings in seconds instead of minutes.

def load_detections(path: Path) -> dict[str, list]:
    """Returns {frame key: [detections]}. Empty if the file does not exist yet."""
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_detections(detections: dict[str, list], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(detections))
    temporary.replace(path)   # swap in one go, so a crash never leaves half a file
