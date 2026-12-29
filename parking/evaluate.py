"""
Measuring how often the system is right.

For every frame and every spot we have two answers:
  * what the system decided (occupied or free), and
  * what a person marked in the dataset (the "truth").

Each spot in each frame is one "check". There are four possible outcomes:

    truth occupied, system says occupied  -> correct          (hit)
    truth free,     system says free      -> correct          (correct free)
    truth free,     system says occupied  -> wrong            (false alarm)
    truth occupied, system says free      -> wrong            (missed car)

From the four counts we get:
  accuracy  = correct checks / all checks
  precision = of the spots shown as occupied, how many really were
  recall    = of the spots that really were occupied, how many we showed
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dataset import Frame, read_annotation
from .matching import anchor_point, raw_states
from .smoothing import SpotSmoother
from .spots import Lookups


@dataclass
class Counts:
    hit: int = 0            # occupied, shown occupied
    correct_free: int = 0   # free, shown free
    false_alarm: int = 0    # free, shown occupied
    missed: int = 0         # occupied, shown free

    def add(self, truth: bool, predicted: bool) -> None:
        if truth and predicted:
            self.hit += 1
        elif not truth and not predicted:
            self.correct_free += 1
        elif predicted:
            self.false_alarm += 1
        else:
            self.missed += 1

    @property
    def total(self) -> int:
        return self.hit + self.correct_free + self.false_alarm + self.missed

    @property
    def accuracy(self) -> float:
        return (self.hit + self.correct_free) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        shown = self.hit + self.false_alarm
        return self.hit / shown if shown else 0.0

    @property
    def recall(self) -> float:
        real = self.hit + self.missed
        return self.hit / real if real else 0.0

    def as_dict(self) -> dict:
        return {"checks": self.total, "accuracy": self.accuracy, "precision": self.precision,
                "recall": self.recall, "hit": self.hit, "correct_free": self.correct_free,
                "false_alarm": self.false_alarm, "missed": self.missed}


@dataclass
class Result:
    overall: Counts = field(default_factory=Counts)
    by_weather: dict[str, Counts] = field(default_factory=dict)
    by_spot: dict[int, Counts] = field(default_factory=dict)
    errors_per_frame: dict[str, int] = field(default_factory=dict)


def load_truth(frames: list[Frame], spot_ids: list[int]) -> dict[str, dict[int, bool | None]]:
    """Read the correct answers for every frame once, so we can reuse them."""
    wanted = set(spot_ids)
    truth = {}
    for frame in frames:
        annotation = read_annotation(frame.xml_path)
        truth[frame.key] = {spot_id: info["occupied"]
                            for spot_id, info in annotation.items() if spot_id in wanted}
    return truth


def split_days(frames: list[Frame]) -> tuple[list[Frame], list[Frame]]:
    """
    Split the frames into a tuning set and a test set, by whole days.

    We choose the two matching settings by trying them on the tuning days.
    If we then reported accuracy on those same days, the number would be
    flattering: the settings were picked because they suit those exact frames.
    So the reported accuracy comes only from days the tuning never saw.

    Every third day goes to tuning; the rest are the test.
    """
    days = sorted({frame.day for frame in frames})
    if len(days) < 3:
        return frames, frames          # too little data to split; caller warns
    tuning_days = set(days[::3])
    tuning = [frame for frame in frames if frame.day in tuning_days]
    test = [frame for frame in frames if frame.day not in tuning_days]
    return tuning, test


def evaluate(frames: list[Frame], detections: dict[str, list], truth: dict,
             spot_ids: list[int], lookups: Lookups, min_conf: float, anchor_y: float,
             confirm_frames: int = 1) -> Result:
    """
    Run the matching (and smoothing, if confirm_frames > 1) over the frames
    and count the four outcomes.

    Each frame is matched against the outlines that were right when it was
    taken (lookups.at), so a camera that was moved part-way through does not
    get judged against outlines drawn for its old position.
    """
    result = Result()
    smoother = None
    current_day = None

    for frame in frames:
        if frame.key not in detections:
            continue
        predicted = raw_states(spot_ids, detections[frame.key], lookups.at(frame.time),
                               min_conf, anchor_y)

        if confirm_frames > 1:
            if frame.day != current_day:
                # The camera is off overnight, so each day starts fresh.
                smoother = SpotSmoother(spot_ids, confirm_frames)
                current_day = frame.day
            smoother.update(predicted)
            predicted = smoother.snapshot()

        errors = 0
        for spot_id, answer in truth.get(frame.key, {}).items():
            if answer is None:
                continue                     # nobody labelled this spot in this frame
            shown = predicted[spot_id]
            result.overall.add(answer, shown)
            result.by_weather.setdefault(frame.weather, Counts()).add(answer, shown)
            result.by_spot.setdefault(spot_id, Counts()).add(answer, shown)
            errors += answer != shown
        result.errors_per_frame[frame.key] = errors
    return result


def sweep(frames: list[Frame], detections: dict[str, list], truth: dict,
          spot_ids: list[int], lookups: Lookups,
          min_confs: list[float], anchor_ys: list[float]) -> list[dict]:
    """
    Try every combination of the two matching settings and report the accuracy
    of each. Returns a list of rows, best first.
    """
    rows = []
    for anchor_y in anchor_ys:
        # For this anchor height, work out once which spot every detection
        # lands in. Changing min_conf afterwards is then just a filter.
        placed = {}
        for frame in frames:
            found = detections.get(frame.key)
            if found is None:
                continue
            lookup = lookups.at(frame.time)
            height, width = lookup.shape
            spots, confidences = [], []
            for detection in found:
                x, y = anchor_point(detection, anchor_y)
                spots.append(int(lookup[min(max(y, 0), height - 1), min(max(x, 0), width - 1)]))
                confidences.append(detection[4])
            placed[frame.key] = (np.array(spots, dtype=int), np.array(confidences))

        for min_conf in min_confs:
            counts = Counts()
            for key, (spots, confidences) in placed.items():
                occupied = set(spots[confidences >= min_conf].tolist())
                for spot_id, answer in truth.get(key, {}).items():
                    if answer is not None:
                        counts.add(answer, spot_id in occupied)
            rows.append({"min_conf": min_conf, "anchor_y": anchor_y, **counts.as_dict()})
    rows.sort(key=lambda row: row["accuracy"], reverse=True)
    return rows

