"""Where each script reads and writes its files. One place, so they all agree."""

from __future__ import annotations

import json
from pathlib import Path

import config

PROJECT = Path(__file__).resolve().parent.parent


def output_dir(lot: str | None = None) -> Path:
    folder = PROJECT / "output" / (lot or config.LOT)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def dataset_root() -> Path:
    root = Path(config.DATASET_ROOT)
    return root if root.is_absolute() else PROJECT / root


def spot_map_path() -> Path:
    return output_dir() / "spots.json"


def extra_spots_path() -> Path:
    """Hand-marked spots the dataset has no outline for. Optional; kept in git."""
    return PROJECT / "extra_spots" / f"{config.LOT}.json"


def detections_path() -> Path:
    return output_dir() / "detections.json"


def tuned_params_path() -> Path:
    return output_dir() / "tuned_params.json"


def report_path() -> Path:
    return output_dir() / "report.html"


def matching_params() -> dict:
    """
    The two matching settings to use: the tuned ones from step 3 if that has
    been run, otherwise the starting values in config.py.
    """
    params = {"min_conf": config.MIN_CONF, "anchor_y": config.ANCHOR_Y, "source": "config.py"}
    path = tuned_params_path()
    if path.exists():
        tuned = json.loads(path.read_text())
        params.update(min_conf=tuned["min_conf"], anchor_y=tuned["anchor_y"],
                      source="tuned in step 3")
    return params
