"""
Reading the PKLot dataset.

PKLot is a set of photos taken by fixed cameras every 5 minutes. Next to each
photo there is an XML file with the same name. The XML lists every parking
spot in the photo: its outline (four corner points) and whether a person
marked it as occupied. Example:

    data/PKLot/PKLot/UFPR04/Sunny/2012-12-11/2012-12-11_15_16_58.jpg
    data/PKLot/PKLot/UFPR04/Sunny/2012-12-11/2012-12-11_15_16_58.xml

    <space id="1" occupied="0">
      <contour>
        <point x="278" y="230"/> <point x="290" y="186"/> ...
      </contour>
    </space>

We use the photos as a stand-in for your CCTV frames, the outlines as a
stand-in for the outlines you will draw by hand, and the occupied/empty
marks as the "correct answers" to measure accuracy against.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

WEATHERS = ("Sunny", "Cloudy", "Rainy")
_STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})_(\d{2})_(\d{2})")


@dataclass
class Frame:
    """One photo from the camera, plus where its answer sheet (XML) is."""

    key: str            # path relative to the camera folder, e.g. "Sunny/2012-12-11/2012-12-11_15_16_58.jpg"
    image_path: Path
    xml_path: Path
    time: datetime      # when the photo was taken (read from the file name)
    weather: str        # Sunny / Cloudy / Rainy (read from the folder name)

    @property
    def day(self) -> str:
        return self.time.strftime("%Y-%m-%d")


def find_lot_dir(dataset_root: str | Path, lot: str) -> Path:
    """
    Find the camera folder (e.g. UFPR04) somewhere under dataset_root.

    People extract the archive in different ways, so instead of insisting on
    one exact path we look for a folder with the right name that contains at
    least one of the weather folders.
    """
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder '{root}' does not exist. Check DATASET_ROOT in config.py."
        )
    candidates = [root] if root.name == lot else []
    candidates += sorted(p for p in root.rglob(lot) if p.is_dir())
    for folder in candidates:
        if "Segmented" in str(folder):
            continue  # PKLotSegmented holds cropped spots, not full frames
        if any((folder / w).is_dir() for w in WEATHERS):
            return folder
    raise FileNotFoundError(
        f"Could not find a '{lot}' folder with Sunny/Cloudy/Rainy inside '{root}'. "
        "Check DATASET_ROOT and LOT in config.py."
    )


def list_frames(lot_dir: Path) -> list[Frame]:
    """All photos of one camera that have an XML file, oldest first."""
    frames = []
    for image_path in lot_dir.rglob("*.jpg"):
        xml_path = image_path.with_suffix(".xml")
        match = _STAMP.search(image_path.stem)
        if not xml_path.exists() or not match:
            continue
        try:
            when = datetime(*map(int, match.groups()))
        except ValueError:
            continue
        rel = image_path.relative_to(lot_dir)
        weather = rel.parts[0] if rel.parts[0] in WEATHERS else "Unknown"
        frames.append(Frame(rel.as_posix(), image_path, xml_path, when, weather))
    frames.sort(key=lambda f: f.time)
    return frames


def read_annotation(xml_path: Path) -> dict[int, dict]:
    """
    Read one XML file.

    Returns {spot_id: {"polygon": [[x, y], ...], "occupied": True/False/None}}.
    "occupied" is None when the person labelling left that spot unmarked;
    we skip those when measuring accuracy.
    """
    spots: dict[int, dict] = {}
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return spots  # a handful of files in the dataset are damaged; ignore them

    for space in root.iter():
        if space.tag.lower() != "space":
            continue
        try:
            spot_id = int(space.attrib.get("id"))
        except (TypeError, ValueError):
            continue

        polygon = []
        for node in space.iter():
            # The corner points are <point x=".." y=".."/> inside <contour>.
            # (Some files spell it "Point", hence the lower().)
            if node.tag.lower() == "point" and "x" in node.attrib and "y" in node.attrib:
                polygon.append([int(float(node.attrib["x"])), int(float(node.attrib["y"]))])
        if len(polygon) < 3:
            continue

        mark = space.attrib.get("occupied")
        occupied = None if mark is None else (mark.strip() == "1")
        spots[spot_id] = {"polygon": polygon, "occupied": occupied}
    return spots
