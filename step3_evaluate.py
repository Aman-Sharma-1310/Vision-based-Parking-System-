"""
STEP 3 - Measure accuracy and write the report.

What it does
    1. Splits the days into "tuning" days and "test" days.
    2. On the tuning days, tries many combinations of the two matching
       settings (minimum confidence, anchor height) and keeps the best.
    3. On the test days, compares the system's answer for every spot in
       every frame with the label a person gave it in the dataset.
    4. Writes output/<LOT>/report.html, which you can open in a browser and
       show to people, and tuned_params.json, which the dashboard uses.

Why
    "It looks right" does not convince anyone. A number measured on frames
    the system was not tuned on does.

Run
    python step3_evaluate.py
    python step3_evaluate.py --no-tune     use the values in config.py as they are
"""

import argparse
import html
import json
from datetime import datetime

import cv2

import config
from parking import paths
from parking.dataset import find_lot_dir, list_frames
from parking.detector import load_detections
from parking.draw import draw_result, to_data_uri
from parking.evaluate import Counts, evaluate, load_truth, split_days, sweep
from parking.matching import raw_states
from parking.spots import Lookups, all_spot_ids, camera_positions, load_spot_map, outlines_at

# The lowest value has to be config.DETECT_CONF_FLOOR or higher: step 2 does
# not save boxes below the floor, so a lower threshold would change nothing.
MIN_CONFS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
ANCHOR_YS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--lot", help="camera folder to use instead of config.LOT")
    parser.add_argument("--no-tune", action="store_true",
                        help="skip tuning and use MIN_CONF and ANCHOR_Y from config.py")
    args = parser.parse_args()
    if args.lot:
        config.LOT = args.lot

    lot_dir = find_lot_dir(paths.dataset_root(), config.LOT)
    spot_map = load_spot_map(paths.spot_map_path())
    lookups = Lookups(spot_map)     # one lookup image per camera position
    spot_ids = all_spot_ids(spot_map)

    detections = load_detections(paths.detections_path())
    frames = [frame for frame in list_frames(lot_dir) if frame.key in detections]
    if not frames:
        raise SystemExit("No saved detections found. Run step2_run_detector.py first.")
    print(f"{len(frames)} frames have saved detections. Reading the dataset's labels ...")
    truth = load_truth(frames, spot_ids)

    tuning, test = split_days(frames)
    same_data = tuning is test
    if same_data:
        print("Fewer than 3 days of frames: tuning and testing on the same frames. "
              "Treat the accuracy as optimistic.")

    # --- choose the matching settings -------------------------------------
    if args.no_tune:
        grid = []
        best = {"min_conf": config.MIN_CONF, "anchor_y": config.ANCHOR_Y}
        print(f"Using config.py settings: min_conf={best['min_conf']}, anchor_y={best['anchor_y']}")
    else:
        print(f"Tuning on {len(tuning)} frames ({len(MIN_CONFS) * len(ANCHOR_YS)} combinations) ...")
        grid = sweep(tuning, detections, truth, spot_ids, lookups, MIN_CONFS, ANCHOR_YS)
        # Several combinations often tie. Among the best, prefer the one closest
        # to the starting values in config.py, so the choice is not arbitrary.
        grid.sort(key=lambda row: (-round(row["accuracy"], 4),
                                   abs(row["anchor_y"] - config.ANCHOR_Y),
                                   abs(row["min_conf"] - config.MIN_CONF)))
        best = {"min_conf": grid[0]["min_conf"], "anchor_y": grid[0]["anchor_y"]}
        paths.tuned_params_path().write_text(json.dumps(best, indent=1))
        print(f"Best on tuning days: min_conf={best['min_conf']}, anchor_y={best['anchor_y']} "
              f"({grid[0]['accuracy']:.1%})")

    # --- measure on the test days ------------------------------------------
    single = evaluate(test, detections, truth, spot_ids, lookups,
                      best["min_conf"], best["anchor_y"], confirm_frames=1)
    smoothed = evaluate(test, detections, truth, spot_ids, lookups,
                        best["min_conf"], best["anchor_y"],
                        confirm_frames=config.CONFIRM_FRAMES)

    days = sorted({frame.day for frame in test})
    print()
    print(f"TEST: {len(test)} frames from {len(days)} days, {single.overall.total} spot checks")
    _print_counts("Each frame judged on its own", single.overall)
    if config.CONFIRM_FRAMES > 1:
        _print_counts(f"With smoothing (confirm after {config.CONFIRM_FRAMES} frames)",
                      smoothed.overall)

    # --- write the report ---------------------------------------------------
    samples = _sample_frames(test, single, lot_dir, spot_map, detections, truth,
                             lookups, spot_ids, best)
    meta_path = paths.output_dir() / "detections_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    page = _build_report(spot_map, meta, best, grid, tuning, test, same_data,
                         single, smoothed, samples)
    paths.report_path().write_text(page, encoding="utf-8")
    (paths.output_dir() / "metrics.json").write_text(json.dumps({
        "lot": config.LOT, "settings": best, "test_frames": len(test), "test_days": len(days),
        "single_frame": single.overall.as_dict(), "smoothed": smoothed.overall.as_dict(),
        "by_weather": {k: v.as_dict() for k, v in single.by_weather.items()},
    }, indent=1))
    print()
    print(f"Report: {paths.report_path()}  <- open this in your browser")


def _print_counts(title: str, counts: Counts) -> None:
    print(f"  {title}")
    print(f"    accuracy  {counts.accuracy:.2%}")
    print(f"    precision {counts.precision:.2%}   (shown occupied and really occupied)")
    print(f"    recall    {counts.recall:.2%}   (really occupied and shown occupied)")
    print(f"    false alarms {counts.false_alarm}, missed cars {counts.missed}")


def _sample_frames(test, result, lot_dir, spot_map, detections, truth, lookups, spot_ids, best):
    """Pick one ordinary frame and the two worst frames, and draw the result on each."""
    if not result.errors_per_frame:
        return []
    ranked = sorted(test, key=lambda frame: result.errors_per_frame.get(frame.key, 0))
    busy = [frame for frame in ranked[: max(1, len(ranked) // 2)]
            if sum(bool(v) for v in truth[frame.key].values()) >= len(truth[frame.key]) // 3]
    typical = (busy or ranked)[len(busy or ranked) // 2]
    picks = [("A typical frame", typical)]
    for frame in reversed(ranked[-2:]):
        if frame is not typical:
            picks.append(("One of the worst frames", frame))

    samples = []
    for title, frame in picks:
        image = cv2.imread(str(frame.image_path))
        if image is None:
            continue
        predicted = raw_states(spot_ids, detections[frame.key], lookups.at(frame.time),
                               best["min_conf"], best["anchor_y"])
        drawn = draw_result(image, outlines_at(spot_map, frame.time), predicted, truth[frame.key],
                            detections[frame.key], best["min_conf"], best["anchor_y"])
        errors = result.errors_per_frame.get(frame.key, 0)
        samples.append({
            "title": title,
            "caption": f"{frame.time:%d %b %Y, %H:%M} ({frame.weather.lower()}): "
                       f"{errors} of {len(truth[frame.key])} labelled spots wrong",
            "image": to_data_uri(drawn),
        })
    return samples


# ---------------------------------------------------------------------------
# The HTML report
# ---------------------------------------------------------------------------

CSS = """
:root { --ink:#1c2430; --muted:#5b6675; --line:#dfe3e8; --paper:#ffffff; --wash:#f4f6f8;
        --free:#1d9e75; --occupied:#d85a30; --accent:#1f5fa8; }
* { box-sizing:border-box; }
body { margin:0; background:var(--wash); color:var(--ink);
       font:16px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width:960px; margin:0 auto; padding:40px 24px 64px; }
h1 { font-size:28px; line-height:1.2; margin:0 0 6px; }
h2 { font-size:19px; margin:44px 0 10px; }
p { margin:0 0 12px; max-width:70ch; }
.meta { color:var(--muted); font-size:14px; }
.banner { background:#fff4d6; border:1px solid #e3b341; padding:12px 16px; border-radius:8px;
          margin:16px 0; font-size:15px; }
.headline { display:flex; flex-wrap:wrap; gap:16px; margin:24px 0 8px; }
.stat { flex:1 1 200px; background:var(--paper); border:1px solid var(--line); border-radius:10px;
        padding:18px 20px; }
.stat .n { font-size:38px; font-weight:650; line-height:1.1; font-variant-numeric:tabular-nums; }
.stat .l { color:var(--muted); font-size:14px; margin-top:4px; }
.wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; background:var(--paper); border:1px solid var(--line);
        border-radius:10px; font-size:15px; font-variant-numeric:tabular-nums; }
th, td { padding:9px 14px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }
th:first-child, td:first-child { text-align:left; white-space:normal; }
th { font-weight:600; color:var(--muted); font-size:13px; }
tr:last-child td { border-bottom:0; }
.bar { display:inline-block; height:8px; border-radius:4px; background:var(--accent);
       vertical-align:middle; margin-right:8px; }
.grid td { text-align:center; padding:7px 8px; }
.grid .best { outline:2px solid var(--ink); outline-offset:-2px; font-weight:650; }
figure { margin:18px 0 26px; }
figure img { width:100%; height:auto; display:block; border-radius:10px; border:1px solid var(--line); }
figcaption { color:var(--muted); font-size:14px; margin-top:6px; }
.key { display:flex; flex-wrap:wrap; gap:18px; font-size:14px; color:var(--muted); margin:6px 0 0; }
.key span::before { content:""; display:inline-block; width:12px; height:12px; border-radius:3px;
                    margin-right:6px; vertical-align:-1px; background:var(--c); }
ul { margin:0 0 12px; padding-left:20px; max-width:70ch; }
li { margin-bottom:6px; }
"""


def _pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def _build_report(spot_map, meta, best, grid, tuning, test, same_data,
                  single, smoothed, samples) -> str:
    lot = html.escape(config.LOT)
    test_days = sorted({frame.day for frame in test})
    tuning_days = sorted({frame.day for frame in tuning})
    overall = single.overall
    extra_ids = all_spot_ids(spot_map, labelled=False)
    parts = []

    parts.append("<h1>Parking occupancy prototype: accuracy report</h1>")
    parts.append(
        f"<p class='meta'>Camera {lot}, {len(all_spot_ids(spot_map, labelled=True))} labelled spots"
        + (f" (plus {len(extra_ids)} marked by hand, which have no labels)" if extra_ids else "")
        + ". "
        f"Detector: {html.escape(str(meta.get('model', config.MODEL)))} at "
        f"{meta.get('image_size', config.IMAGE_SIZE)} px. "
        f"Generated {datetime.now():%d %b %Y, %H:%M}.</p>")

    if config.LOT == "SYNTHETIC":
        parts.append("<div class='banner'><b>Synthetic test data.</b> These frames are computer-drawn "
                     "and the detections are simulated. This report only shows that the software "
                     "runs; it says nothing about real-world accuracy.</div>")
    if same_data:
        parts.append("<div class='banner'>There were fewer than 3 days of frames, so the settings were "
                     "tuned and tested on the same frames. Treat the accuracy as optimistic.</div>")

    parts.append("<div class='headline'>"
                 f"<div class='stat'><div class='n'>{_pct(overall.accuracy)}</div>"
                 "<div class='l'>of spot checks matched the human labels</div></div>"
                 f"<div class='stat'><div class='n'>{overall.total:,}</div>"
                 f"<div class='l'>spot checks, from {len(test):,} frames on {len(test_days)} days</div></div>"
                 f"<div class='stat'><div class='n'>{overall.false_alarm + overall.missed:,}</div>"
                 "<div class='l'>wrong answers in total</div></div>"
                 "</div>")
    parts.append(
        "<p>A spot check is one parking spot in one frame. The system looked at each frame on its "
        "own, decided occupied or free for every spot, and that answer was compared with the label "
        "a person gave the same spot in the dataset. "
        + ("" if same_data else
           f"The {len(test_days)} test days were kept apart from the {len(tuning_days)} days used "
           "to choose the settings.") + "</p>")

    parts.append("<h2>The four possible outcomes</h2>")
    parts.append("<div class='wrap'><table><tr><th>Outcome</th><th>Spot checks</th><th>Share</th></tr>"
                 + _row("Occupied, shown as occupied (correct)", overall.hit, overall.total)
                 + _row("Free, shown as free (correct)", overall.correct_free, overall.total)
                 + _row("Free, but shown as occupied (false alarm)", overall.false_alarm, overall.total)
                 + _row("Occupied, but shown as free (missed car)", overall.missed, overall.total)
                 + "</table></div>")
    parts.append(
        f"<p style='margin-top:12px'>When the system showed a spot as occupied it was right "
        f"{_pct(overall.precision)} of the time (precision). Of the spots that really were occupied "
        f"it caught {_pct(overall.recall)} (recall).</p>")

    if config.CONFIRM_FRAMES > 1:
        s = smoothed.overall
        parts.append("<h2>With smoothing switched on</h2>")
        parts.append(
            f"<p>The dashboard only changes a spot after {config.CONFIRM_FRAMES} frames in a row agree. "
            f"Measured that way, accuracy is <b>{_pct(s.accuracy)}</b> "
            f"({s.false_alarm:,} false alarms, {s.missed:,} missed cars). "
            "Smoothing removes one-frame mistakes but reacts late to real arrivals and departures. "
            "These frames are 5 minutes apart, so every real change costs a wrong answer or two here; "
            "with a live camera sampled every few seconds that delay shrinks to seconds.</p>")

    if len(single.by_weather) > 1:
        parts.append("<h2>By weather</h2><div class='wrap'><table>"
                     "<tr><th>Weather</th><th>Spot checks</th><th>Accuracy</th>"
                     "<th>False alarms</th><th>Missed cars</th></tr>")
        for weather in sorted(single.by_weather):
            c = single.by_weather[weather]
            parts.append(f"<tr><td>{html.escape(weather)}</td><td>{c.total:,}</td>"
                         f"<td>{_pct(c.accuracy)}</td><td>{c.false_alarm:,}</td><td>{c.missed:,}</td></tr>")
        parts.append("</table></div>")

    names = {spot["id"]: spot["name"] for spot in spot_map["spots"]}
    worst = sorted(single.by_spot.items(), key=lambda item: item[1].accuracy)[:8]
    if worst:
        parts.append("<h2>Spots the system finds hardest</h2>")
        parts.append("<p>Mistakes are rarely spread evenly. A few spots, usually ones that are far "
                     "from the camera or partly hidden, account for most of them.</p>")
        parts.append("<div class='wrap'><table><tr><th>Spot</th><th>Accuracy</th>"
                     "<th>False alarms</th><th>Missed cars</th></tr>")
        for spot_id, c in worst:
            width = max(2, int(c.accuracy * 120))
            parts.append(f"<tr><td>{html.escape(names.get(spot_id, str(spot_id)))}</td>"
                         f"<td><span class='bar' style='width:{width}px'></span>{_pct(c.accuracy)}</td>"
                         f"<td>{c.false_alarm:,}</td><td>{c.missed:,}</td></tr>")
        parts.append("</table></div>")

    if samples:
        parts.append("<h2>What it looks like</h2>")
        parts.append("<div class='key'><span style='--c:var(--free)'>shown as free</span>"
                     "<span style='--c:var(--occupied)'>shown as occupied</span>"
                     "<span style='--c:#ffd700'>yellow outline: disagrees with the label</span>"
                     "<span style='--c:#ffffff;'>white box: a detected vehicle</span></div>")
        for sample in samples:
            parts.append(f"<figure><img alt='{html.escape(sample['title'])}' src='{sample['image']}'>"
                         f"<figcaption><b>{html.escape(sample['title'])}.</b> "
                         f"{html.escape(sample['caption'])}</figcaption></figure>")

    if grid:
        parts.append("<h2>How the settings were chosen</h2>")
        parts.append(
            f"<p>Two settings decide how detected cars are matched to spots. Every combination below "
            f"was tried on the {len(tuning_days)} tuning days. The outlined cell scored highest and was "
            f"used for everything above: minimum confidence {best['min_conf']}, anchor height "
            f"{best['anchor_y']} (0.5 is the centre of a car's box, 1.0 its bottom edge).</p>")
        lookup = {(row["anchor_y"], row["min_conf"]): row["accuracy"] for row in grid}
        low = min(lookup.values())
        high = max(lookup.values())
        parts.append("<div class='wrap'><table class='grid'><tr><th>Anchor height &darr; / "
                     "Min. confidence &rarr;</th>"
                     + "".join(f"<th>{c:.2f}</th>" for c in MIN_CONFS) + "</tr>")
        for anchor_y in ANCHOR_YS:
            cells = []
            for min_conf in MIN_CONFS:
                value = lookup[(anchor_y, min_conf)]
                strength = 0 if high == low else (value - low) / (high - low)
                is_best = anchor_y == best["anchor_y"] and min_conf == best["min_conf"]
                cells.append(
                    f"<td class='{'best' if is_best else ''}' "
                    f"style='background:rgba(31,95,168,{0.04 + 0.30 * strength:.2f})'>"
                    f"{value * 100:.1f}</td>")
            parts.append(f"<tr><td>{anchor_y:.1f}</td>{''.join(cells)}</tr>")
        parts.append("</table></div>")

    parts.append("<h2>What this does and does not show</h2><ul>"
                 "<li>The detector was not trained on this data. It is a general-purpose pretrained "
                 "model used as it comes.</li>"
                 + _outline_note(spot_map)
                 + (f"<li>{len(extra_ids)} more spots were marked by hand because the dataset does "
                    "not label every bay the camera can see. They are tinted in the pictures above "
                    "and shown on the dashboard, but there are no labels to check them against, so "
                    "<b>none of the figures in this report include them</b>. Several are partly "
                    "hidden by trees and will be less reliable than the measured spots.</li>"
                    if extra_ids else "")
                 + ("" if config.LOT == "SYNTHETIC" else
                    "<li>The dataset is an outdoor car park photographed in daylight from a high "
                    "viewpoint. A basement has artificial light, lower cameras and pillars in the way, "
                    "so these numbers do not carry over directly. They show the approach works; the "
                    "real figure has to be measured on footage from the actual cameras.</li>")
                 + "</ul>")

    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Parking occupancy accuracy report: {lot}</title><style>{CSS}</style></head>"
            f"<body><main>{''.join(parts)}</main></body></html>")


def _outline_note(spot_map: dict) -> str:
    moves = [position["from"] for position in camera_positions(spot_map)[1:]]
    if not moves:
        return ("<li>The spot outlines are fixed, taken from one reference frame, exactly as they "
                "would be for an installed camera.</li>")
    dates = ", ".join(f"{when:%d %b %Y}" for when in moves)
    return (f"<li>The camera was moved {len(moves)} time(s) during the recording ({dates}). The "
            "outlines are fixed between moves and were taken again after each one, as you would "
            "redraw them for an installed camera that got knocked. Without that, every frame after "
            "a move is judged against outlines that no longer sit on the spots.</li>")


def _row(label: str, count: int, total: int) -> str:
    share = count / total if total else 0
    return f"<tr><td>{label}</td><td>{count:,}</td><td>{_pct(share)}</td></tr>"


if __name__ == "__main__":
    main()
