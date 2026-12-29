# Parking occupancy prototype

Shows, on a public dataset, that a fixed camera plus a pretrained vehicle
detector can tell which parking spots are occupied, and displays the result on
a live dashboard.

It uses **PKLot**: about 12,000 photos from three fixed cameras over a
university car park, one photo every 5 minutes, each with hand-made labels
saying which spots were occupied. The prototype treats the photos as if they
were CCTV frames and uses the labels only to check its own answers.

## How it fits together

```
camera frame ──> vehicle detector ──> match cars to spots ──> smoothing ──> dashboard
 (PKLot photo)    (pretrained YOLO)    (spot outlines)       (no flicker)   (web page)
```

| Step | Script | What it does | Why it exists |
|---|---|---|---|
| 1 | `step1_make_spot_map.py` | Saves each spot's outline to `spots.json` | The detector only knows where cars are in the picture. The outlines turn a position into a spot name. |
| 2 | `step2_run_detector.py` | Runs the detector on every frame and saves the boxes | It is the only slow step, so its output is saved once and reused. |
| 3 | `step3_evaluate.py` | Compares the system's answers with the labels and writes `report.html` | Gives you a measured accuracy figure to show, not an impression. |
| 4 | `step4_run_dashboard.py` | Replays the frames as if live and serves the dashboard | The part people will look at, built the way the real system would be. |

The code you will want to read is in `parking/`. Each file is short and starts
with an explanation:

- `dataset.py` reads PKLot's folders and XML label files
- `spots.py` builds the spot map and the "paint by numbers" lookup image
- `detector.py` wraps the YOLO model
- `matching.py` decides which spot each detected car is in
- `smoothing.py` stops the display flickering
- `evaluate.py` counts right and wrong answers

Every setting is in `config.py`, with a comment on what it does.
`extra_spots/` holds hand-marked outlines for bays the dataset does not
label (see "Bays the dataset does not label" below).

---

## Setup (Windows PC with an NVIDIA GPU)

Commands are for PowerShell, run inside this folder.

**1. Python.** Install Python 3.10, 3.11 or 3.12 from python.org if you do not
have it. Then create a private environment for this project, so its packages
do not clash with anything else on your PC:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

(Activate it again each time you open a new terminal. On Linux or Mac:
`source .venv/bin/activate`.)

**2. PyTorch with GPU support.** PyTorch is the library the detector runs on.
A plain `pip install` on Windows usually gives you the CPU-only version, so
install the GPU version first. Go to https://pytorch.org/get-started/locally/,
choose Stable / Windows / Pip / Python / the newest CUDA option, and run the
command it shows. Then check the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

It should print `True`. If it prints `False`, see Troubleshooting.

**3. The rest.**

```powershell
pip install -r requirements.txt
```

This installs Ultralytics (the YOLO detector), OpenCV (reading and drawing on
images) and Flask (the small web server for the dashboard).

## Check the installation with fake data (2 minutes, optional)

Before downloading 4.6 GB, you can check that everything except the detector
runs. This draws a fake car park and fakes the detector's output:

```powershell
python tools/make_synthetic_data.py
python step1_make_spot_map.py --lot SYNTHETIC
python step3_evaluate.py --lot SYNTHETIC
python step4_run_dashboard.py --lot SYNTHETIC
```

Open http://127.0.0.1:8000. You should see something like
`docs/dashboard_preview.png`. Stop the server with Ctrl+C. The numbers from
this run mean nothing; do not show them to anyone as results.

## Get the dataset

Download `PKLot.tar.gz` (about 4.6 GB) from the Federal University of Paraná:

    http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz

Put it in this folder and extract it into `data`:

```powershell
mkdir data
tar -xzf PKLot.tar.gz -C data
```

You should end up with a folder such as `data\PKLot\PKLot\UFPR04\Sunny\...`
containing `.jpg` and `.xml` files side by side. The exact nesting does not
matter; the code searches inside `data` for the camera folder.

Use this original archive. Copies on Roboflow and some on Kaggle have been
resized, shuffled and converted to another label format, and will not work
here because the time order and the per-spot XML files are gone.

## Run it on the real data

```powershell
python step1_make_spot_map.py
```
Open `output\UFPR04\spots_preview.jpg`. This is everything the system knows
about the camera's view: one named outline per spot. The UFPR04 camera was
moved twice during the recording, so step 1 also writes `spots_preview_2.jpg`
and `spots_preview_3.jpg`, one per camera position (see "When the camera
moves" below).

```powershell
python step2_run_detector.py --limit 200
```
A quick first try on 200 frames. The first run downloads the model file. Open
`output\UFPR04\detections_preview.jpg` to see the raw boxes the detector drew:
each has a confidence score, and the yellow dot is the anchor point used to
decide the spot. If that looks sensible, run it on everything (a few minutes
on a GPU; it continues from where it stopped):

```powershell
python step2_run_detector.py
python step3_evaluate.py
```
Step 3 prints the accuracy and writes `output\UFPR04\report.html`. Open it in
a browser. This is the document to show people.

```powershell
python step4_run_dashboard.py
```
Open http://127.0.0.1:8000. Tick "Mark spots that differ from the dataset's
label" to see, live, exactly where the system is wrong.

---

## The ideas worth understanding

**Why outlines and not reading the pillar labels.** The camera never moves, so
a spot is always the same patch of pixels. Marking that patch once by hand is
simpler and far more reliable than getting software to read painted labels.

**When the camera moves.** "Marked once" holds only while the camera stays
exactly where it is. PKLot's UFPR04 camera was re-aimed on 28 December 2012
and again on 15 January 2013, shifting every spot by up to 100 pixels, which
is more than a whole spot. With the first day's outlines, the system looks
for each car on the patch of floor its spot used to occupy: cars look as if
they are parked too far into the bay, past the outline, and their spots are
shown as free. On the days after the second move this cost more than half of
all parked cars. So `spots.json` can hold one set of outlines per camera
position: `spots` for the first, and a `moves` list giving each later set and
the moment it starts to apply (`parking/spots.py`). Every frame is matched
against the outlines that were right when it was taken. Step 1 finds the
moves by noticing that the dataset's outlines jump.

**Bays the dataset does not label.** PKLot labels 28 bays for the UFPR04
camera, but the camera sees more: a row under the trees on the right, bays
behind and under the trees on the left, and the next bay along at the end of
three rows. A map copied from the dataset knows nothing about them, so cars
parked there were ignored. `extra_spots/UFPR04.json` holds outlines for 19 of
those bays, marked by hand on one still frame, which is exactly how you will
make the whole map for your own cameras. Step 1 adds them to the spot map.
For the other camera positions it lines the pictures up with each other
(matching kerbs, drain covers and painted lines that do not move) and works
out where each hand-marked bay ended up; a bay that slid out of the picture
is dropped for that position. Two things to keep in mind:

- There are no labels for these bays, so they are shown on the dashboard but
  **not counted in any accuracy figure**. Every number in the report is
  still about the 28 labelled spots only.
- Several are partly hidden by branches. A car that is mostly covered is
  sometimes missed, so expect these bays to be less reliable than the
  measured ones. A bay the camera cannot see at all (the middle of the tree
  canopy) is not in the map.

To add or move a bay, edit the corner points in that file and run step 1
again; `spots_preview.jpg` shows the result.

**Far cars and the image size.** A car in the far row is about 50 pixels
wide, seen nose-on, and half hidden by the car beside it. The detector does
find it, but with a confidence of 0.05 to 0.3, where a near car gets 0.9. One
confidence bar cannot suit both, so the far row was being shown as free.
`IMAGE_SIZE = 1920` enlarges each frame 1.5 times before detection, which
makes the far cars big enough to be scored properly. With a confidence bar of
0.25, the share of far-row cars found on the test days went from 53% to
99.3%. It is slower: in a short test on a laptop RTX 3050 Ti, 8 frames a
second instead of 13.

**The anchor point.** A detected car is a box. To decide which spot it is in,
we take one point of the box and see which outline it falls inside
(`matching.py`). For PKLot's high cameras the centre of the box works. For
low cameras, like in a basement, the top of a car's box overlaps the spot
behind it, so the point should be near the bottom, where the tyres are. This
is the `ANCHOR_Y` setting, and it is the main thing you will re-tune for your
own cameras.

**Confidence threshold.** The detector gives each box a score from 0 to 1. Set
the bar too low and shadows become cars (false alarms). Too high and real
cars are dropped (missed cars). `MIN_CONF` is that bar.

**Tuning and testing on different days.** Step 3 picks `ANCHOR_Y` and
`MIN_CONF` by trying 64 combinations on every third day, then reports
accuracy only on the other days. If it reported accuracy on the same frames
it tuned on, the figure would be flattering and people would be right not to
trust it.

**Smoothing.** A spot's state changes only after `CONFIRM_FRAMES` frames in a
row agree (`smoothing.py`). The report shows accuracy with and without it.
On PKLot it may score slightly lower with smoothing, because frames are 5
minutes apart and every real arrival is shown one frame late. On a live
camera sampled every few seconds that delay is a few seconds and smoothing is
a clear gain.

**Saved detections.** Step 2 keeps every box above a very low confidence
(0.05). That is deliberate: step 3 can then try any threshold without running
the detector again.

## What has and has not been tested

Tested: reading the PKLot folder and XML format, the spot map, matching,
smoothing, the accuracy maths, the report, and the dashboard and its server,
all run end to end on the synthetic data; plus 28 unit tests
(`python -m pytest tests`).

Also run on the real thing: the full pipeline on PKLot's UFPR04 camera
(3,791 frames, 28 spots) with `yolo26m.pt`. Measured on the 20 test days,
74,727 spot checks, each frame judged on its own:

| | Accuracy | False alarms | Missed cars |
|---|---|---|---|
| First day's outlines for every day, 1280 px (the original setup, as tuned then) | 92.4% | 477 | 5,177 |
| Outlines per camera position, 1280 px | 99.88% | 10 | 80 |
| Outlines per camera position, 1920 px (current) | 99.95% | 14 | 22 |

The two lower rows use a confidence bar of 0.05. That is where the 1280 px
row needs it: at 0.25 it drops to 95.1%, while 1920 px stays at 99.9%.

Not measured: the 19 hand-marked bays in `extra_spots/UFPR04.json`. The
dataset has no labels for them, so they were only checked by eye on a few
frames. Adding them did not change the figures above.

Not tested: the other two cameras (UFPR05, PUCPR), and anything indoors.
Step 3 will give you the figure for whichever camera you point it at.

## If the accuracy is not good enough

Look at the report first: which outcome dominates (false alarms or missed
cars), and which spots are worst.

1. Open `detections_preview.jpg`. If cars have no box at all, the detector is
   the problem: try `MODEL = "yolo26l.pt"` in `config.py`, delete
   `output\UFPR04\detections.json`, and re-run steps 2 and 3.
2. If cars are found but put in the wrong spot, look at the tuning table at
   the bottom of the report to see how sensitive the result is to the anchor
   height.
3. If a general-purpose detector tops out below what you need, the standard
   next step is a small classifier that looks at each spot's crop and answers
   occupied or free, trained on the dataset's labels. It replaces
   `matching.py`'s decision and leaves everything else as it is.

## Moving to your own cameras later

Only two things change; the rest of the code stays.

1. **The spot map.** Take a still frame from each camera, mark the corners of
   each spot, and write a `spots.json` in the same format, with the pillar
   label (H3, ...) as each spot's `name`. If a camera is later knocked or
   re-aimed, mark the corners again on a new still frame and add them as an
   entry in `moves` with the time of the move. Do not overwrite the old
   outlines: frames recorded before the move still need them. A sudden drop
   in occupied spots across a whole camera is the usual sign that it moved.
2. **Where frames come from.** In `step4_run_dashboard.py`, the `Replay`
   class takes the next file from a list. Replace that with grabbing a frame
   from the camera stream every few seconds.

There will be no labels then, so the dashboard's "matched the labels" line
disappears on its own. To measure accuracy on your cameras, label a few
hundred frames by hand and run them through step 3.

## Troubleshooting

**GPU not used** (`torch.cuda.is_available()` is `False`, or step 2 says it
is running on the CPU). The CPU-only PyTorch got installed. Run
`pip uninstall torch torchvision`, then install again with the command from
the PyTorch site, choosing a CUDA option. Also update your NVIDIA driver.

**"Could not find a 'UFPR04' folder"**. `DATASET_ROOT` in `config.py` does not
contain the extracted dataset. Point it at the folder you extracted into.

**"The saved detections were made with different settings"**. You changed
`MODEL`, `IMAGE_SIZE` or `DETECT_CONF_FLOOR` after step 2 had already saved
its boxes. Delete `output\UFPR04\detections.json` and run step 2 again, then
step 3.

**Cars are plainly in their spots but shown as free, across the whole
picture**. The outlines no longer sit on the spots: the camera was moved.
Open the `spots_preview` images, and see "When the camera moves" above.

**PowerShell refuses to activate the environment**. Run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

**The dashboard page is blank or says it lost contact**. The server stopped.
Look at the terminal where `step4_run_dashboard.py` was running for the error.

**Port 8000 is in use**. Change `PORT` in `config.py`.

## Dataset credit

Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A.,
"PKLot: A robust dataset for parking lot classification", Expert Systems with
Applications, 42(11), 2015. Licensed CC BY 4.0. Cite it if you publish or
present results.
