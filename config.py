"""
All the settings for the prototype live here, so you never have to hunt
through the code to change something.

Every script imports this file. Change a value, save, and re-run the script.
"""

# ---------------------------------------------------------------------------
# 1. WHERE THE DATA IS
# ---------------------------------------------------------------------------

# Folder where you extracted PKLot.tar.gz. The code searches inside it for the
# camera folder named in LOT, so "data" is fine even though the real path is
# something like data/PKLot/PKLot/UFPR04.
DATASET_ROOT = "data"

# Which camera to use. PKLot has three fixed cameras:
#   "UFPR04" - roughly 30 spots, seen from the 4th floor (closest to a CCTV-style view)
#   "UFPR05" - roughly 40 spots, seen from the 5th floor of the same building
#   "PUCPR"  - roughly 100 spots, seen from the 10th floor (cars are very small)
# Step 1 prints the exact number of spots it finds.
# "SYNTHETIC" is the fake camera made by tools/make_synthetic_data.py, used
# only to check that your installation works.
LOT = "UFPR04"

# ---------------------------------------------------------------------------
# 2. THE VEHICLE DETECTOR (step 2)
# ---------------------------------------------------------------------------

# Pretrained model file. Ultralytics downloads it automatically the first time.
# The letter is the size: n (nano), s (small), m (medium), l (large), x.
# Bigger = more accurate but slower. "m" is a good balance on an NVIDIA GPU.
MODEL = "yolo26m.pt"

# The detector shrinks or enlarges each frame so its longer side is this many
# pixels. PKLot frames are 1280 wide, but we enlarge them to 1920 on purpose.
# A car in the far row is only about 50 pixels across, nose-on to the camera
# and half hidden by its neighbour. At 1280 the detector does find it, but
# scores it 0.05-0.3 while a near car scores 0.9, so no single MIN_CONF suits
# both and the far row gets shown as free. Enlarged 1.5x, the far cars are big
# enough to be scored properly. Measured on UFPR04's test days, cars found in
# the far row:   MIN_CONF 0.10: 92% at 1280, 99.8% at 1920
#                MIN_CONF 0.25: 53% at 1280, 99.3% at 1920
# 2560 was tried on a sample and gained nothing more for half the speed. A
# smaller number is faster but loses the far cars again.
# If you change this (or MODEL), delete output/<LOT>/detections.json and
# re-run step 2: saved boxes from the old setting are not comparable.
IMAGE_SIZE = 1920

# The detector attaches a confidence (0 to 1) to every box. In step 2 we keep
# everything above this very low bar and save it, so that step 3 can try
# different thresholds without running the slow detector again.
DETECT_CONF_FLOOR = 0.05

# Which of the detector's object types count as "a vehicle in a spot".
# These are the COCO class numbers: 2 = car, 3 = motorcycle, 5 = bus, 7 = truck.
# (Seen from above, the model sometimes calls a car a "truck", so keep 7.)
VEHICLE_CLASSES = [2, 3, 5, 7]

# None = use the GPU if there is one, otherwise the CPU.
# You can force it with "cpu" or 0 (first GPU).
DEVICE = None

# ---------------------------------------------------------------------------
# 3. MATCHING CARS TO SPOTS
# ---------------------------------------------------------------------------
# These two are only starting values. Step 3 tests many combinations, keeps the
# best one in output/<LOT>/tuned_params.json, and the dashboard uses that file
# if it exists.

# Ignore boxes the detector is less sure about than this.
MIN_CONF = 0.25

# Which point of a car's box decides the spot it is in. 0.0 = top edge of the
# box, 0.5 = centre, 1.0 = bottom edge (where the tyres meet the floor).
#   * PKLot cameras look down from high up, so the centre works well.
#   * Your basement cameras are low, so there you will want something close
#     to 1.0, because the top of a car's box spills over the next spot.
ANCHOR_Y = 0.5

# ---------------------------------------------------------------------------
# 4. SMOOTHING
# ---------------------------------------------------------------------------

# A spot only changes state after this many frames in a row agree. It stops
# the dashboard flickering when one frame is wrong (glare, a person walking
# past). 1 = no smoothing.
# Note: PKLot frames are 5 minutes apart, so 2 here means a 10 minute delay.
# With a live camera sampled every 5 seconds you would use something like 3-6.
CONFIRM_FRAMES = 2

# ---------------------------------------------------------------------------
# 5. DASHBOARD
# ---------------------------------------------------------------------------

# Seconds between frames when replaying the dataset as if it were live.
REPLAY_SECONDS = 1.5

# Address of the dashboard: http://127.0.0.1:8000
HOST = "127.0.0.1"
PORT = 8000
