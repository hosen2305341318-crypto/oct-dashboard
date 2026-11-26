"""Pre-check: is the uploaded image plausibly an OCT B-scan?

Runs BEFORE the model, so non-OCT images never reach prediction.
Uses only numpy + PIL (no TensorFlow), so it is fast and easy to test.

An OCT B-scan (like the 8 classes this model was trained on) is:
  * grayscale (no colour),
  * mostly dark, with a bright retina band,
  * made of horizontal layers -> row-averaged brightness has a clear peak.
Photos, screenshots, charts, documents, colour fundus images and noise fail
at least one of these checks.
"""
import numpy as np
from PIL import Image

# ---- thresholds (calibrated on real OCT samples vs. non-OCT images) --------
MIN_SIDE = 64          # px, smaller than this is unusable
MAX_CHROMA = 15.0      # mean (max(R,G,B)-min(R,G,B)); OCT scans are ~0
MAX_COLOR_FRAC = 0.10  # fraction of clearly coloured pixels
MAX_MEAN_BRIGHT = 150  # OCT scans have dark backgrounds (mean gray ~25-90)
MIN_STD = 10.0         # blank / flat images
MIN_ROW_PEAK = 1.5     # brightest horizontal band vs. median row brightness
MIN_ROW_STD = 0.35     # row-profile variation relative to overall contrast


def check_oct_image(image: Image.Image):
    """Returns (is_ok, reasons). `reasons` lists plain-English problems found."""
    reasons = []
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]

    if min(h, w) < MIN_SIDE:
        return False, [f"The image is too small ({w}x{h} px)."]

    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    if chroma.mean() > MAX_CHROMA or (chroma > 40).mean() > MAX_COLOR_FRAC:
        reasons.append("The image is a colour picture. OCT scans are grayscale.")

    gray = np.asarray(image.convert("L").resize((256, 256)), dtype=np.float32)
    if gray.std() < MIN_STD:
        reasons.append("The image is blank or has almost no contrast.")
    else:
        if gray.mean() > MAX_MEAN_BRIGHT:
            reasons.append("The image is too bright (looks like a document, chart or photo). "
                           "OCT scans have a dark background.")
        rows = np.convolve(gray.mean(axis=1), np.ones(9) / 9, mode="same")
        peak = rows.max() / (np.median(rows) + 1e-6)
        row_std = rows.std() / (gray.std() + 1e-6)
        if peak < MIN_ROW_PEAK or row_std < MIN_ROW_STD:
            reasons.append("No horizontal retinal layer structure was found.")

    return len(reasons) == 0, reasons
