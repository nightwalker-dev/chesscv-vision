"""Per-square feature extraction (BGR frame -> (64, D) feature matrix)."""
from __future__ import annotations

import cv2
import numpy as np

FEATURE_NAMES = ["L_lo", "a_lo", "b_lo", "L_up", "a_up", "b_up", "tex"]
D = len(FEATURE_NAMES)


def square_features(img_bgr: np.ndarray, geom) -> np.ndarray:
    """Median Lab colour of the lower/upper half of each square's core (sampled in the
    ORIGINAL image so that piece bodies are not smeared by rectification), plus texture.
    Brightness gain compensation is applied by the caller (VisionSession)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    out = np.zeros((64, D), np.float32)
    for s in range(64):
        poly = geom.core_poly[s]
        x0 = int(max(np.floor(poly[:, 0].min()) - 1, 0)); x1 = int(min(np.ceil(poly[:, 0].max()) + 2, w))
        y0 = int(max(np.floor(poly[:, 1].min()) - 1, 0)); y1 = int(min(np.ceil(poly[:, 1].max()) + 2, h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
        ys, xs = np.nonzero(mask)
        if len(ys) < 4:
            continue
        px = lab[y0:y1, x0:x1][ys, xs]
        cy = geom.center[s, 1] - y0
        lo = ys >= cy
        up = ~lo
        lo_px = px[lo] if lo.sum() >= 3 else px
        up_px = px[up] if up.sum() >= 3 else px
        out[s, 0:3] = np.median(lo_px, axis=0)
        out[s, 3:6] = np.median(up_px, axis=0)
        out[s, 6] = px[:, 0].std()
    return out
