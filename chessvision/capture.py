"""Camera helpers: exposure lock, motion/hand gating, multi-frame median."""
from __future__ import annotations

import time

import cv2
import numpy as np

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


class StillSource:
    """Lets every script run on a saved image instead of a camera (testing / demos)."""
    def __init__(self, path): self.img = cv2.imread(path); assert self.img is not None, path
    def read(self): return True, self.img.copy()
    def release(self): pass
    def set(self, *_): return False
    def get(self, *_): return 0.0


def open_source(source=0, width=1280, height=720, lock_exposure=True):
    if isinstance(source, str) and source.lower().endswith(IMAGE_EXT):
        return StillSource(source)
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if lock_exposure:                                    # best effort: drivers differ
        for _ in range(10): cap.read()                   # let auto-exposure settle first
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)           # V4L2 manual (DirectShow uses 0.25)
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        cap.set(cv2.CAP_PROP_EXPOSURE, cap.get(cv2.CAP_PROP_EXPOSURE))
    return cap


def _gray_roi(frame, box):
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.resize(g, None, fx=0.25, fy=0.25), (5, 5), 0).astype(np.float32)


def grab_settled(cap, geom, still_frames: int = 6, motion_thresh: float = 1.8,
                 median_frames: int = 5, timeout: float = 10.0):
    """Wait until nothing moves over the board (hand gone, shadows settled), then return the
    per-pixel MEDIAN of a few frames (kills sensor noise and flicker). None on timeout."""
    ok, f = cap.read()
    if not ok: return None
    h, w = f.shape[:2]
    pts = np.vstack([geom.corners, geom.corners + [0, -2.0 * geom.sq_w.mean()]])
    box = (int(max(pts[:, 0].min(), 0)), int(max(pts[:, 1].min(), 0)),
           int(min(pts[:, 0].max(), w)), int(min(pts[:, 1].max(), h)))
    prev, still, t0 = _gray_roi(f, box), 0, time.time()
    while time.time() - t0 < timeout:
        ok, f = cap.read()
        if not ok: return None
        cur = _gray_roi(f, box)
        still = still + 1 if float(np.abs(cur - prev).mean()) < motion_thresh else 0
        prev = cur
        if still >= still_frames:
            frames = [f]
            for _ in range(median_frames - 1):
                ok, g = cap.read()
                if ok: frames.append(g)
            return np.median(np.stack(frames), axis=0).astype(np.uint8)
    return None
