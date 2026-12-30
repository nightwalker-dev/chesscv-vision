"""Board geometry: homography, per-square sampling regions, and an occlusion model.

Coordinates
-----------
Board plane: x = file (0..8, a..h), y = rank (0..8, 1..8). The calibration corners are
the OUTER corners of the 8x8 playing grid, clicked in this order:
    a1, h1, h8, a8
(a1 is the DARK corner square on White's left-hand side. Printed labels on your board
are ignored on purpose: many boards print them for the opposite player.)
Square index follows python-chess: a1 = 0, b1 = 1, ... h8 = 63.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np

# Apparent piece height in units of the square's on-screen width. Tune with
# scripts/diagnose.py (it draws the silhouettes). Index = python-chess piece type.
DEFAULT_HEIGHTS = {1: 1.00, 2: 1.35, 3: 1.50, 4: 1.25, 5: 1.75, 6: 1.90}


@dataclass
class BoardGeometry:
    corners: np.ndarray                      # (4,2) image px: a1, h1, h8, a8
    heights: dict = field(default_factory=lambda: dict(DEFAULT_HEIGHTS))
    core: float = 0.30                       # half-size (in squares) of the sampled core
    H: np.ndarray = None                     # board -> image homography

    def __post_init__(self):
        self.corners = np.asarray(self.corners, np.float32).reshape(4, 2)
        dst = self.corners
        src = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
        self.H = cv2.getPerspectiveTransform(src, dst)
        self._build()

    # ------------------------------------------------------------------ build
    def project(self, pts) -> np.ndarray:
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def _build(self):
        self.center = np.zeros((64, 2), np.float32)
        self.quad = np.zeros((64, 4, 2), np.float32)
        self.core_poly = np.zeros((64, 4, 2), np.float32)
        self.sq_w = np.zeros(64, np.float32)
        self.sq_h = np.zeros(64, np.float32)
        c = self.core
        for s in range(64):
            f, r = s % 8, s // 8
            self.center[s] = self.project([[f + .5, r + .5]])[0]
            q = self.project([[f, r], [f + 1, r], [f + 1, r + 1], [f, r + 1]])
            self.quad[s] = q
            self.core_poly[s] = self.project([[f + .5 - c, r + .5 - c], [f + .5 + c, r + .5 - c],
                                              [f + .5 + c, r + .5 + c], [f + .5 - c, r + .5 + c]])
            self.sq_w[s] = np.linalg.norm(self.project([[f, r + .5]])[0] - self.project([[f + 1, r + .5]])[0])
            self.sq_h[s] = abs(q[:, 1].max() - q[:, 1].min())
        self.core_bbox = np.zeros((64, 4), np.float32)
        for s in range(64):
            p = self.core_poly[s]
            self.core_bbox[s] = [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
        self.occl = self._build_occlusion()

    # ------------------------------------------------------------ occlusion
    def silhouette(self, s: int, piece_type: int):
        """Image-space rectangle covered by a piece of `piece_type` standing on square s."""
        cx, cy = self.center[s]
        w = 0.36 * self.sq_w[s]
        h = self.heights[piece_type] * self.sq_w[s]
        return cx - w, cy - h, cx + w, cy + 0.15 * self.sq_h[s]

    def _build_occlusion(self) -> np.ndarray:
        """occl[q, s, t] = fraction of square s's core region hidden by a piece of type t on q.

        Only pieces NEARER to the camera (lower in the image) can hide a square.
        """
        occl = np.zeros((64, 64, 7), np.float32)
        bb = self.core_bbox
        area = np.maximum((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]), 1e-3)
        for q in range(64):
            for t in range(1, 7):
                x0, y0, x1, y1 = self.silhouette(q, t)
                ix = np.clip(np.minimum(x1, bb[:, 2]) - np.maximum(x0, bb[:, 0]), 0, None)
                iy = np.clip(np.minimum(y1, bb[:, 3]) - np.maximum(y0, bb[:, 1]), 0, None)
                frac = ix * iy / area
                nearer = self.center[q, 1] > self.center[:, 1] + 0.3 * self.sq_h
                frac = np.where(nearer, frac, 0.0)
                frac[q] = 0.0
                occl[q, :, t] = frac
        return occl

    def visibility(self, pieces: dict) -> np.ndarray:
        """pieces: {square: piece_type}. Returns (64,) visibility in [0,1]."""
        cover = np.zeros(64, np.float32)
        for q, t in pieces.items():
            cover += self.occl[q, :, t]
        return np.clip(1.0 - cover, 0.0, 1.0)

    # ----------------------------------------------------------------- misc
    def to_json(self) -> str:
        return json.dumps({"corners": self.corners.tolist(), "heights": self.heights, "core": self.core})

    @classmethod
    def from_json(cls, text: str) -> "BoardGeometry":
        d = json.loads(text)
        return cls(np.array(d["corners"], np.float32),
                   {int(k): v for k, v in d.get("heights", DEFAULT_HEIGHTS).items()},
                   d.get("core", 0.30))

    def draw(self, img, labels=None, colors=None, silhouettes: dict | None = None):
        out = img.copy()
        names = [f"{'abcdefgh'[s % 8]}{s // 8 + 1}" for s in range(64)]
        for s in range(64):
            cv2.polylines(out, [self.quad[s].astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
            col = (0, 200, 0) if colors is None else colors[s]
            cv2.polylines(out, [self.core_poly[s].astype(np.int32)], True, col, 1, cv2.LINE_AA)
            txt = names[s] if labels is None else f"{names[s]}{labels[s]}"
            cx, cy = self.center[s]
            cv2.putText(out, txt, (int(cx - 14), int(cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 0, 255), 1, cv2.LINE_AA)
        if silhouettes:
            for s, t in silhouettes.items():
                x0, y0, x1, y1 = self.silhouette(s, t)
                cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (255, 128, 0), 1)
        return out
