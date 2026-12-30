"""Before/after frame differencing, matched against the silhouette of each candidate move.

A moved piece changes pixels over its WHOLE body (not just its footprint), at the square it
left and the square it reached. That evidence survives even when the squares themselves are
partly hidden behind taller, nearer pieces, which is exactly the low-camera-angle problem.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess
import cv2
import numpy as np


@dataclass
class ChangeEvidence:
    mask: np.ndarray          # observed changed pixels (bool, at `scale`)
    shape: tuple              # (H, W) of the full-resolution frame
    scale: float
    roi_area: float

    @property
    def changed_fraction(self) -> float:
        return float(self.mask.sum()) / max(self.roi_area, 1.0)


def roi_mask(geom, shape, scale) -> np.ndarray:
    up = np.array([0.0, -geom.heights[6] * float(geom.sq_w.max()) * 0.9], np.float32)
    a1, h1, h8, a8 = geom.corners
    far_up = np.array([0.0, -geom.heights[6] * float(geom.sq_w[56:].mean())], np.float32)
    poly = np.array([a1, h1, h8 + far_up, a8 + far_up], np.float32) * scale
    m = np.zeros((int(shape[0] * scale), int(shape[1] * scale)), np.uint8)
    cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 1)
    return m


def observed_change(pre: np.ndarray, post: np.ndarray, geom, scale: float = 0.5) -> ChangeEvidence:
    def prep(im):
        small = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = prep(pre), prep(post)
    roi = roi_mask(geom, pre.shape[:2], scale) > 0
    d = b - a
    for ch in range(3):                                   # cancel a global lighting/exposure shift
        d[..., ch] -= np.median(d[..., ch][roi])
    mag = np.sqrt((d ** 2).sum(-1))
    noise = float(np.median(mag[roi]))
    thr = max(14.0, 4.0 * noise + 8.0)
    m = ((mag > thr) & roi).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return ChangeEvidence(m.astype(bool), pre.shape[:2], scale, float(roi.sum()))


def predicted_mask(board: chess.Board, move: chess.Move, geom, ev: ChangeEvidence) -> np.ndarray:
    m = np.zeros(ev.mask.shape, np.uint8)

    def add(sq, ptype):
        x0, y0, x1, y1 = [v * ev.scale for v in geom.silhouette(sq, ptype)]
        cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 1, -1)

    mover = board.piece_at(move.from_square)
    add(move.from_square, mover.piece_type)
    add(move.to_square, move.promotion or mover.piece_type)
    if board.is_en_passant(move):
        add(chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square)), chess.PAWN)
    elif board.is_capture(move):
        add(move.to_square, board.piece_at(move.to_square).piece_type)
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        add(chess.square(7 if kingside else 0, rank), chess.ROOK)
        add(chess.square(5 if kingside else 3, rank), chess.ROOK)
    return m.astype(bool)


def f1(obs: np.ndarray, pred: np.ndarray) -> float:
    inter = float(np.logical_and(obs, pred).sum())
    return 2.0 * inter / max(float(obs.sum() + pred.sum()), 1.0)
