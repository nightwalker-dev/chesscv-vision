"""High-level API: this is the object your game loop / FastAPI backend talks to."""
from __future__ import annotations

import chess
import numpy as np

from .change import observed_change
from .features import square_features
from .geometry import BoardGeometry
from .inference import MoveInferer, MoveResult, piece_dict, state_array
from .model import SquareModel

BRIGHTNESS_COLS = [0, 3, 6]          # L_lo, L_up, texture scale with brightness


class VisionSession:
    def __init__(self, geom: BoardGeometry, model: SquareModel | None = None,
                 inferer: MoveInferer | None = None):
        self.geom = geom
        self.model = model or SquareModel()
        self.inferer = inferer or MoveInferer(geom)
        self.prev_frame: np.ndarray | None = None

    # ------------------------------------------------------------------ setup
    def bootstrap(self, frame: np.ndarray, board: chess.Board | None = None) -> list:
        """Learn this board, these pieces and this lighting from a frame of a KNOWN position
        (default: the standard starting position). Returns squares that look inconsistent,
        i.e. 'is the board really set up like that?'"""
        board = board or chess.Board()
        X = square_features(frame, self.geom)
        self.model.fit(X, state_array(board), self.geom.visibility(piece_dict(board)))
        self.prev_frame = frame.copy()
        lp, _, _ = self.observe(frame, board)
        return MoveInferer._suspects(board, lp, self.geom.visibility(piece_dict(board)))

    # ---------------------------------------------------------------- observe
    def observe(self, frame: np.ndarray, board: chess.Board):
        X = square_features(frame, self.geom)
        gain = self.model.estimate_gain(X, state_array(board))
        X[:, BRIGHTNESS_COLS] /= gain                   # cancel global brightness change
        return SquareModel.log_posterior(self.model.loglik(X)), gain, X

    # ------------------------------------------------------------------ infer
    def infer(self, frame: np.ndarray, board: chess.Board, expected: chess.Move | None = None) -> MoveResult:
        lp, _, _ = self.observe(frame, board)
        vis = self.geom.visibility(piece_dict(board))
        change = observed_change(self.prev_frame, frame, self.geom) if self.prev_frame is not None else None
        if expected is not None:
            return self.inferer.check_expected(board, expected, lp, vis, change)
        return self.inferer.infer(board, lp, vis, change)

    def confirm(self, frame: np.ndarray, board_after: chess.Board, rate: float = 0.15):
        """Call after a move is verified (and pushed on `board_after`): adapts to lighting drift."""
        _, _, X = self.observe(frame, board_after)
        self.model.update(X, state_array(board_after), self.geom.visibility(piece_dict(board_after)), rate)
        self.prev_frame = frame.copy()
