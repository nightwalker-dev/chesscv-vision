"""Move inference: which LEGAL move best explains what the camera sees?

Why this beats reading the whole board every frame
--------------------------------------------------
* Piece TYPES are never read from pixels. They come from the game state, so overlapping
  or look-alike pieces (bishop vs pawn from a low angle) cannot confuse the system.
* The camera only has to answer "which squares are empty / white / black?", and squares
  that a taller, nearer piece hides are automatically down-weighted (occlusion model).
* Only legal moves are candidates, so most vision mistakes are impossible by construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from .change import ChangeEvidence, f1, predicted_mask
from .model import BLACK, EMPTY, WHITE


def state_array(board: chess.Board) -> np.ndarray:
    st = np.zeros(64, np.int64)
    for s, p in board.piece_map().items():
        st[s] = WHITE if p.color else BLACK
    return st


def piece_dict(board: chess.Board) -> dict:
    return {s: p.piece_type for s, p in board.piece_map().items()}


@dataclass
class MoveResult:
    status: str                              # "move" | "none" | "uncertain"
    move: chess.Move | None = None
    margin: float = 0.0
    ranking: list = field(default_factory=list)      # [(move or None, score)], best first
    suspects: list = field(default_factory=list)     # squares that look wrong, for the UI
    needs_promotion: bool = False                    # pawn reached the last rank: ask which piece

    def describe(self, board: chess.Board) -> str:
        if self.status == "move" and self.needs_promotion:
            return "Promotion detected: which piece did you choose?"
        if self.status == "move":
            return f"Detected {board.san(self.move)} (confidence margin {self.margin:.1f})"
        if self.status == "none":
            return "No change on the board yet"
        names = ", ".join(chess.square_name(s) for s, *_ in self.suspects[:4]) or "unclear"
        return f"Not sure what happened (check: {names}). Re-take or fix the board."


class MoveInferer:
    def __init__(self, geom, accept_margin: float = 4.0, clip: float = 6.0, change_weight: float = 8.0,
                 no_change_fraction: float = 0.002):
        self.geom = geom
        self.accept_margin = accept_margin
        self.clip = clip                     # one contaminated square can never dominate
        self.change_weight = change_weight   # nats given to a perfect silhouette match
        self.no_change_fraction = no_change_fraction

    def infer(self, board: chess.Board, logpost: np.ndarray, vis: np.ndarray | None = None,
              change: ChangeEvidence | None = None) -> MoveResult:
        """logpost: (64,3) tempered log-posterior of {empty,white,black} per square."""
        if vis is None:
            vis = self.geom.visibility(piece_dict(board))
        lp = np.maximum(logpost, -self.clip)
        idx = np.arange(64)
        hyps = [(None, state_array(board))]
        for mv in board.legal_moves:
            if mv.promotion not in (None, chess.QUEEN):
                continue                     # R/B/N promotions look identical to a queen on the board
            b2 = board.copy(stack=False)
            b2.push(mv)
            hyps.append((mv, state_array(b2)))
        scores = [float(np.sum(vis * lp[idx, st])) for _, st in hyps]
        if change is not None:                                  # second, occlusion-proof evidence
            for i, (mv, _) in enumerate(hyps):
                if mv is None:
                    scores[i] += self.change_weight if change.changed_fraction < self.no_change_fraction else 0.0
                else:
                    scores[i] += self.change_weight * f1(change.mask, predicted_mask(board, mv, self.geom, change))
        order = np.argsort(scores)[::-1]
        ranking = [(hyps[i][0], scores[i]) for i in order]
        margin = scores[order[0]] - scores[order[1]] if len(order) > 1 else 99.0
        best_move = ranking[0][0]
        suspects = self._suspects(board, logpost, vis)
        if best_move is None:
            return MoveResult("none", None, margin, ranking, suspects)
        status = "move" if margin >= self.accept_margin else "uncertain"
        res = MoveResult(status, best_move if status == "move" else None, margin, ranking, suspects)
        res.needs_promotion = bool(status == "move" and best_move.promotion)
        return res

    def check_expected(self, board: chess.Board, move: chess.Move, logpost, vis=None, change=None) -> MoveResult:
        """Did the human copy the engine's move onto the physical board correctly?"""
        res = self.infer(board, logpost, vis, change)
        if res.status == "move" and res.move != move:
            res.status = "wrong_move"
        return res

    @staticmethod
    def _suspects(board, logpost, vis):
        st = state_array(board)
        out = []
        for s in range(64):
            obs = int(np.argmax(logpost[s]))
            conf = float(np.exp(logpost[s, obs]))
            if obs != st[s] and vis[s] > 0.5 and conf > 0.6:
                out.append((s, int(st[s]), obs, conf))
        return sorted(out, key=lambda t: -t[3])
