"""Simulated-camera test of the move-inference logic (no camera, no image needed).

Every ply of many random games is 'observed' through a noisy fake classifier: Gaussian
noise on all squares, plus ~6% of squares flipped to a confidently WRONG label (hands,
glare, shadows, a tall piece hiding its neighbour). The right legal move must still win.
"""
import random
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import chess
import numpy as np

from chessvision.geometry import BoardGeometry
from chessvision.inference import MoveInferer, state_array, piece_dict
from chessvision.model import SquareModel
from chessvision.change import ChangeEvidence, predicted_mask
import cv2

CORNERS = [(338, 836), (1125, 885), (1030, 420), (550, 428)]   # the author's real camera angle


def fake_observation(board_after, rng, flip=0.06, sigma=1.0):
    """Posterior-scale fake classifier. Real frames show a true-vs-best-other log-gap of ~1-6
    (median ~3.4 after tempering, measured leave-one-out on the author's webcam frame)."""
    truth = state_array(board_after)
    z = rng.normal(0, sigma, (64, 3))
    z[np.arange(64), truth] += rng.uniform(1.0, 6.0, 64)
    for s in range(64):
        if rng.random() < flip:                     # confidently WRONG square (hand, glare, shadow)
            wrong = rng.choice([c for c in range(3) if c != truth[s]])
            z[s, wrong] += rng.uniform(2.0, 6.0)
    return SquareModel.log_posterior(z, temperature=1.0)


FRAME = (936, 1654)


def fake_change(board, move, geom, rng, blobs=2):
    """Observed pixel-change mask = true move silhouette, shifted/blurred, plus hand/shadow blobs."""
    ev = ChangeEvidence(np.zeros((FRAME[0] // 2, FRAME[1] // 2), bool), FRAME, 0.5, float(FRAME[0] * FRAME[1] / 8))
    m = predicted_mask(board, move, geom, ev).astype(np.uint8)
    dx, dy = rng.integers(-3, 4, 2)
    m = np.roll(np.roll(m, dx, axis=1), dy, axis=0)
    k = int(rng.integers(0, 2)); m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=k) if rng.random() < .5 else cv2.erode(m, np.ones((3, 3), np.uint8), iterations=k)
    for _ in range(blobs):
        cx, cy, r = int(rng.integers(100, 800)), int(rng.integers(100, 450)), int(rng.integers(8, 25))
        cv2.circle(m, (cx, cy), r, 1, -1)
    ev.mask = m.astype(bool)
    return ev


def run(n_games=40, plies=60, seed=1, flip=0.06, geom=None, margin=4.0, use_change=True):
    rng = np.random.default_rng(seed); random.seed(seed)
    geom = geom or BoardGeometry(CORNERS); inf = MoveInferer(geom, accept_margin=margin)
    ok = bad = unsure = 0
    for _ in range(n_games):
        b = chess.Board()
        for _ in range(plies):
            if b.is_game_over():
                break
            mv = random.choice(list(b.legal_moves))
            after = b.copy(); after.push(mv)
            ev = fake_change(b, mv, geom, rng) if use_change else None
            res = inf.infer(b, fake_observation(after, rng, flip), change=ev)
            if res.status == "move" and res.move == mv: ok += 1
            elif res.status == "move": bad += 1
            else: unsure += 1
            b = after
    return ok, bad, unsure


def test_random_games_with_noise():
    """Your current low camera angle: wrong moves must never be accepted; some plies need a retake."""
    ok, bad, unsure = run(n_games=25, plies=50)
    total = ok + bad + unsure
    print(f"low angle   : correct={ok/total:.1%} wrong-accepted={bad/total:.2%} retake={unsure/total:.1%}")
    assert bad / total < 0.01
    assert ok / total > 0.5


def test_raised_camera_reads_most_moves_first_time():
    from chessvision.geometry import DEFAULT_HEIGHTS
    raised = BoardGeometry([(300, 880), (1150, 880), (1010, 260), (440, 260)],
                           {k: v * 0.55 for k, v in DEFAULT_HEIGHTS.items()})
    ok, bad, unsure = run(n_games=25, plies=50, geom=raised)
    total = ok + bad + unsure
    print(f"raised cam  : correct={ok/total:.1%} wrong-accepted={bad/total:.2%} retake={unsure/total:.1%}")
    assert bad / total < 0.01
    assert ok / total > 0.8


def test_castling_en_passant_promotion():
    """Special moves, 40 noisy trials each, with the before/after silhouette evidence a real frame gives."""
    geom = BoardGeometry(CORNERS); inf = MoveInferer(geom)
    cases = [("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"), ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
             ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q")]
    for fen, uci in cases:
        b = chess.Board(fen); mv = chess.Move.from_uci(uci); after = b.copy(); after.push(mv); good = 0
        for seed in range(40):
            rng = np.random.default_rng(seed)
            res = inf.infer(b, fake_observation(after, rng, flip=0.0), change=fake_change(b, mv, geom, rng, blobs=0))
            same = res.status == "move" and (res.move.from_square, res.move.to_square) == (mv.from_square, mv.to_square)
            good += same and (res.needs_promotion == bool(mv.promotion))
        print(f"{uci}: {good}/40"); assert good >= 36, (fen, uci, good)


if __name__ == "__main__":
    test_random_games_with_noise(); test_raised_camera_reads_most_moves_first_time()
    test_castling_en_passant_promotion(); print("all tests passed")
