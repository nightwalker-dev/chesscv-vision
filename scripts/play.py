"""Play a physical board against Stockfish, with the camera verifying every move.

  python scripts/play.py --calib calibration.json --source 0 --stockfish /usr/games/stockfish

Setup: put the pieces in the starting position, press ENTER. Then:
  SPACE = "I moved" (waits for a still board, then reads it)    u = undo last move
  m     = type a move in UCI if vision keeps failing            q = quit
After the engine moves, copy its move on the real board and press SPACE; the camera checks you did it right.
"""
import argparse, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import chess, chess.engine, cv2

from chessvision import BoardGeometry, VisionSession
from chessvision.capture import grab_settled, open_source


def hud(frame, lines, geom):
    out = geom.draw(frame) if False else frame.copy()
    for i, t in enumerate(lines): cv2.putText(out, t, (10, 28 + 28 * i), 0, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True); ap.add_argument("--source", default="0")
    ap.add_argument("--stockfish"); ap.add_argument("--skill", type=int, default=8); ap.add_argument("--movetime", type=float, default=0.5)
    ap.add_argument("--human", choices=["white", "black"], default="white")
    a = ap.parse_args()
    geom = BoardGeometry.from_json(open(a.calib).read()); sess = VisionSession(geom)
    cap = open_source(a.source); human = chess.WHITE if a.human == "white" else chess.BLACK
    engine = None
    if a.stockfish:
        engine = chess.engine.SimpleEngine.popen_uci(a.stockfish); engine.configure({"Skill Level": a.skill})
    board, pending, status = chess.Board(), None, "Set up the start position, press ENTER"
    ready = False
    while not board.is_game_over():
        ok, frame = cap.read()
        if not ok: break
        if ready and board.turn != human and engine and pending is None:
            pending = engine.play(board, chess.engine.Limit(time=a.movetime)).move
            status = f"Engine plays {board.san(pending)}. Copy it on the board, then press SPACE"
        cv2.imshow("chessvision", hud(frame, [status, f"turn: {'white' if board.turn else 'black'}   moves: {len(board.move_stack)}"], geom))
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"): break
        if k in (13, 10) and not ready:
            sus = sess.bootstrap(grab_settled(cap, geom) or frame, board); ready = True
            status = "Your move, press SPACE after moving" if human == board.turn else "Engine to move"
            if len(sus) > 3: status = f"Warning: {len(sus)} squares look wrong for the start position"
        elif ready and k == ord("u") and board.move_stack:
            board.pop(); pending = None; status = "Undid one move (fix the board, then SPACE)"
        elif ready and k == ord("m"):
            try:
                mv = chess.Move.from_uci(input("move (uci): ").strip())
                if mv in board.legal_moves:
                    board.push(mv); f = grab_settled(cap, geom) or frame; sess.confirm(f, board); pending = None; status = "Move entered manually"
            except ValueError: status = "Invalid move"
        elif ready and k == ord(" "):
            shot = grab_settled(cap, geom)
            if shot is None: status = "Board never went still (hand in view?). Try again"; continue
            res = sess.infer(shot, board, expected=pending)
            if res.status == "move" and res.needs_promotion:
                pick = input("Promoted to (q/r/b/n): ").strip().lower()[:1] or "q"
                res.move = chess.Move(res.move.from_square, res.move.to_square, {"q": 5, "r": 4, "b": 3, "n": 2}.get(pick, 5))
            if res.status == "move":
                san = board.san(res.move); board.push(res.move); sess.confirm(shot, board); pending = None
                status = f"Verified {san}"
            elif res.status == "wrong_move":
                status = f"That is not {board.san(pending)}. Fix the board and press SPACE"
            elif res.status == "none": status = "No change seen yet"
            else: status = res.describe(board)
    print("Result:", board.result(), "\n", board.root().variation_san(board.move_stack) if board.move_stack else "")
    cap.release(); engine and engine.quit(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
