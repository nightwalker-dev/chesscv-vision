"""Check what the system sees on ONE frame.

  python scripts/diagnose.py frame.png --calib calibration.json --fen "<FEN>" --out overlay.png

Draws every square's classification, marks squares hidden behind taller pieces, and runs a
leave-one-out test: each square is classified by a model that never saw it (honest accuracy).
Use --corners "x,y x,y x,y x,y" (a1 h1 h8 a8) instead of --calib for a quick try.
"""
import argparse, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import chess, cv2, numpy as np

from chessvision import BoardGeometry, SquareModel
from chessvision.features import square_features
from chessvision.inference import piece_dict, state_array


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--calib"); ap.add_argument("--corners")
    ap.add_argument("--fen", default=chess.STARTING_FEN); ap.add_argument("--out", default="overlay.png")
    ap.add_argument("--save-calib")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if a.calib: geom = BoardGeometry.from_json(open(a.calib).read())
    else: geom = BoardGeometry([tuple(map(float, p.split(","))) for p in a.corners.split()])
    if a.save_calib: open(a.save_calib, "w").write(geom.to_json())
    board = chess.Board(a.fen)
    labels, vis, X = state_array(board), geom.visibility(piece_dict(board)), square_features(img, geom)
    tags, cols, right, tot = [], [], 0, 0
    for s in range(64):
        w = vis.copy(); w[s] = 0
        m = SquareModel(); m.fit(X, labels, w)
        pred = int(np.argmax(m.loglik(X)[s]))
        if vis[s] <= 0.55:
            tags.append("?"); cols.append((160, 160, 160)); continue
        tot += 1; ok = pred == labels[s]; right += ok
        tags.append(" .WB"[pred + 1] if False else ".WB"[pred]); cols.append((0, 200, 0) if ok else (0, 0, 255))
    out = geom.draw(img, labels=tags, colors=cols, silhouettes=piece_dict(board))
    cv2.imwrite(a.out, out)
    hidden = [chess.square_name(s) for s in range(64) if vis[s] <= 0.55]
    print(f"leave-one-out on clearly visible squares: {right}/{tot}")
    print(f"squares mostly hidden behind nearer pieces ({len(hidden)}): {' '.join(hidden)}")
    print(f"overlay written to {a.out}  (green=agrees, red=disagrees, grey=hidden, orange boxes=piece silhouettes)")

if __name__ == "__main__":
    main()
