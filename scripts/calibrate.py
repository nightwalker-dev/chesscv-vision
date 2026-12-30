"""One-time camera calibration. Fix the camera, then run:

  python scripts/calibrate.py --source 0 --out calibration.json     (or --source frame.png)

Click the OUTER corners of the 8x8 playing grid in this order:
  1) a1   2) h1   3) h8   4) a8
a1 is the DARK corner square on White's left. Ignore the letters/numbers printed on the board.
Keys: u = undo   r = reset   SPACE = freeze the current camera frame   ENTER = save   q = quit
"""
import argparse, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cv2, numpy as np

from chessvision import BoardGeometry
from chessvision.capture import open_source

NAMES = ["a1", "h1", "h8", "a8"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", default="0"); ap.add_argument("--out", default="calibration.json")
    a = ap.parse_args()
    cap = open_source(a.source); frozen, pts = None, []
    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4: pts.append((x, y))
    cv2.namedWindow("calibrate"); cv2.setMouseCallback("calibrate", on_mouse)
    while True:
        if frozen is None:
            ok, frame = cap.read()
            if not ok: break
        else: frame = frozen
        view = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 5, (0, 0, 255), -1); cv2.putText(view, NAMES[i], (p[0] + 6, p[1] - 6), 0, 0.6, (0, 0, 255), 2)
        if len(pts) == 4: view = BoardGeometry(pts).draw(view)
        msg = f"click {NAMES[len(pts)]} corner" if len(pts) < 4 else "ENTER = save, r = reset"
        cv2.putText(view, msg, (10, 28), 0, 0.8, (0, 255, 255), 2)
        cv2.imshow("calibrate", view); k = cv2.waitKey(30) & 0xFF
        if k == ord(" "): frozen = frame.copy()
        elif k == ord("u") and pts: pts.pop()
        elif k == ord("r"): pts.clear(); frozen = None
        elif k in (13, 10) and len(pts) == 4:
            open(a.out, "w").write(BoardGeometry(pts).to_json()); print("saved", a.out); break
        elif k == ord("q"): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
