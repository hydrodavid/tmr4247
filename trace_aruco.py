""""
Detect and trace ArUco markers in a video file.

Usage:
    python trace_aruco.py input.mp4 [--dict DICT_4X4_50] [--out traced.mp4] [--csv tracks.csv] [--show]

Requires: pip install opencv-contrib-python   (OpenCV >= 4.7)
"""

import argparse
import csv
from collections import defaultdict, deque

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--dict", default="DICT_4X4_50",
                    help="ArUco dictionary name, e.g. DICT_4X4_50, DICT_5X5_100, DICT_6X6_250, DICT_ARUCO_ORIGINAL")
    ap.add_argument("--out", default="traced.mp4")
    ap.add_argument("--csv", default="tracks.csv")
    ap.add_argument("--trail", type=int, default=60, help="trail length in frames")
    ap.add_argument("--show", action="store_true", help="show live preview (press q to quit)")
    args = ap.parse_args()

    # --- detector setup (OpenCV 4.7+ API) ---
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    trails = defaultdict(lambda: deque(maxlen=args.trail))
    rng = np.random.default_rng(1)
    colors = {}

    with open(args.csv, "w", newline="") as f:
        csv_w = csv.writer(f)
        csv_w.writerow(["frame", "time_s", "id", "cx", "cy",
                        "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"])

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for c, mid in zip(corners, ids.flatten()):
                    pts = c.reshape(4, 2)
                    cx, cy = pts.mean(axis=0)
                    mid = int(mid)
                    trails[mid].append((int(cx), int(cy)))
                    csv_w.writerow([frame_idx, round(frame_idx / fps, 4), mid,
                                    round(cx, 2), round(cy, 2), *pts.flatten().round(2)])

            # draw trails
            for mid, pts in trails.items():
                color = colors.setdefault(mid, tuple(int(v) for v in rng.integers(60, 255, 3)))
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], color, 2)

            writer.write(frame)
            if args.show:
                cv2.imshow("aruco", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Processed {frame_idx} frames -> {args.out}, {args.csv}")


if __name__ == "__main__":
    main()
