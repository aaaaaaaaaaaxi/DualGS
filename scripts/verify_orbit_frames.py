"""Parallel check of every rendered frame of a turntable/sequence.

Same checks as scripts/verify_front_frames.py, but with a process pool so
that 2000+ 1536x1536 PNGs can be checked in a couple of minutes.

  1. framing     -- the subject must be fully inside the frame in EVERY frame
                    (a clipped frame is a hard failure)
  2. orientation -- the costume hem (blue patterned) must be at the BOTTOM
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image


def subject(im):
    a = im.astype(np.int16)
    m = a.sum(axis=2) < 720
    if m.sum() == 0:
        return None
    ys, xs = np.where(m)
    return m, int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def hem_score(im, y0, y1, x0, x1):
    a = im.astype(np.int16)
    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    c0 = x0 + int(0.35 * w)
    c1 = x0 + int(0.65 * w)
    r0 = y0 + int(0.86 * h)
    r1 = min(im.shape[0], y0 + int(0.99 * h))
    if r1 <= r0 or c1 <= c0:
        return None
    m = a.sum(axis=2) < 720
    sub = m[r0:r1, c0:c1]
    if sub.sum() < 20:
        return None
    band = a[r0:r1, c0:c1][sub]
    return float(band[:, 2].mean() - band[:, 0].mean())


def check(path):
    im = np.array(Image.open(path).convert("RGB"))
    H, W = im.shape[:2]
    r = subject(im)
    if r is None:
        return path, None, None, (W, H)
    _, y0, y1, x0, x1 = r
    margins = (x0, W - 1 - x1, y0, H - 1 - y1)
    clipped = x0 <= 0 or y0 <= 0 or x1 >= W - 1 or y1 >= H - 1
    return path, margins, hem_score(im, y0, y1, x0, x1), (W, H, clipped)


def main(frames_dir, workers=16):
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    if not files:
        raise SystemExit(f"no PNGs in {frames_dir}")
    paths = [os.path.join(frames_dir, f) for f in files]
    worst = {"L": (1e9, None), "R": (1e9, None), "T": (1e9, None), "B": (1e9, None)}
    empty, clipped, scores = [], [], []
    size = None
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for path, margins, sc, extra in ex.map(check, paths, chunksize=8):
            name = os.path.basename(path)
            if extra is None:
                empty.append(name)
                continue
            if len(extra) == 3:
                W, H, cl = extra
                size = (W, H)
                if cl:
                    clipped.append(name)
            else:
                continue
            for k, v in zip(("L", "R", "T", "B"), margins):
                if v < worst[k][0]:
                    worst[k] = (v, name)
            if sc is not None:
                scores.append((name, sc))

    sc = np.array([v for _, v in scores])
    neg = int((sc <= 0).sum())
    W, H = size
    print(f"[verify] {len(files)} frames, {W}x{H}")
    print("[verify] tightest margins: " + "  ".join(
        f"{k}={int(v[0])} ({v[1]})" for k, v in worst.items()))
    print(f"[verify] clipped frames: {len(clipped)}"
          + (f" {clipped[:10]}" if clipped else ""))
    print(f"[verify] empty frames: {len(empty)}"
          + (f" {empty[:10]}" if empty else ""))
    print(f"[verify] hem B-R: median={np.median(sc):.1f}  "
          f"negative on {neg}/{len(sc)} frames")

    ok = (not clipped) and (not empty)
    if ok and len(sc):
        if np.median(sc) <= 0 or neg > 0.4 * len(sc):
            ok = False
            print("[verify] orientation check FAILED (sequence looks flipped)")
    print(f"[verify] RESULT: {'OK' if ok else 'PROBLEM'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16))
