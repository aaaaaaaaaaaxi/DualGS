"""Check every rendered frame of a front-view sequence.

Two independent checks:
  1. framing  -- the subject must be fully inside the frame in EVERY frame
                 (nothing clipped).  A clipped frame is a hard failure.
  2. orientation -- the costume hem (blue patterned) must be at the BOTTOM.
     Measured on the narrow bottom band of the subject, where the blue hem
     dominates; the raised-sleeve poses make a per-frame colour heuristic
     unreliable, so this is judged on the WHOLE sequence: a globally flipped
     render turns every frame negative, while individual poses may not.
"""
import os
import sys

import numpy as np
from PIL import Image


def load_frame(path):
    """Rendered frame as an int16 HxWx{3,4} array (RGBA kept as RGBA)."""
    im = Image.open(path)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA" if "A" in im.mode else "RGB")
    return np.array(im).astype(np.int16)


def subject_mask(im):
    """Boolean mask of the subject.

    RGBA frames are judged by what is actually VISIBLE: the frame composited
    over white and compared with white, exactly like the opaque frames are.
    Judging by the raw alpha channel would also catch near-invisible residue
    (alpha > 0.03) that is invisible against a white background, and would
    report bogus clipping.
    """
    if im.shape[2] == 4:
        a = im[..., 3:4].astype(np.float32) / 255.0
        comp = im[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a)
        return comp.sum(axis=2) < 720
    return im.sum(axis=2) < 720


def subject(im):
    """(mask, y0, y1, x0, x1) of the subject."""
    m = subject_mask(im)
    if m.sum() == 0:
        return None
    ys, xs = np.where(m)
    return m, int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def hem_score(im, y0, y1, x0, x1):
    """B-R of the narrow bottom band: blue hem (upright) vs skin/hat (flipped)."""
    a = im
    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    c0 = x0 + int(0.35 * w)
    c1 = x0 + int(0.65 * w)
    r0 = y0 + int(0.86 * h)
    r1 = min(im.shape[0], y0 + int(0.99 * h))
    if r1 <= r0 or c1 <= c0:
        return None
    m = subject_mask(im)
    sub = m[r0:r1, c0:c1]
    if sub.sum() < 20:
        return None
    band = a[r0:r1, c0:c1][sub][:, :3]
    return float(band[:, 2].mean() - band[:, 0].mean())


def main(frames_dir):
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    if not files:
        raise SystemExit(f"no PNGs in {frames_dir}")
    worst = {"L": (1e9, None), "R": (1e9, None), "T": (1e9, None), "B": (1e9, None)}
    empty, clipped, scores = [], [], []
    for i, name in enumerate(files):
        im = load_frame(os.path.join(frames_dir, name))
        H, W = im.shape[:2]
        r = subject(im)
        if r is None:
            empty.append(name)
            continue
        _, y0, y1, x0, x1 = r
        for k, v in (("L", x0), ("R", W - 1 - x1), ("T", y0), ("B", H - 1 - y1)):
            if v < worst[k][0]:
                worst[k] = (v, name)
        if x0 <= 0 or y0 <= 0 or x1 >= W - 1 or y1 >= H - 1:
            clipped.append(name)
        sc = hem_score(im, y0, y1, x0, x1)
        if sc is not None:
            scores.append((name, sc))
        if (i + 1) % 250 == 0:
            print(f"[verify] {i+1}/{len(files)}", flush=True)

    sc = np.array([v for _, v in scores])
    neg = int((sc <= 0).sum())
    print(f"[verify] {len(files)} frames, {W}x{H}")
    print("[verify] tightest margins: " + "  ".join(
        f"{k}={int(v[0])} ({v[1]})" for k, v in worst.items()))
    print(f"[verify] clipped frames: {len(clipped)}" + (f" {clipped[:10]}" if clipped else ""))
    print(f"[verify] empty frames: {len(empty)}" + (f" {empty[:10]}" if empty else ""))
    print(f"[verify] hem B-R: median={np.median(sc):.1f}  negative on {neg}/{len(sc)} frames")

    ok = (not clipped) and (not empty)
    if ok and len(sc):
        # a globally flipped render makes the median negative
        if np.median(sc) <= 0 or neg > 0.4 * len(sc):
            ok = False
            print("[verify] orientation check FAILED (sequence looks flipped)")
    print(f"[verify] RESULT: {'OK' if ok else 'PROBLEM'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
