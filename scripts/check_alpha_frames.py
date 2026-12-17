"""Cross-check transparent frames against the reference (white background) frames.

The transparent render must contain exactly the same picture as the already
delivered white-background render, only with the background knocked out.  So
for every sampled frame:

    ref   = the delivered RGB frame
    new   = the new RGBA frame
    comp  = new.RGB * new.A + 1 * (1 - new.A)      (composited over white)

`comp` has to match `ref`.  The script reports the PSNR and the worst pixel
difference, plus the alpha statistics (how much of the frame is opaque).
"""
import os
import sys

import numpy as np
from PIL import Image


def load(path):
    im = Image.open(path)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA" if "A" in im.mode else "RGB")
    return np.array(im).astype(np.float64) / 255.0


def main(new_dir, ref_dir, stride=1, limit=0):
    new_files = sorted(f for f in os.listdir(new_dir) if f.endswith(".png"))
    if stride > 1:
        new_files = new_files[::stride]
    if limit:
        new_files = new_files[:limit]
    if not new_files:
        raise SystemExit(f"no PNGs in {new_dir}")

    rows = []
    for i, name in enumerate(new_files):
        n = load(os.path.join(new_dir, name))
        if n.shape[2] != 4:
            raise SystemExit(f"{name} is not RGBA")
        rgb, alpha = n[..., :3], n[..., 3:4]
        comp = rgb * alpha + (1.0 - alpha)

        ref_path = os.path.join(ref_dir, name)
        if not os.path.exists(ref_path):
            print(f"[check] no reference frame {name}, skipping")
            continue
        ref = load(ref_path)[..., :3]

        mse = float(np.mean((comp - ref) ** 2))
        psnr = 10 * np.log10(1.0 / max(mse, 1e-15))
        maxdiff = float(np.max(np.abs(comp - ref)))
        opaque = float((alpha > 0.5).mean())
        rows.append((name, psnr, maxdiff, opaque))
        if (i + 1) % 50 == 0:
            print(f"[check] {i + 1}/{len(new_files)}", flush=True)

    ps = np.array([r[1] for r in rows])
    md = np.array([r[2] for r in rows])
    op = np.array([r[3] for r in rows])
    print(f"[check] compared {len(rows)} frames against {ref_dir}")
    print(f"[check] PSNR  min={ps.min():.2f}  median={np.median(ps):.2f}  max={ps.max():.2f} dB")
    print(f"[check] max |diff| over white: median={np.median(md):.4f} worst={md.max():.4f}")
    print(f"[check] opaque area fraction: min={op.min() * 100:.2f}%  median={np.median(op) * 100:.2f}%  max={op.max() * 100:.2f}%")
    worst = min(rows, key=lambda r: r[1])
    print(f"[check] worst frame: {worst[0]}  PSNR={worst[1]:.2f} dB  maxdiff={worst[2]:.4f}")

    # the composited render must reproduce the reference almost exactly
    # (a wrong camera / framing would drop this far below 32 dB)
    ok = ps.min() > 32.0 and md.max() < 0.06
    print(f"[check] RESULT: {'OK' if ok else 'PROBLEM'}")
    return 0 if ok else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    stride = int(a[2]) if len(a) > 2 else 1
    limit = int(a[3]) if len(a) > 3 else 0
    sys.exit(main(a[0], a[1], stride, limit))
