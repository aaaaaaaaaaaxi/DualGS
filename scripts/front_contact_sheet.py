"""Build a contact sheet of evenly spaced frames from a rendered sequence.

RGBA frames (transparent background) are composited over white by default so
the sheet looks exactly like the opaque one; with `checker` the transparency is
made visible on a grey checkerboard instead.
"""
import os
import sys

import numpy as np
from PIL import Image


def flatten(im, background="white"):
    """Composite an RGBA image over a background colour (or a checkerboard)."""
    if im.mode != "RGBA":
        return im.convert("RGB")
    a = np.array(im).astype(np.float32) / 255.0
    rgb, alpha = a[..., :3], a[..., 3:4]
    if background == "checker":
        h, w = alpha.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cell = ((yy // 40 + xx // 40) % 2).astype(np.float32)
        bg = np.where(cell[..., None] > 0.5, 0.78, 0.58).repeat(3, axis=2)
    else:
        bg = np.ones_like(rgb)
    out = rgb * alpha + bg * (1.0 - alpha)
    return Image.fromarray((out * 255).astype(np.uint8))


def main(frames_dir, out_png, cols=4, rows=2, size=360, background="white"):
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    if not files:
        raise SystemExit(f"no PNGs in {frames_dir}")
    idx = np.linspace(0, len(files) - 1, cols * rows).round().astype(int)
    picked = [files[i] for i in idx]
    tiles = []
    for name in picked:
        im = flatten(Image.open(os.path.join(frames_dir, name)), background)
        tiles.append((name, im.resize((size, size), Image.LANCZOS)))
    sheet = Image.new("RGB", (cols * size, rows * size), "white")
    for k, (_, t) in enumerate(tiles):
        sheet.paste(t, ((k % cols) * size, (k // cols) * size))
    sheet.save(out_png)
    print(f"[sheet] {out_png}  frames: {', '.join(picked)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2],
         int(sys.argv[3]) if len(sys.argv) > 3 else 4,
         int(sys.argv[4]) if len(sys.argv) > 4 else 2,
         size=int(sys.argv[5]) if len(sys.argv) > 5 else 360,
         background=sys.argv[6] if len(sys.argv) > 6 else "white")
