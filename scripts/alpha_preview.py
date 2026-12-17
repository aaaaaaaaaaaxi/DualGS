"""Show that the transparent frames really are transparent.

Builds a strip for a few frames: the raw RGBA on a checkerboard, the same
frame composited over black, over white and over a colourful gradient.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_rgba(path):
    return np.array(Image.open(path).convert("RGBA")).astype(np.float32) / 255.0


def composite(rgba, bg):
    """bg: (H,W,3) array -> composited RGB."""
    return rgba[..., :3] * rgba[..., 3:4] + bg * (1.0 - rgba[..., 3:4])


def checkerboard(h, w, cell=40, c1=0.80, c2=0.58):
    yy, xx = np.mgrid[0:h, 0:w]
    m = (((yy // cell) + (xx // cell)) % 2).astype(np.float32)
    return np.where(m[..., None] > 0.5, c1, c2).repeat(3, axis=2).astype(np.float32)


def gradient(h, w):
    x = np.linspace(0, 1, w)[None, :].repeat(h, 0)
    y = np.linspace(0, 1, h)[:, None].repeat(w, 1)
    g = np.stack([0.9 * (1 - x), 0.5 + 0.4 * y, 0.9 * x], axis=2)
    return g.astype(np.float32)


def main(frames_dir, out_png, names=None, scale=3):
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    if not files:
        raise SystemExit(f"no PNGs in {frames_dir}")
    if names:
        picked = [n for n in names if os.path.exists(os.path.join(frames_dir, n))]
    else:
        picked = [files[i] for i in np.linspace(0, len(files) - 1, 3).round().astype(int)]

    sample = load_rgba(os.path.join(frames_dir, picked[0]))
    H, W = sample.shape[:2]
    sw, sh = W // scale, H // scale
    modes = ["checker", "black", "white", "gradient"]
    hdr = 46
    canvas = Image.new("RGB", (len(modes) * sw, len(picked) * (sh + 26) + hdr), "white")
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
        fontb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    except Exception:
        font = fontb = ImageFont.load_default()

    d.text((10, 14), "Transparent background check  |  left->right: checkerboard / black / white / colour gradient",
           fill=(0, 0, 0), font=fontb)

    for r, name in enumerate(picked):
        rgba = load_rgba(os.path.join(frames_dir, name))
        a = rgba[..., 3]
        y0 = hdr + r * (sh + 26)
        d.text((10, y0 + sh // 2 - 18), f"frame {name[:-4]}", fill=(20, 20, 20), font=fontb)
        d.text((10, y0 + sh // 2 + 4),
               f"opaque {100 * (a > 0.5).mean():.1f}%  "
               f"transparent {100 * (a == 0).mean():.1f}%  "
               f"soft {100 * ((a > 0) & (a < 1)).mean():.1f}%",
               fill=(120, 40, 40), font=font)
        bgs = [checkerboard(H, W), np.zeros((H, W, 3), np.float32),
               np.ones((H, W, 3), np.float32), gradient(H, W)]
        for c, (mode, bg) in enumerate(zip(modes, bgs)):
            comp = composite(rgba, bg)
            im = Image.fromarray((comp * 255).astype(np.uint8)).resize((sw, sh), Image.LANCZOS)
            canvas.paste(im, (c * sw, y0))
            d.text((c * sw + 10, y0 + 6), mode, fill=(255, 255, 255) if mode == "black" else (0, 0, 0), font=font)
    canvas.save(out_png)
    print(f"[alpha-preview] {out_png}  frames: {', '.join(picked)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
