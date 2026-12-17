"""Build left-right comparison images of two rendered frame folders.

For every frame present in both folders: left = folder A, right = folder B,
same height, with a label bar.  Also writes one overview grid of all the
comparisons.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw


def label_bar(width, height, texts, colors):
    bar = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(bar)
    w = width // len(texts)
    for i, (t, c) in enumerate(zip(texts, colors)):
        d.rectangle([i * w, 0, (i + 1) * w - 1, height - 1], fill=c)
        d.text((i * w + 12, height // 2 - 6), t, fill="black")
    return bar


def main(dir_a, dir_b, out_dir, name_a, name_b, overview="compare_overview.png"):
    os.makedirs(out_dir, exist_ok=True)
    fa = {f for f in os.listdir(dir_a) if f.endswith(".png")}
    fb = {f for f in os.listdir(dir_b) if f.endswith(".png")}
    common = sorted(fa & fb)
    if not common:
        raise SystemExit("no common frames")
    outs = []
    for name in common:
        a = Image.open(os.path.join(dir_a, name)).convert("RGB")
        b = Image.open(os.path.join(dir_b, name)).convert("RGB")
        h = max(a.height, b.height)
        w = a.width + b.width
        canvas = Image.new("RGB", (w, h + 34), "white")
        canvas.paste(a, (0, 34))
        canvas.paste(b, (a.width, 34))
        bar = label_bar(w, 34, [f"left: {name_a}", f"right: {name_b}"], ["#d9e6f2", "#f2e0d9"])
        canvas.paste(bar, (0, 0))
        d = ImageDraw.Draw(canvas)
        d.text((8, 42), f"frame {int(name[:-4])}", fill="#666666")
        out = os.path.join(out_dir, f"cmp_{name}")
        canvas.save(out)
        outs.append(out)
        print(f"[compare] {out}", flush=True)

    # overview pages: 3 columns x 4 rows of the comparisons, scaled to 1/2
    tiles = [Image.open(o).convert("RGB") for o in outs]
    tw = tiles[0].width // 2
    th = tiles[0].height // 2
    cols, rows = 3, 4
    per = cols * rows
    pages = []
    for p in range(0, len(tiles), per):
        chunk = tiles[p:p + per]
        sheet = Image.new("RGB", (cols * tw, rows * th), "white")
        for i, t in enumerate(chunk):
            sheet.paste(t.resize((tw, th), Image.LANCZOS), ((i % cols) * tw, (i // cols) * th))
        ov = os.path.join(out_dir, f"{overview}_p{p // per + 1:02d}.png")
        sheet.save(ov)
        pages.append(ov)
        print(f"[compare] {ov}", flush=True)
    print(f"[compare] {len(common)} frame comparisons, {len(pages)} overview pages")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3],
         sys.argv[4] if len(sys.argv) > 4 else "A",
         sys.argv[5] if len(sys.argv) > 5 else "B")
