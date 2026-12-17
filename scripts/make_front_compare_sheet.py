"""Build side-by-side comparison sheets of the 1:1 front renders.

Every batch was rendered with the very same camera
(renders/lilang_new_1f_100f_front_1to1/camera.json), so frames with the same
number show the same instant from the same viewpoint and can be put next to
each other directly.

For each requested frame a triptych (5f | 1f | 100f) is written, plus one
3x3 grid with the frames as rows and the batches as columns.

With --gt_dir the ground-truth photo of the same camera is prepended, so the
row becomes  GT | 5f | 1f | 100f  -- for the rig cameras the render is
pixel-aligned with the photo, which makes the comparison exact.

Usage:
  python scripts/make_front_compare_sheet.py --frames 160 185 197
  python scripts/make_front_compare_sheet.py --frames 160 185 197 \
      --gt_dir eval/gt_cam3_2048_1500 --gt_label "GT (cam3)" \
      --out renders/cam3_compare/sheets
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

RENDERS = "/hpc2hdd/home/ntang745/workspace/DualGS/renders"
# (directory suffix, label, description)
BATCHES = [
    ("5f", "5f", "5 frames / segment"),
    ("1f", "1f", "1 frame / segment"),
    ("100f", "100f", "100 frames / segment"),
]
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def load(path):
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    return im


def label_panel(im, text, sub, font, subfont, pad=16):
    """Copy of the panel with the label drawn in the top-left corner."""
    out = im.copy()
    d = ImageDraw.Draw(out, "RGBA")
    tb = d.textbbox((0, 0), text, font=font)
    sb = d.textbbox((0, 0), sub, font=subfont)
    w = max(tb[2] - tb[0], sb[2] - sb[0]) + 2 * pad
    h = (tb[3] - tb[1]) + (sb[3] - sb[1]) + 3 * pad
    d.rectangle([pad, pad, pad + w, pad + h], fill=(255, 255, 255, 210))
    d.text((pad * 1.5, pad * 1.5 + tb[1]), text, font=font, fill=(200, 0, 0))
    d.text((pad * 1.5, pad * 1.5 + h - (sb[3] - sb[1]) - pad // 2), sub,
           font=subfont, fill=(40, 40, 40))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", type=int, default=[160, 185, 197])
    ap.add_argument("--out", default=os.path.join(RENDERS, "front_compare_sheets"))
    ap.add_argument("--scale", type=float, default=0.5,
                    help="panel scale of the per-frame triptychs (1.0 = full 1080)")
    ap.add_argument("--gt_dir", default=None,
                    help="directory with the ground-truth frames (%05d.png); "
                         "when given it becomes the first panel of every row")
    ap.add_argument("--gt_label", default="GT")
    ap.add_argument("--batch_root", default=None,
                    help="root of the rendered batches: <root>/<suffix>/frames. "
                         "Use it when the batches were rendered with another "
                         "camera (e.g. a rig camera) than the square one.")
    ap.add_argument("--panel_width", type=int, default=1024,
                    help="width of one panel in the per-frame sheets")
    ap.add_argument("--crop", nargs=4, type=int, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="crop this region (source pixels) out of every panel "
                         "before scaling it up -- makes the detail differences "
                         "between the batches visible")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    font = ImageFont.truetype(FONT_PATH, 46)
    subfont = ImageFont.truetype(FONT_PATH, 26)

    # the panel order of every row
    if args.batch_root:
        batch_dirs = []
        for suffix, label, desc in BATCHES:
            d = os.path.join(args.batch_root, f"lilang_new_{suffix}", "frames")
            if not os.path.isdir(d):
                d = os.path.join(args.batch_root, suffix, "frames")
            batch_dirs.append((label, desc, d))
    else:
        batch_dirs = [(label, desc,
                       os.path.join(RENDERS, f"lilang_new_{suffix}_front_1to1", "frames"))
                      for suffix, label, desc in BATCHES]
    cols = ([("GT", "ground truth", args.gt_dir)] if args.gt_dir else []) + batch_dirs

    panels = {}
    for f in args.frames:
        row = []
        for label, desc, src in cols:
            if label == "GT" and args.gt_dir:
                p = os.path.join(src, f"{f:05d}.png")
            else:
                p = os.path.join(src, f"{f:05d}.png")
            if not os.path.exists(p):
                raise SystemExit(f"missing {p}")
            im = load(p)
            if args.crop:
                im = im.crop(tuple(args.crop))
            row.append(label_panel(im, label, desc, font, subfont))
        panels[f] = row
        w, h = row[0].size
        pw = args.panel_width
        ph = int(round(h * pw / w))
        sheet = Image.new("RGB", (pw * len(row), ph), "white")
        for i, im in enumerate(row):
            sheet.paste(im.resize((pw, ph), Image.LANCZOS), (i * pw, 0))
        out = os.path.join(args.out, f"compare_frame_{f:05d}.png")
        sheet.save(out)
        print(f"[sheet] {out}  {sheet.size}  frames: {f}  order: "
              f"{' | '.join(c[0] for c in cols)}")

    # ---- grid: rows = frames, cols = panels -------------------------------
    w, h = panels[args.frames[0]][0].size
    gap = 8
    ncol = len(cols)
    nrow = len(args.frames)
    grid = Image.new("RGB", (w * ncol + gap * (ncol - 1),
                             h * nrow + gap * (nrow - 1)), "white")
    for r, f in enumerate(args.frames):
        for c, im in enumerate(panels[f]):
            if im.size != (w, h):
                im = im.resize((w, h), Image.LANCZOS)
            grid.paste(im, (c * (w + gap), r * (h + gap)))
    tag = "_".join(str(f) for f in args.frames)
    out = os.path.join(args.out, f"compare_grid_{tag}.png")
    grid.save(out)
    print(f"[sheet] {out}  {grid.size}  rows=frames {args.frames}  cols="
          f"{' | '.join(c[0] for c in cols)}")


if __name__ == "__main__":
    main()
