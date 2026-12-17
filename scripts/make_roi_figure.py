"""Publication-style ROI comparison figure (pure PIL, no external assets).

Layout follows the classic "zoom-in comparison" figure:

    | method A | method B | method C | method D |     <- columns = methods
    |  +-----+ |          |          |          |     <- magnified inset
    |  +--+  |          |          |          |     <- dashed ROI box
    +---------+----------+----------+----------+
         GT        5f        1f       100f           <- labels below

Every panel carries a dashed ROI rectangle on the full image and a magnified
inset of that region in the top-left corner, so the difference the region holds
can be read off directly.

Usage:
  python scripts/make_roi_figure.py --out fig/sleeve_roi.png
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

REPO = "/hpc2hdd/home/ntang745/workspace/DualGS"
FONT_DIR = "/usr/share/fonts/truetype/dejavu"
FONT_REG = os.path.join(FONT_DIR, "DejaVuSerif.ttf")
FONT_BOLD = os.path.join(FONT_DIR, "DejaVuSerif-Bold.ttf")
FONT_SANS = os.path.join(FONT_DIR, "DejaVuSans.ttf")

ACCENT = (233, 30, 190)      # magenta, as in the reference figure
ACCENT_SOFT = (255, 150, 235)


# --------------------------------------------------------------------------- #
# drawing helpers
# --------------------------------------------------------------------------- #
def dashed_rect_simple(draw, box, color, width=4, dash=14, gap=9):
    """Dashed rectangle: the four sides are drawn as a run of short segments."""
    x0, y0, x1, y1 = box
    for p, q in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                 ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        (ax, ay), (bx, by) = p, q
        length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
        if length == 0:
            continue
        ux, uy = (bx - ax) / length, (by - ay) / length
        t = 0.0
        while t < length:
            e = min(t + dash, length)
            draw.line([(ax + ux * t, ay + uy * t), (ax + ux * e, ay + uy * e)],
                      fill=color, width=width)
            t = e + gap


def box_with_halo(draw, box, color, width=4, dash=14, gap=9):
    """Dashed rectangle with a white halo underneath."""
    x0, y0, x1, y1 = box
    halo_w = width + 5
    dashed_rect_simple(draw, (x0 - 2, y0 - 2, x1 + 2, y1 + 2),
                       (255, 255, 255), halo_w, dash, gap)
    dashed_rect_simple(draw, box, color, width, dash, gap)


def inset(canvas, img, roi, dest, inset_h=230, max_w=340, margin=12):
    """Paste the magnified ROI into the corner of the panel."""
    x0, y0, x1, y1 = roi
    crop = img.crop((x0, y0, x1, y1))
    w = max(1, int(round(inset_h * crop.width / crop.height)))
    if w > max_w:
        h = max(1, int(round(max_w * crop.height / crop.width)))
        crop = crop.resize((max_w, h), Image.LANCZOS)
        w, h = max_w, h
    else:
        crop = crop.resize((w, inset_h), Image.LANCZOS)
        h = inset_h
    d = ImageDraw.Draw(canvas)
    canvas.paste(crop, (dest[0], dest[1]))
    d.rectangle([dest[0] - 1, dest[1] - 1, dest[0] + w, dest[1] + h],
                outline=ACCENT, width=3)
    return w, h


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt_dir", default=f"{REPO}/eval/gt_cam2_2048_1500")
    ap.add_argument("--render_root", default=f"{REPO}/renders/cam2_compare")
    ap.add_argument("--frames", nargs="+", type=int, default=[160, 185, 197])
    ap.add_argument("--methods", nargs="+",
                    default=["GT", "5f", "1f", "100f"])
    ap.add_argument("--roi", nargs="+", required=False,
                    help="x0,y0,x1,y1 per frame (in the 2048x1500 source)")
    ap.add_argument("--panel_w", type=int, default=720)
    ap.add_argument("--inset_h", type=int, default=170)
    ap.add_argument("--inset_pos", choices=["tl", "bl", "tr", "br"], default="bl",
                    help="corner of the panel the magnified inset is put in")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    # ROI per frame (source pixel coordinates of the cam2 renders)
    rois = {160: (330, 30, 690, 230),
            185: (320, 35, 570, 340),
            197: (460, 160, 780, 450)}
    if args.roi:
        v = [int(x) for x in args.roi]
        assert len(v) == 4 * len(args.frames), "need 4 numbers per frame"
        rois = {f: tuple(v[4 * i:4 * i + 4]) for i, f in enumerate(args.frames)}

    def source(method, frame):
        if method == "GT":
            return os.path.join(args.gt_dir, f"{frame:05d}.png")
        return os.path.join(args.render_root, method, "frames", f"{frame:05d}.png")

    # ------------------------------------------------------------------ sizes
    first = Image.open(source(args.methods[0], args.frames[0])).convert("RGB")
    sw, sh = first.size
    panel_h = int(round(args.panel_w * sh / sw))
    gap = 8
    left = 176          # room for the row label
    top = 46 if args.title else 10
    bottom = 116       # room for the column labels (title + subtitle)
    rows, cols = len(args.frames), len(args.methods)
    W = left + cols * args.panel_w + (cols - 1) * gap
    H = top + rows * panel_h + (rows - 1) * gap + bottom

    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    f_col = ImageFont.truetype(FONT_BOLD, 40)
    f_row = ImageFont.truetype(FONT_SANS, 26)
    f_title = ImageFont.truetype(FONT_BOLD, 46)

    if args.title:
        d.text((left, 4), args.title, font=f_title, fill=(20, 20, 20))

    # ------------------------------------------------------------------ panels
    for r, frame in enumerate(args.frames):
        y0p = top + r * (panel_h + gap)
        for c, method in enumerate(args.methods):
            x0p = left + c * (args.panel_w + gap)
            img = Image.open(source(method, frame)).convert("RGB")
            panel = img.resize((args.panel_w, panel_h), Image.LANCZOS)
            canvas.paste(panel, (x0p, y0p))

            # ROI box, scaled from the source coordinates
            sx = args.panel_w / sw
            rx0, ry0, rx1, ry1 = rois[frame]
            rb = (x0p + rx0 * sx, y0p + ry0 * sx,
                  x0p + rx1 * sx, y0p + ry1 * sx)
            d = ImageDraw.Draw(canvas)
            box_with_halo(d, rb, ACCENT)

            # magnified inset, in the corner that does not cover the ROI
            pos = {"tl": (x0p + 12, y0p + 12),
                   "bl": (x0p + 12, y0p + panel_h - 12 - args.inset_h),
                   "tr": (x0p + args.panel_w - 12 - args.inset_h * 1.6, y0p + 12),
                   "br": (x0p + args.panel_w - 12 - args.inset_h * 1.6,
                          y0p + panel_h - 12 - args.inset_h)}[args.inset_pos]
            iw, ih = inset(canvas, img, rois[frame], pos, inset_h=args.inset_h)

            # thin border around the panel
            d = ImageDraw.Draw(canvas)
            d.rectangle([x0p, y0p, x0p + args.panel_w - 1, y0p + panel_h - 1],
                        outline=(215, 215, 215), width=1)

        # row label
        d = ImageDraw.Draw(canvas)
        lab = f"frame {frame}"
        tb = d.textbbox((0, 0), lab, font=f_row)
        d.text((left - 24 - (tb[2] - tb[0]), y0p + panel_h // 2 - 14),
               lab, font=f_row, fill=(60, 60, 60))

    # ------------------------------------------------------- column labels
    y_lab = top + rows * panel_h + (rows - 1) * gap + 22
    d = ImageDraw.Draw(canvas)
    for c, method in enumerate(args.methods):
        x0p = left + c * (args.panel_w + gap)
        sub = {"GT": "ground truth", "5f": "5 frames / segment",
               "1f": "1 frame / segment", "100f": "100 frames / segment"}.get(method, "")
        t = method
        tb = d.textbbox((0, 0), t, font=f_col)
        d.text((x0p + (args.panel_w - (tb[2] - tb[0])) / 2, y_lab), t,
               font=f_col, fill=(20, 20, 20))
        if sub:
            fs = ImageFont.truetype(FONT_SANS, 24)
            sb = d.textbbox((0, 0), sub, font=fs)
            d.text((x0p + (args.panel_w - (sb[2] - sb[0])) / 2, y_lab + 46), sub,
                   font=fs, fill=(90, 90, 90))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    canvas.save(args.out)
    print(f"[fig] {args.out}  {canvas.size}  rows={args.frames}  cols={args.methods}")


if __name__ == "__main__":
    main()
