#!/usr/bin/env python
"""Encode the turntable renders into videos.

Two layouts are supported:

  sequence   <out>/frames/<frame:05d>.png          (one camera per source frame)
             -> <out>/<name>.mp4   the whole sequence at --fps
  turntable  <out>/frames/<frame:05d>_<view:02d>.png
             -> <out>/seq/<i:06d>.png  (frame-major) -> <out>/<name>_all.mp4
             -> <out>/clips/<frame:05d>.mp4  one clip per frame
             -> <out>/sheets/<frame:05d>.jpg  one contact sheet per frame

Usage:
    python scripts/encode_orbit_videos.py --out <render_dir> [--fps 22]
"""

import argparse
import glob
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

FFMPEG_CANDIDATES = [
    "/hpc2hdd/home/ntang745/workspace/ffmpeg/ffmpeg-4.4-amd64-static/ffmpeg",
    "/usr/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
]


def find_ffmpeg():
    for c in FFMPEG_CANDIDATES:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    import shutil
    c = shutil.which("ffmpeg")
    if c:
        return c
    for c in sorted(glob.glob(os.path.expanduser("~/.conda/envs/*/bin/ffmpeg"))):
        return c
    raise SystemExit("ffmpeg not found")


def frame_list(frames_dir):
    """[(frame_id, [view_files...])] sorted by frame id.

    <frame>_<view>.png -> one entry per frame with several views
    <frame>.png       -> one entry per frame with a single view
    """
    per = {}
    multi = False
    for p in glob.glob(os.path.join(frames_dir, "*.png")):
        b = os.path.basename(p)[:-4]
        if "_" in b:
            fid, vid = b.rsplit("_", 1)
            per.setdefault(fid, []).append((int(vid), p))
            multi = True
        else:
            per.setdefault(b, []).append((0, p))
    out = []
    for fid in sorted(per):
        out.append((fid, [p for _, p in sorted(per[fid])]))
    return out, multi


def build_seq(per, seq_dir):
    os.makedirs(seq_dir, exist_ok=True)
    i = 0
    for _, files in per:
        for p in files:
            link = os.path.join(seq_dir, f"{i:06d}.png")
            if os.path.islink(link) or os.path.exists(link):
                os.remove(link)
            os.symlink(os.path.abspath(p), link)
            i += 1
    return i


def encode_seq_ffmpeg(ffmpeg, frames_dir, out_mp4, fps, start):
    """Direct encode of <frame:05d>.png (no view suffix)."""
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
           "-framerate", str(fps), "-start_number", str(start),
           "-i", os.path.join(frames_dir, "%05d.png"),
           "-c:v", "libx264", "-preset", "slow", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4]
    print(f"[encode] {frames_dir}/%05d.png -> {out_mp4} @ {fps}fps")
    subprocess.run(cmd, check=True)


def encode_all(ffmpeg, seq_dir, out_mp4, fps):
    n = len(glob.glob(os.path.join(seq_dir, "*.png")))
    if n == 0:
        print("[encode] no frames")
        return
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
           "-framerate", str(fps), "-start_number", "0",
           "-i", os.path.join(seq_dir, "%06d.png"),
           "-c:v", "libx264", "-preset", "slow", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4]
    print(f"[encode] {n} frames -> {out_mp4} @ {fps}fps")
    subprocess.run(cmd, check=True)


def _clip(args):
    ffmpeg, fid, files, out_dir, fps, crf = args
    out = os.path.join(out_dir, f"{fid}.mp4")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return out
    pat = os.path.join(os.path.dirname(files[0]), f"{fid}_%02d.png")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
           "-framerate", str(fps), "-start_number", "0", "-i", pat,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    return out


def encode_clips(ffmpeg, per, out_dir, fps, workers, crf=20):
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(ffmpeg, fid, files, out_dir, fps, crf) for fid, files in per]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_clip, jobs, chunksize=4):
            done += 1
            if done % 100 == 0:
                print(f"[encode] clips {done}/{len(jobs)}", flush=True)
    print(f"[encode] {done} clips -> {out_dir}")


def _sheet(args):
    from PIL import Image
    fid, files, out_dir, cols = args
    out = os.path.join(out_dir, f"{fid}.jpg")
    if os.path.exists(out):
        return out
    ims = [Image.open(p).convert("RGB") for p in files]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.thumbnail((2400, 2400))
    sheet.save(out, quality=88)
    return out


def make_sheets(per, out_dir, workers, cols=4):
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(fid, files, out_dir, cols) for fid, files in per]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_sheet, jobs, chunksize=4):
            done += 1
            if done % 100 == 0:
                print(f"[sheet] {done}/{len(jobs)}", flush=True)
    print(f"[sheet] {done} sheets -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=22, help="playback fps")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--name", default="orbit")
    ap.add_argument("--start", type=int, default=None,
                    help="first frame number (default: the first rendered frame)")
    ap.add_argument("--no_clips", action="store_true")
    ap.add_argument("--no_sheets", action="store_true")
    ap.add_argument("--no_combined", action="store_true")
    args = ap.parse_args()

    ffmpeg = find_ffmpeg()
    print(f"[encode] ffmpeg = {ffmpeg}")
    frames_dir = os.path.join(args.out, "frames")
    per, multi = frame_list(frames_dir)
    if not per:
        raise SystemExit(f"no rendered frames in {frames_dir}")
    n_views = len(per[0][1])
    start = args.start if args.start is not None else int(per[0][0])
    print(f"[encode] {len(per)} frames x {n_views} views "
          f"(layout: {'turntable' if multi else 'sequence'})")

    if not args.no_combined:
        if multi:
            seq_dir = os.path.join(args.out, "seq")
            total = build_seq(per, seq_dir)
            print(f"[encode] sequence: {total} images")
            encode_all(ffmpeg, seq_dir,
                       os.path.join(args.out, f"{args.name}_all.mp4"),
                       args.fps)
        else:
            encode_seq_ffmpeg(ffmpeg, frames_dir,
                              os.path.join(args.out, f"{args.name}.mp4"),
                              args.fps, start)

    if multi and not args.no_clips:
        encode_clips(ffmpeg, per, os.path.join(args.out, "clips"),
                     args.fps, args.workers)

    if multi and not args.no_sheets:
        make_sheets(per, os.path.join(args.out, "sheets"), args.workers)


if __name__ == "__main__":
    main()
