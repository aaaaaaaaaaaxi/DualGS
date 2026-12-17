#
# Probe how a square (1:1) front camera frames one or more collected models.
#
# Two modes:
#
#   --solve   fit ONE camera on the gaussians of ALL the given models
#             (their union), so the camera covers every model and the models
#             can be rendered with the very same framing -- directly
#             comparable side by side.  The camera is written to
#             <out>/camera.json and can then be fed back into
#             render_front_video.py --camera_json.
#
#   --probe   (default) measure the framing of an existing camera (given with
#             --camera_json) on the given models: for every probe frame the
#             subject bbox, the margins to the frame border and whether the
#             subject is clipped are reported.  This is what decides whether a
#             camera can be reused or has to be re-fitted.
#
# Usage:
#   python scripts/probe_square_camera.py --solve \
#       -m trained_models/lilang_new_1f trained_models/lilang_new_100f \
#       --out renders/lilang_new_1f_100f_front_1to1
#
#   python scripts/probe_square_camera.py --probe \
#       --camera_json renders/lilang_new_all_front_1to1/camera.json \
#       -m trained_models/lilang_new_1f trained_models/lilang_new_100f \
#       --out renders/_probe
#
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene.gaussian_model import GaussianModel  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scripts.render_front_video import (  # noqa: E402
    dataset_camera,
    find_source_path,
    get_pipeline,
    load_cfg_args,
    load_ply_fast,
    make_camera,
    orientation_score,
    save_image,
    solve_square_camera,
    subject_bbox,
)

# frames spread over the whole range + the ones that were tightest in the
# already delivered reference render (wide sleeves / lowest subject)
DEFAULT_PROBE_FRAMES = [110, 187, 300, 500, 624, 700, 929, 999, 1100, 1300,
                         1400, 1530, 1600, 1800, 2000, 2100, 2218]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--models", nargs="+", required=True,
                    help="model directories (each with a ckt/ subdir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera_json", default=None,
                    help="camera to probe with (and to reuse for --solve)")
    ap.add_argument("--solve", action="store_true",
                    help="fit one camera on the union of all models")
    ap.add_argument("--probe", action="store_true",
                    help="measure the framing of --camera_json (the default mode)")
    ap.add_argument("--source_path", default=None)
    ap.add_argument("--cam_idx", type=int, default=1)
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fov", type=float, default=None)
    ap.add_argument("--margin", type=float, default=0.95)
    ap.add_argument("--frames", nargs="+", type=int, default=DEFAULT_PROBE_FRAMES)
    ap.add_argument("--stride", type=int, default=32,
                    help="sampling stride of the camera fit")
    args = ap.parse_args()

    ckt_dirs = [os.path.join(m, "ckt") for m in args.models]
    for c in ckt_dirs:
        if not os.path.isdir(c):
            raise SystemExit(f"no ckt dir: {c}")

    source_path = args.source_path
    if not source_path:
        source_path = find_source_path(args.models[0])
    if not source_path:
        raise SystemExit("no source_path -- pass --source_path")
    print(f"[info] source_path = {source_path}")

    info = dataset_camera(source_path, args.cam_idx)
    frames = sorted(f for f in args.frames
                    if all(os.path.exists(os.path.join(c, f"point_cloud_{f}.ply"))
                           for c in ckt_dirs))
    if not frames:
        raise SystemExit("none of the probe frames exist in every model")
    print(f"[info] probe frames: {frames}")

    os.makedirs(args.out, exist_ok=True)

    # ------------------------------------------------------------------ solve
    if args.solve:
        width = args.width
        height = args.height
        fov_deg = args.fov
        fixed = None
        if args.camera_json:
            prev = json.load(open(args.camera_json))
            fixed = (prev["pullback"], prev["yaw_deg"], prev["pitch_deg"])
            width = int(prev.get("width", width))
            height = int(prev.get("height", height))
            if fov_deg is None and "fov_y" in prev:
                fov_deg = math.degrees(float(prev["fov_y"]))
        if fov_deg is None:
            fov_deg = 45.0

        # fit on the union of all the models
        all_frames = sorted(
            f for f in range(min(frames), max(frames) + 1)
            if all(os.path.exists(os.path.join(c, f"point_cloud_{f}.ply"))
                   for c in ckt_dirs)
        )
        print(f"[info] fitting on {len(all_frames)} frames x {len(ckt_dirs)} models")
        R, T, fov_x, fov_y, meta = solve_square_camera(
            all_frames, ckt_dirs, info, width, height, fov_deg,
            margin=args.margin, stride=args.stride, fixed=fixed,
        )
        meta["cam_idx"] = args.cam_idx
        meta["models"] = [os.path.abspath(m) for m in args.models]
        out_json = os.path.join(args.out, "camera.json")
        json.dump(meta, open(out_json, "w"), indent=2)
        print(f"[info] wrote {out_json}")
        print(json.dumps(meta, indent=2))
        return 0

    # ------------------------------------------------------------------ probe
    if not args.camera_json:
        raise SystemExit("--probe needs --camera_json")
    prev = json.load(open(args.camera_json))
    width = int(prev.get("width", args.width))
    height = int(prev.get("height", args.height))
    fov_deg = args.fov if args.fov is not None else math.degrees(float(prev["fov_y"]))
    fixed = (prev["pullback"], prev["yaw_deg"], prev["pitch_deg"])
    print(f"[info] probing with {args.camera_json}: pullback={fixed[0]:.4f} "
          f"yaw={fixed[1]:+.4f} pitch={fixed[2]:+.4f} {width}x{height} fov={fov_deg:.2f}")

    R, T, fov_x, fov_y, meta = solve_square_camera(
        frames, ckt_dirs, info, width, height, fov_deg, fixed=fixed
    )
    cam = make_camera(R, T, fov_x, fov_y, width, height, name=info.image_name)

    pipe = get_pipeline()
    white_bg = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    sh_degree = int(load_cfg_args(args.models[0]).get("sh_degree", 3))
    gaussians = GaussianModel(sh_degree)

    summary = {}
    for model, ckt in zip(args.models, ckt_dirs):
        name = os.path.basename(model.rstrip("/"))
        model_out = os.path.join(args.out, name)
        os.makedirs(model_out, exist_ok=True)
        worst = {"L": (1e9, None), "R": (1e9, None), "T": (1e9, None), "B": (1e9, None)}
        clipped = []
        print(f"\n=== {name} ===", flush=True)
        for f in frames:
            load_ply_fast(gaussians, os.path.join(ckt, f"point_cloud_{f}.ply"))
            with torch.no_grad():
                image = render(cam, gaussians, pipe, white_bg)["render"]
            path = os.path.join(model_out, f"{f:05d}.png")
            save_image(image, path)
            x0, x1, y0, y1 = subject_bbox(path)
            if x0 is None:
                print(f"[probe] {name} {f}: EMPTY")
                clipped.append(f)
                continue
            margins = {"L": x0, "R": width - 1 - x1, "T": y0, "B": height - 1 - y1}
            for k, v in margins.items():
                if v < worst[k][0]:
                    worst[k] = (v, f)
            inside = all(v > 0 for v in margins.values())
            if not inside:
                clipped.append(f)
            up = orientation_score(path)
            print(f"[probe] {name} {f}: bbox x[{x0},{x1}] y[{y0},{y1}] "
                  f"margins L{margins['L']} R{margins['R']} T{margins['T']} B{margins['B']} "
                  f"inside={inside} head_up={None if up is None else round(up, 1)}",
                  flush=True)
        summary[name] = {
            "worst_margins": {k: {"px": int(v[0]), "frame": v[1]} for k, v in worst.items()},
            "clipped_frames": clipped,
            "ok": not clipped,
        }
        print(f"[probe] {name}: worst margins " +
              " ".join(f"{k}={int(v[0])}@{v[1]}" for k, v in worst.items()) +
              f"  clipped={len(clipped)}")

    out_json = os.path.join(args.out, "probe_summary.json")
    json.dump(summary, open(out_json, "w"), indent=2)
    print(f"\n[info] wrote {out_json}")
    all_ok = all(v["ok"] for v in summary.values())
    print(f"[probe] RESULT: {'OK -- camera fits every model' if all_ok else 'CLIPPING -- a new camera is needed'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
