#
# Turntable ("orbit") renderer for a DualGS per-frame point-cloud sequence.
#
#   trained_models/<model>/ckt/point_cloud_<frame>.ply  ->  <out>/frames/<frame>_<view>.png
#
# Camera: a horizontal turntable around the SUBJECT'S OWN CENTRE.
#
#   * the orbit centre is solved once from the real gaussian positions of the
#     whole range and then NEVER changes -- not between the views of one frame,
#     not between frames, not between jobs (it is written to camera.json and
#     every job re-uses the same file),
#   * the camera always sits in the horizontal plane through that centre, i.e.
#     it orbits at a constant height and the optical axis is horizontal,
#   * view 0 is the FRONT view: the azimuth 0 direction is the direction from
#     the centre towards the capture rig's own eye-level front camera
#     (camera index 1), so view 0 reproduces the capture viewpoint,
#   * the orbit radius is solved so that the WHOLE BODY fits inside the 1:1
#     frame at EVERY azimuth (a dense sweep, not just the rendered angles) and
#     in EVERY frame, with a safety border.
#
# Two modes:
#   --mode sequence   ONE camera per source frame: the camera keeps orbiting
#                     while the sequence plays, advancing by --angle_per_frame
#                     (default 1 deg) per source frame.  Frame --angle_origin
#                     is the FRONT view.  Output: <out>/frames/<frame>.png
#   --mode turntable  N cameras per source frame (a full 360 deg loop that
#                     repeats for every frame).  Output:
#                     <out>/frames/<frame>_<view>.png
#
# Usage:
#   python scripts/render_orbit.py -m <model_path> -st 110 -e 2219 \
#          --out <out_dir> [--mode sequence] [--angle_per_frame 1.0] \
#          [--width 1536] [--height 1536] [--fov 40] [--margin 0.92]
#
# The camera can be solved once and reused:
#   python scripts/render_orbit.py ... --solve_only     # writes camera.json
#   python scripts/render_orbit.py ... --camera_json <camera.json>
#

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torchvision
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene.gaussian_model import GaussianModel  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scripts.render_front_video import (  # noqa: E402
    dataset_camera,
    get_pipeline,
    load_cfg_args,
    load_ply_fast,
    make_camera,
    read_ply_header,
)


# --------------------------------------------------------------------------- #
# PLY sampling
# --------------------------------------------------------------------------- #
def sample_ply_xyz(path: str, stride: int = 16):
    """(n, 3) float32 subsample of the gaussian centres, read through a memmap.

    Only every `stride`-th row is touched, so the kernel reads ~1/stride of the
    file instead of the whole 65 MB.
    """
    header_len, n, props = read_ply_header(path)
    if stride <= 1:
        idx = slice(None)
    else:
        idx = slice(None, None, stride)
    mm = np.memmap(path, dtype=np.float32, mode="r", offset=header_len,
                   shape=(n, len(props)))
    out = np.array(mm[idx, 0:3], dtype=np.float32)
    del mm
    return out


# --------------------------------------------------------------------------- #
# Orbit geometry
# --------------------------------------------------------------------------- #
def orbit_basis(C, up, front):
    """Right-handed frame (e1, e2, e3) centred on the orbit centre.

    e1 = front direction (towards the rig's front camera, horizontal)
    e2 = world up
    e3 = e1 x e2   (so e1 x e2 = e3 -> right handed)
    """
    e2 = up / np.linalg.norm(up)
    f = front - (front @ e2) * e2          # horizontal part of the front dir
    n = np.linalg.norm(f)
    if n < 1e-6:
        raise ValueError("front direction is parallel to up")
    e1 = f / n
    e3 = np.cross(e1, e2)
    e3 /= np.linalg.norm(e3)
    return e1, e2, e3


def to_local(points, C, e1, e2, e3):
    """World points -> (a, b, c) in the orbit frame, relative to the centre."""
    d = points - C
    return d @ e1, d @ e2, d @ e3


def required_radius(a, b, c, theta, tx, ty, margin):
    """Smallest orbit radius R for which every point is inside the frame.

    For a camera at C + R * dir(theta) looking at C:
        depth = R - (a cos + c sin),  x_ndc = (a sin - c cos) / (depth * tx)
        y_ndc = -b / (depth * ty)
    The constraint |x_ndc| <= margin and |y_ndc| <= margin is equivalent to
        R >= A + |B| / (margin * tx)   and   R >= A + |b| / (margin * ty)
    with A = a cos + c sin and B = a sin - c cos, so the required radius has a
    closed form -- no bisection needed.
    """
    ct, st = math.cos(theta), math.sin(theta)
    A = a * ct + c * st
    B = a * st - c * ct
    rx = A + np.abs(B) / (margin * tx)
    ry = A + np.abs(b) / (margin * ty)
    return float(max(rx.max(), ry.max()))


def pose_for_angle(meta, angle_deg):
    """(R, T) of the orbit camera at the given azimuth (degrees)."""
    C = np.asarray(meta["center"])
    e1 = np.asarray(meta["front"])
    e2 = np.asarray(meta["up"])
    e3 = np.asarray(meta["side"])
    rad = meta["radius"]
    th = math.radians(angle_deg)
    d = math.cos(th) * e1 + math.sin(th) * e3
    cam_pos = C + rad * d
    forward = -d
    right = np.cross(forward, e2)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    Rm = np.stack([right, down, forward], axis=1)
    T = -Rm.T @ cam_pos
    return Rm, T


def frame_angles(meta, frame):
    """The azimuths rendered for one source frame."""
    mode = meta.get("mode", "sequence")
    if mode == "turntable":
        return [v["angle_deg"] for v in meta["views"]]
    origin = meta.get("angle_origin", 0)
    per = meta.get("angle_per_frame", 1.0)
    start = meta.get("start_deg", 0.0)
    return [start + (frame - origin) * per]


def solve_orbit(frames, ckt_dir, cam0, width, height, fov_y_deg, margin,
                n_views, start_deg, sweep_deg=1.0, fit_stride=256,
                verbose=True, mode="sequence", angle_per_frame=1.0,
                angle_origin=None, up_mode="world", points_cache=None):
    """Solve the turntable: centre, radius, and the per-view camera poses."""
    R0, T0 = cam0.R, cam0.T
    C0 = -R0 @ T0                       # rig front camera position
    if up_mode == "world":
        # The rig's own up axis is tilted by ~2.45 deg (the front camera looks
        # slightly down), so using it as the orbit axis would tilt the whole
        # turntable: the camera height would drift by +-0.2 m and the performer
        # would appear to lean by 2.45 deg.  The performer's body is aligned
        # with the world Y axis (the floor sits at y = -0.96), so that is the
        # orbit axis.
        up = np.array([0.0, 1.0, 0.0])
    else:
        up = -R0[:, 1]                   # world up (the rig's camera down axis)
        up = up / np.linalg.norm(up)

    # ---- one sampling pass over the whole range -------------------------- #
    # The union AABB centre is a bad orbit centre: the performer moves around
    # the stage, so the union centre can sit a metre away from where she
    # actually is in a given frame and the turntable would show her off to
    # the side.  The median of the per-frame centres is robust to that.
    centres = []
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    samples = []
    if points_cache and os.path.exists(points_cache):
        samples = list(np.load(points_cache, allow_pickle=True))
        print(f"[info] loaded cached samples {points_cache} "
              f"({sum(s.shape[0] for s in samples)} points)", flush=True)
        for p in samples:
            centres.append((p.min(0) + p.max(0)) / 2.0)
            lo = np.minimum(lo, p.min(0))
            hi = np.maximum(hi, p.max(0))
    else:
        for i, f in enumerate(frames):
            p = sample_ply_xyz(os.path.join(ckt_dir, f"point_cloud_{f}.ply"), fit_stride)
            centres.append((p.min(0) + p.max(0)) / 2.0)
            lo = np.minimum(lo, p.min(0))
            hi = np.maximum(hi, p.max(0))
            samples.append(p)
            if verbose and (i + 1) % 200 == 0:
                print(f"[info] sampled {i + 1}/{len(frames)} frames "
                      f"({sum(s.shape[0] for s in samples)} points)", flush=True)
        if points_cache:
            np.save(points_cache, np.asarray(samples, dtype=object))
            print(f"[info] cached samples -> {points_cache}", flush=True)
    centres = np.asarray(centres)
    C = np.median(centres, axis=0)

    # ---- the front direction: towards the rig's front camera -------------- #
    front = C0 - C
    front = front - (front @ up) * up
    front = front / np.linalg.norm(front)
    e1, e2, e3 = orbit_basis(C, up, front)

    # ---- the radius: fit the WHOLE body at EVERY azimuth ----------------- #
    # A dense sweep (1 deg) instead of only the rendered angles, because the
    # silhouette of a person with wide sleeves is not symmetric.
    n_sweep = max(36, int(round(360.0 / sweep_deg)))
    sweep = np.linspace(0.0, 2.0 * math.pi, n_sweep, endpoint=False)

    ty = math.tan(math.radians(fov_y_deg) / 2.0)
    tx = ty * (width / height)

    P = np.concatenate(samples, 0)
    del samples
    a, b, c = to_local(P, C, e1, e2, e3)
    del P
    print(f"[info] fit point set: {a.shape[0]} points", flush=True)

    R = 0.0
    worst_az = 0.0
    for j, th in enumerate(sweep):
        r = required_radius(a, b, c, th, tx, ty, margin)
        if r > R:
            R = r
            worst_az = float(th)
        if verbose and (j + 1) % 90 == 0:
            print(f"[info] radius sweep {j + 1}/{n_sweep} R={R:.4f} m", flush=True)
    print(f"[info] radius {R:.4f} m (worst azimuth {math.degrees(worst_az):.1f} deg)")
    del a, b, c

    # ---- the per-view cameras -------------------------------------------- #
    if mode == "turntable":
        views = []
        for k in range(n_views):
            th = math.radians(start_deg + k * 360.0 / n_views)
            d = math.cos(th) * e1 + math.sin(th) * e3
            cam_pos = C + R * d
            forward = -d
            right = np.cross(forward, e2)
            right /= np.linalg.norm(right)
            down = np.cross(forward, right)
            Rm = np.stack([right, down, forward], axis=1)
            T = -Rm.T @ cam_pos
            views.append({
                "index": k,
                "angle_deg": start_deg + k * 360.0 / n_views,
                "R": Rm.tolist(),
                "T": T.tolist(),
                "camera_position": cam_pos.tolist(),
            })
    else:
        views = []

    meta = {
        "mode": mode,
        "up_mode": up_mode,
        "center": C.tolist(),
        "radius": R,
        "up": e2.tolist(),
        "front": e1.tolist(),
        "side": e3.tolist(),
        "front_angle_deg": start_deg,
        "n_views": n_views,
        "angle_per_frame": angle_per_frame,
        "angle_origin": int(frames[0] if angle_origin is None else angle_origin),
        "start_deg": start_deg,
        "width": width,
        "height": height,
        "fov_x": 2.0 * math.atan(tx),
        "fov_y": 2.0 * math.atan(ty),
        "margin": margin,
        "fit_stride": fit_stride,
        "union_bbox": {"min": lo.tolist(), "max": hi.tolist()},
        "per_frame_centre_median": C.tolist(),
        "per_frame_centre_spread": {
            "x": [float(centres[:, 0].min()), float(centres[:, 0].max())],
            "y": [float(centres[:, 1].min()), float(centres[:, 1].max())],
            "z": [float(centres[:, 2].min()), float(centres[:, 2].max())],
        },
        "rig_cam_position": C0.tolist(),
        "views": views,
    }
    return meta


def verify_frames(frames, ckt_dir, meta, stride=16, verbose=True,
                  angles="used", sweep_deg=5.0):
    """Per frame check: is the whole body inside the frame in EVERY view?

    Uses a much denser point sample than the fit (the fit has to look at all
    frames at once, so it is coarse; this is the per frame safety net).

    angles="used"  -> only the azimuth(s) this frame is rendered with
    angles="all"   -> a dense sweep over the whole circle (every azimuth)

    Returns (worst_ndc, worst_frame, worst_view).
    """
    C = np.asarray(meta["center"])
    e1 = np.asarray(meta["front"])
    e2 = np.asarray(meta["up"])
    e3 = np.asarray(meta["side"])
    tx = math.tan(meta["fov_x"] / 2.0)
    ty = math.tan(meta["fov_y"] / 2.0)
    R = meta["radius"]

    sweep = None
    if angles == "all":
        n = max(36, int(round(360.0 / sweep_deg)))
        sweep = list(np.linspace(0.0, 360.0, n, endpoint=False))

    worst = -1.0
    worst_frame = None
    worst_view = None
    for i, f in enumerate(frames):
        p = sample_ply_xyz(os.path.join(ckt_dir, f"point_cloud_{f}.ply"), stride)
        a, b, c = to_local(p, C, e1, e2, e3)
        used = frame_angles(meta, f) if sweep is None else sweep
        for vi, ang in enumerate(used):
            th = math.radians(ang)
            ct, st = math.cos(th), math.sin(th)
            depth = R - (a * ct + c * st)
            if depth.min() <= 0.05:
                w = 99.0
            else:
                nx = (a * st - c * ct) / (depth * tx)
                ny = -b / (depth * ty)
                w = float(max(np.abs(nx).max(), np.abs(ny).max()))
            if w > worst:
                worst = w
                worst_frame = int(f)
                worst_view = vi
        if verbose and (i + 1) % 200 == 0:
            print(f"[verify] {i + 1}/{len(frames)} worst_ndc={worst:.4f}", flush=True)
    return worst, worst_frame, worst_view


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("-st", "--frame_st", type=int, default=110)
    ap.add_argument("-e", "--frame_ed", type=int, default=2219, help="exclusive")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cam_idx", type=int, default=1)
    ap.add_argument("--n_views", type=int, default=12)
    ap.add_argument("--mode", choices=["sequence", "turntable"], default="sequence",
                    help="sequence: one camera per source frame (the camera keeps "
                         "orbiting while the sequence plays); turntable: a full "
                         "360 deg loop per source frame")
    ap.add_argument("--angle_per_frame", type=float, default=1.0,
                    help="sequence mode: camera rotation per source frame (deg)")
    ap.add_argument("--angle_origin", type=int, default=None,
                    help="sequence mode: the frame that is the FRONT view "
                         "(default: the first frame of the range)")
    ap.add_argument("--start_deg", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fov", type=float, default=40.0, help="vertical fov in degrees")
    ap.add_argument("--margin", type=float, default=0.93,
                    help="max allowed |ndc| (0.93 = 7%% border)")
    ap.add_argument("--fit_stride", type=int, default=256)
    ap.add_argument("--up_mode", choices=["world", "rig"], default="world",
                    help="world: orbit around the world Y axis (the camera "
                         "height is then exactly constant); rig: use the rig "
                         "camera's own up axis (tilted by ~2.5 deg)")
    ap.add_argument("--points_cache", default=None,
                    help="npz file with the sampled gaussian centres, reused "
                         "between solves")
    ap.add_argument("--verify_stride", type=int, default=16)
    ap.add_argument("--no_verify", action="store_true")
    ap.add_argument("--verify_angles", choices=["used", "all"], default="used",
                    help="used: only the azimuth each frame is rendered with; "
                         "all: a dense sweep over the whole circle")
    ap.add_argument("--camera_json", default=None,
                    help="reuse a solved camera instead of solving it again")
    ap.add_argument("--solve_only", action="store_true",
                    help="only solve the camera and write camera.json")
    ap.add_argument("--frame_stride", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg_args(args.model_path)
    source_path = cfg.get("source_path")
    sh_degree = int(cfg.get("sh_degree", 3))
    ckt_dir = os.path.join(args.model_path, "ckt")
    out_dir = args.out or os.path.join(args.model_path, "render_orbit")
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    cam_path = os.path.join(out_dir, "camera.json")

    pipe = get_pipeline()

    frames = [
        f for f in range(args.frame_st, args.frame_ed)
        if os.path.exists(os.path.join(ckt_dir, f"point_cloud_{f}.ply"))
    ]
    if args.frame_stride > 1:
        frames = frames[::args.frame_stride]
    if not frames:
        raise SystemExit(f"no point_cloud_*.ply found in {ckt_dir}")
    print(f"[info] {len(frames)} frames: {frames[0]}..{frames[-1]}", flush=True)

    # ---------------- the camera ---------------- #
    if args.camera_json:
        meta = json.load(open(args.camera_json))
        print(f"[info] loaded solved camera from {args.camera_json}")
        if args.width and args.height and (
                args.width != meta.get("width") or args.height != meta.get("height")):
            # the framing only depends on the fov and the aspect ratio, so a
            # different pixel size re-uses the same pose -- only the raster
            # resolution changes.
            print(f"[info] resolution {meta.get('width')}x{meta.get('height')} "
                  f"-> {args.width}x{args.height} (same pose)")
            meta["width"] = args.width
            meta["height"] = args.height
    else:
        info = dataset_camera(source_path, args.cam_idx)
        meta = solve_orbit(
            frames, ckt_dir, info, args.width, args.height, args.fov,
            args.margin, args.n_views, args.start_deg, fit_stride=args.fit_stride,
            mode=args.mode, angle_per_frame=args.angle_per_frame,
            angle_origin=args.angle_origin, up_mode=args.up_mode,
            points_cache=args.points_cache,
        )
        json.dump(meta, open(cam_path, "w"), indent=2)
        print(f"[info] orbit camera solved -> {cam_path}")
        print(f"[info]   centre  = {np.round(meta['center'], 4).tolist()}")
        print(f"[info]   radius  = {meta['radius']:.4f} m")
        print(f"[info]   front   = {np.round(meta['front'], 4).tolist()}  "
              f"up = {np.round(meta['up'], 4).tolist()}")
        print(f"[info]   mode    = {meta['mode']}  "
              f"{meta['n_views']} views/frame"
              + (f", {meta['angle_per_frame']} deg/frame from frame "
                 f"{meta['angle_origin']}" if meta["mode"] == "sequence" else ""))
        print(f"[info]   size    = {meta['width']}x{meta['height']}  fov="
              f"{math.degrees(meta['fov_y']):.1f} deg")

    if args.solve_only:
        if not args.no_verify:
            worst, wf, wv = verify_frames(
                frames, ckt_dir, meta, stride=args.verify_stride,
                angles=args.verify_angles,
            )
            print(f"[verify] worst |ndc| over all frames/views = {worst:.4f} "
                  f"(frame {wf}, view {wv})  margin={meta['margin']}")
            meta["verified_worst_ndc"] = worst
            meta["verified_worst_frame"] = wf
            meta["verified_worst_view"] = wv
            vpath = os.path.join(out_dir, f"verify_{args.frame_st}_{args.frame_ed - 1}.json")
            json.dump(meta, open(vpath, "w"), indent=2)
            print(f"[verify] report -> {vpath}")
            if worst > meta["margin"]:
                print("[verify] WARNING: the subject does NOT fit -- "
                      "increase the radius", flush=True)
        print("[done] solve only")
        return

    # ---------------- render ---------------- #
    white_bg = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    mode = meta.get("mode", "sequence")

    def cam_for(angle_deg, tag):
        R, T = pose_for_angle(meta, angle_deg)
        return make_camera(
            R, T, meta["fov_x"], meta["fov_y"], meta["width"], meta["height"],
            name=tag,
        )

    gaussians = GaussianModel(sh_degree)
    n_done = 0
    manifest = open(os.path.join(out_dir, f"angles_{args.frame_st}_{args.frame_ed - 1}.csv"), "w")
    manifest.write("frame,angle_deg,camera_x,camera_y,camera_z\n")
    for i, f in enumerate(frames):
        angles = frame_angles(meta, f)
        cams = [cam_for(a, f"orbit_{a:.0f}deg") for a in angles]
        load_ply_fast(gaussians, os.path.join(ckt_dir, f"point_cloud_{f}.ply"))
        with torch.no_grad():
            for k, (cam, a) in enumerate(zip(cams, angles)):
                image = render(cam, gaussians, pipe, white_bg)["render"]
                if mode == "turntable":
                    path = os.path.join(frames_dir, f"{f:05d}_{k:02d}.png")
                else:
                    path = os.path.join(frames_dir, f"{f:05d}.png")
                if args.overwrite or not os.path.exists(path):
                    torchvision.utils.save_image(image.clamp(0.0, 1.0), path)
        cp = -np.asarray(cams[0].R) @ np.asarray(cams[0].T)
        manifest.write(f"{f},{angles[0]:.4f},{cp[0]:.6f},{cp[1]:.6f},{cp[2]:.6f}\n")
        n_done += 1
        if (i + 1) % 10 == 0 or i == 0:
            print(f"[info] rendered {i + 1}/{len(frames)} (frame {f}, "
                  f"angle {angles[0]:.1f} deg)", flush=True)
    manifest.close()

    print(f"[done] {n_done} frames -> {frames_dir}")


if __name__ == "__main__":
    main()
