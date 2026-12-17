#
# Render the FRONT view of a DualGS per-frame point cloud sequence as PNGs,
# using the renderer's own code path (scene loader + CUDA rasteriser).
#
#   trained_models/<model>/ckt/point_cloud_<frame>.ply  ->  frames/<frame>.png
#
# The camera is FIXED for the whole range (the capture rig is static, so the
# front camera's pose is identical in every frame) and the background is white.
#
# Two front-camera modes:
#   --cam dataset    the rig's own eye-level front camera (index 1 by default),
#                    with the dataset's real intrinsics/extrinsics.
#   --cam supersplat a synthetic front camera framed on the point cloud's
#                    bound, following the local supersplat reference
#                    (capture-portrait.cjs: focus on bound centre, azimuth 0
#                    = camera on +Z, distance 1.35x the fit distance, fov 45).
#                    Computed once from the union bound of the whole range so
#                    the camera never moves between frames.
#   --cam portrait   the rig's front camera pulled back along its optical axis
#                    until the whole body fits a tall frame.
#   --cam square     the rig's front camera pulled back AND re-aimed (pan /
#                    tilt) until the whole body fits a 1:1 frame and sits in
#                    the middle of it.  Solved from the real gaussian
#                    positions of every frame in the range.
#
# Usage:
#   python scripts/render_front_video.py -m <model_path> -st 870 -e 1001 \
#          --out <out_dir> [--cam dataset] [--cam_idx 1] [--fps 30]
#

import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torchvision
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene.gaussian_model import GaussianModel  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene.dataset_readers import readCamerasFromTransforms  # noqa: E402


# --------------------------------------------------------------------------- #
# PLY I/O
# --------------------------------------------------------------------------- #
def read_ply_header(path):
    """(header_len, n_vertices, [prop names]) of a binary little endian PLY."""
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            line = f.readline()
            if not line:
                raise ValueError(f"malformed ply header: {path}")
            header += line
        text = header.decode("ascii")
    n = int(re.search(r"element vertex (\d+)", text).group(1))
    props = [ln.split()[-1] for ln in text.splitlines() if ln.startswith("property")]
    return len(header), n, props


def load_ply_fast(model: GaussianModel, path: str):
    """Load a 3DGS PLY into a GaussianModel.

    Same field layout as scene/gaussian_model.py::load_ply, but reads the binary
    blob with numpy.fromfile instead of plyfile -- roughly 10x faster on these
    65 MB per-frame files.
    """
    header_len, n, props = read_ply_header(path)
    with open(path, "rb") as f:
        f.seek(header_len)
        data = np.fromfile(f, dtype=np.float32, count=n * len(props))
    if data.size != n * len(props):
        raise ValueError(f"truncated ply: {path}")
    data = data.reshape(n, len(props))

    def col(name):
        return data[:, props.index(name)]

    xyz = np.stack((col("x"), col("y"), col("z")), axis=1)
    features_dc = np.stack((col("f_dc_0"), col("f_dc_1"), col("f_dc_2")), axis=1)[:, :, None]

    rest_names = sorted(
        [p for p in props if p.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1])
    )
    assert len(rest_names) == 3 * (model.max_sh_degree + 1) ** 2 - 3, "unexpected sh degree"
    features_extra = data[:, [props.index(p) for p in rest_names]].reshape(
        (n, 3, (model.max_sh_degree + 1) ** 2 - 1)
    )

    scale_names = sorted(
        [p for p in props if p.startswith("scale_")], key=lambda s: int(s.split("_")[-1])
    )
    scales = data[:, [props.index(p) for p in scale_names]]
    rot_names = sorted(
        [p for p in props if p.startswith("rot")], key=lambda s: int(s.split("_")[-1])
    )
    rots = data[:, [props.index(p) for p in rot_names]]

    dev = "cuda"
    model._xyz = torch.nn.Parameter(
        torch.tensor(xyz, dtype=torch.float, device=dev).requires_grad_(True)
    )
    model.last_frame_points = model._xyz.shape[0]
    model._features_dc = torch.nn.Parameter(
        torch.tensor(features_dc, dtype=torch.float, device=dev)
        .transpose(1, 2).contiguous().requires_grad_(True)
    )
    model._features_rest = torch.nn.Parameter(
        torch.tensor(features_extra, dtype=torch.float, device=dev)
        .transpose(1, 2).contiguous().requires_grad_(True)
    )
    model._opacity = torch.nn.Parameter(
        torch.tensor(col("opacity")[:, None], dtype=torch.float, device=dev).requires_grad_(True)
    )
    model._scaling = torch.nn.Parameter(
        torch.tensor(scales, dtype=torch.float, device=dev).requires_grad_(True)
    )
    model._rotation = torch.nn.Parameter(
        torch.tensor(rots, dtype=torch.float, device=dev).requires_grad_(True)
    )
    model.max_radii2D = torch.zeros((model._xyz.shape[0]), device=dev)
    model.active_sh_degree = model.max_sh_degree
    model.raw_xyz = model._xyz.clone().detach().requires_grad_(False)
    model.raw_rot = model._rotation.clone().detach().requires_grad_(False)
    return model


def ply_xyz_bounds(path: str):
    """(min, max) of the gaussian centres."""
    header_len, n, props = read_ply_header(path)
    with open(path, "rb") as f:
        f.seek(header_len)
        data = np.fromfile(f, dtype=np.float32, count=n * len(props)).reshape(n, len(props))
    xyz = data[:, [props.index("x"), props.index("y"), props.index("z")]]
    return xyz.min(axis=0), xyz.max(axis=0)


def sample_ply_points(path: str, stride: int = 16):
    """A subsample of the gaussian centres, for camera fitting."""
    header_len, n, props = read_ply_header(path)
    with open(path, "rb") as f:
        f.seek(header_len)
        data = np.fromfile(f, dtype=np.float32, count=n * len(props)).reshape(n, len(props))
    xyz = data[:, [props.index("x"), props.index("y"), props.index("z")]][::stride]
    return xyz


# --------------------------------------------------------------------------- #
# Cameras
# --------------------------------------------------------------------------- #
def dataset_camera(source_path, cam_idx):
    """The rig's own camera, straight from the dataset loader (no images read)."""
    infos = readCamerasFromTransforms(
        source_path, "transforms.json", True, ".png", load_frame_id=-1, no_image=True
    )
    info = infos[cam_idx]
    return info


def supersplat_front_camera(bmin, bmax, width, height, fov_deg, distance_factor):
    """Synthetic front camera, supersplat style.

    focal point = bound centre, camera on +Z (azimuth 0), elevation 0, distance
    = distance_factor * sceneRadius / sin(fov/2) -- the same orbit-unit
    convention supersplat's setDistance() uses.
    """
    bmin = np.asarray(bmin, dtype=np.float64)
    bmax = np.asarray(bmax, dtype=np.float64)
    half_extents = (bmax - bmin) / 2.0
    focal_point = (bmax + bmin) / 2.0
    scene_radius = float(np.linalg.norm(half_extents))

    fov = math.radians(fov_deg)
    dist = distance_factor * scene_radius / math.sin(fov * 0.5)
    camera_pos = focal_point + np.array([0.0, 0.0, dist])

    # look at the focal point, +Y up
    forward = focal_point - camera_pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)

    R = np.stack([right, down, forward], axis=1)  # columns: right, down, forward
    T = -R.T @ camera_pos

    fov_y = math.radians(fov_deg)
    fov_x = 2.0 * math.atan(math.tan(fov_y * 0.5) * (width / height))
    return R, T, fov_x, fov_y, camera_pos, focal_point, scene_radius


def make_camera(R, T, fov_x, fov_y, width, height, name="front"):
    return Camera(
        colmap_id=0,
        R=R,
        T=T,
        FoVx=fov_x,
        FoVy=fov_y,
        image=None,
        gt_alpha_mask=None,
        image_name=name,
        uid=0,
        data_device="cuda",
        no_image=True,
        w=width,
        h=height,
    )


def pullback_for_full_body(frames, ckt_dir, cam0, width, height, fov_y_deg,
                           keep_vertical_fov=True, margin=0.95, stride=16):
    """Solve for how far to pull the rig camera back so the whole body fits.

    The rig viewpoint (position + orientation) is kept, so the subject is still
    seen from exactly the same direction and with the same perspective as the
    capture -- only the distance along the optical axis changes, and the
    vertical field of view is widened to the portrait aspect ratio.

    The fit uses the real gaussian positions of every frame (not the AABB
    corners): the AABB over-constrains the fit because the wide silk sleeves
    are never at their extremes in the same frame.

    Returns (R, T, fov_x, fov_y, distance, worst_ndc).
    """
    R, T = cam0.R, cam0.T
    center = -R @ T
    right, down, forward = R[:, 0], R[:, 1], R[:, 2]

    pts = []
    for f in frames:
        pts.append(sample_ply_points(os.path.join(ckt_dir, f"point_cloud_{f}.ply"), stride))
    pts = np.concatenate(pts, axis=0)

    aspect = width / height
    if keep_vertical_fov:
        ty = float(np.tan(fov_y_deg / 2.0))
    else:
        ty = float(np.tan(np.radians(fov_y_deg) / 2.0))
    tx = ty * aspect

    def worst_ndc(d):
        c = center - forward * d
        v = pts - c
        depth = v @ forward
        if depth.min() <= 0.05:
            return float("inf")
        nx = np.abs(v @ right) / (depth * tx)
        ny = np.abs(v @ down) / (depth * ty)
        return float(max(nx.max(), ny.max()))

    lo, hi = 0.05, 80.0
    for _ in range(45):
        mid = (lo + hi) / 2.0
        if worst_ndc(mid) <= margin:
            hi = mid
        else:
            lo = mid
    dist = hi

    cam_center = center - forward * dist
    T_new = -R.T @ cam_center
    fov_x = 2.0 * math.atan(tx)
    fov_y = 2.0 * math.atan(ty)
    return R, T_new, fov_x, fov_y, dist, worst_ndc(dist)


def _square_ndc(pc, a, b, d, tx, ty):
    """NDC bbox of a rig-frame point set for a pulled-back / re-aimed camera.

    `pc` holds rig-frame components (right, down, forward).  The camera basis
    expressed in the same components is

        right' = ( ca,         sa*sb,    -sa*cb )
        down'  = (  0,         cb,        sb     )
        fwd'   = ( sa,        -ca*sb,     ca*cb )

    with `a` = pan right, `b` = tilt up, `d` = pullback along the optical axis.
    """
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    x = pc[:, 0]
    y = pc[:, 1]
    z = pc[:, 2] + d
    xc = x * ca + y * (sa * sb) - z * (sa * cb)
    yc = y * cb + z * sb
    zc = x * sa - y * (ca * sb) + z * (ca * cb)
    if zc.min() <= 0.02:
        return None
    nx = xc / (zc * tx)
    ny = yc / (zc * ty)
    return nx.min(), nx.max(), ny.min(), ny.max()


def solve_square_camera(frames, ckt_dirs, cam0, width, height, fov_y_deg,
                        margin=0.95, stride=32, verbose=True, fixed=None):
    """Square (1:1) camera: the rig's front view, pulled back and re-aimed.

    The camera keeps the rig's viewpoint (same line of sight, same height) and
    is moved back along the optical axis until the subject's union bbox fits
    the square frame; it is then panned / tilted so the subject ends up
    centred.  The camera is identical for every frame.

    The fit uses the real gaussian positions of every frame (not the AABB
    corners): the AABB over-constrains the fit because the wide silk sleeves
    are never at their extremes in the same frame.

    `ckt_dirs` is a list of checkpoint directories: the gaussians of ALL of
    them are fitted together, so one camera covers every model and they can be
    rendered with the very same framing (directly comparable side by side).

    `fixed` = (pullback, yaw_deg, pitch_deg) bypasses the fit and builds the
    camera from those values -- used to render two models with the very same
    camera so that they are directly comparable.

    Returns (R, T, fov_x, fov_y, meta).
    """
    if isinstance(ckt_dirs, str):
        ckt_dirs = [ckt_dirs]
    R0, T0 = cam0.R, cam0.T
    C0 = -R0 @ T0
    right0, down0, fwd0 = R0[:, 0], R0[:, 1], R0[:, 2]

    ty = math.tan(math.radians(fov_y_deg) / 2.0)
    tx = ty * (width / height)

    if fixed is not None:
        d, yaw_deg, pitch_deg = fixed
        a = math.radians(yaw_deg)
        b = math.radians(pitch_deg)
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
        right = ca * right0 + sa * sb * down0 - sa * cb * fwd0
        down = cb * down0 + sb * fwd0
        fwd = sa * right0 - ca * sb * down0 + ca * cb * fwd0
        R = np.stack([right, down, fwd], axis=1)
        cam_center = C0 - fwd0 * d
        T = -R.T @ cam_center
        meta = {
            "mode": "square",
            "cam_idx": None,
            "pullback": d,
            "yaw_deg": yaw_deg,
            "pitch_deg": pitch_deg,
            "ndc_bbox": None,
            "worst_ndc": None,
            "width": width,
            "height": height,
            "fov_x": 2.0 * math.atan(tx),
            "fov_y": 2.0 * math.atan(ty),
            "camera_position": cam_center.tolist(),
            "fixed_camera": True,
            "probe_frames": sorted({int(frames[0]), int(frames[-1])}),
        }
        return R, T, 2.0 * math.atan(tx), 2.0 * math.atan(ty), meta

    pts = []
    frame_spread = []
    spread_frames = []
    for i, f in enumerate(frames):
        for ckt in ckt_dirs:
            p = sample_ply_points(os.path.join(ckt, f"point_cloud_{f}.ply"), stride)
            pts.append(p)
            # rig-frame horizontal spread of this frame (the silk sleeves decide it)
            q = ((p - C0.astype(p.dtype)) @ R0.astype(p.dtype))
            frame_spread.append(float(np.abs(q[:, 0]).max()))
            spread_frames.append(int(f))
        if verbose and (i + 1) % 200 == 0:
            print(f"[info] sampled {i + 1}/{len(frames)} frames", flush=True)
    P = np.concatenate(pts, 0)
    del pts
    # camera-frame components of every gaussian centre: right, down, forward
    # (row-vector form: pc[:, j] = (P - C0) . R0[:, j])
    pc = ((P - C0.astype(P.dtype)) @ R0.astype(P.dtype)).astype(np.float32)
    del P

    rng = np.random.default_rng(0)
    sub = rng.choice(pc.shape[0], size=min(2_000_000, pc.shape[0]), replace=False)
    q = pc[sub]

    a = b = 0.0
    d = 1.0
    for _ in range(5):
        # ---- centre the subject in the frame ------------------------------
        for _ in range(12):
            bb = _square_ndc(q, a, b, d, tx, ty)
            if bb is None:
                d += 0.5
                continue
            cx = (bb[0] + bb[1]) / 2.0
            cy = (bb[2] + bb[3]) / 2.0
            a += 0.5 * cx * tx       # subject right of centre -> pan right
            b -= 0.5 * cy * ty       # subject below centre -> tilt down
        # ---- pull back until the subject fits ---------------------------
        lo, hi = 0.05, 80.0
        for _ in range(34):
            mid = 0.5 * (lo + hi)
            bb = _square_ndc(q, a, b, mid, tx, ty)
            if bb is None:
                lo = mid
                continue
            ext = max((bb[1] - bb[0]) / 2.0, (bb[3] - bb[2]) / 2.0)
            if ext <= margin:
                hi = mid
            else:
                lo = mid
        d = hi

    # ---- final pass on the full point set --------------------------------
    for _ in range(8):
        bb = _square_ndc(pc, a, b, d, tx, ty)
        if bb is None:
            return None
        cx = (bb[0] + bb[1]) / 2.0
        cy = (bb[2] + bb[3]) / 2.0
        a += 0.6 * cx * tx
        b -= 0.6 * cy * ty
        d *= max((bb[1] - bb[0]) / 2.0, (bb[3] - bb[2]) / 2.0) / margin
    bb = _square_ndc(pc, a, b, d, tx, ty)

    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    right = ca * right0 + sa * sb * down0 - sa * cb * fwd0
    down = cb * down0 + sb * fwd0
    fwd = sa * right0 - ca * sb * down0 + ca * cb * fwd0
    R = np.stack([right, down, fwd], axis=1)

    # geometric sanity: the basis must stay right handed (right x down = fwd)
    # and the camera must not be upside down (world up = -down must point up).
    hand = np.cross(right, down) - fwd
    if np.linalg.norm(hand) > 1e-6:
        raise ValueError(f"camera basis is not right handed (err {np.linalg.norm(hand):.2e})")
    if np.linalg.det(R) < 0.999:
        raise ValueError(f"camera rotation is not a proper rotation (det {np.linalg.det(R):.6f})")
    world_up = -down
    if world_up[np.argmax(np.abs(world_up))] < 0:
        raise ValueError("camera is upside down")

    cam_center = C0 - fwd0 * d
    T = -R.T @ cam_center

    meta = {
        "mode": "square",
        "cam_idx": None,
        "pullback": d,
        "yaw_deg": math.degrees(a),
        "pitch_deg": math.degrees(b),
        "ndc_bbox": [float(v) for v in bb],
        "worst_ndc": float(max(abs(bb[0]), abs(bb[1]), abs(bb[2]), abs(bb[3]))),
        "width": width,
        "height": height,
        "fov_x": 2.0 * math.atan(tx),
        "fov_y": 2.0 * math.atan(ty),
        "camera_position": cam_center.tolist(),
        # frames that must be checked first: the one with the widest sleeves
        # plus the first and the last of the range
        "probe_frames": sorted({spread_frames[int(np.argmax(frame_spread))],
                                int(frames[0]), int(frames[-1])}),
    }
    return R, T, 2.0 * math.atan(tx), 2.0 * math.atan(ty), meta


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_cfg_args(model_path):
    cfg = {}
    path = os.path.join(model_path, "cfg_args")
    if not os.path.exists(path):
        return cfg
    raw = open(path).read().strip()
    raw = raw.replace("Namespace(", "", 1).rstrip(")")
    for item in raw.split(", "):
        if "=" not in item:
            continue
        k, v = (x.strip() for x in item.split("=", 1))
        if v.startswith(("'", '"')):
            cfg[k] = v.strip("'\"")
        elif v in ("True", "False"):
            cfg[k] = v == "True"
        else:
            try:
                cfg[k] = int(v)
            except ValueError:
                try:
                    cfg[k] = float(v)
                except ValueError:
                    cfg[k] = v
    return cfg


def find_source_path(model_path):
    """source_path of a collected batch model.

    A collected batch (lilang_new_1f, lilang_new_100f, ...) has no top-level
    cfg_args -- it is a directory of per-segment trainings.  Every segment
    carries one, and they all point at the same dataset, so the first one is
    good enough.
    """
    seg_dir = os.path.join(model_path, "segments")
    if not os.path.isdir(seg_dir):
        return None
    for name in sorted(os.listdir(seg_dir)):
        cfg = load_cfg_args(os.path.join(seg_dir, name))
        if cfg.get("source_path"):
            return cfg["source_path"]
    return None


def get_pipeline():
    class P:
        separate_sh = True
        convert_SHs_python = False
        compute_cov3D_python = False
        debug = False

    return P()


def save_image(tensor, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torchvision.utils.save_image(tensor.clamp(0.0, 1.0), path)


def rgba_from_two_renders(img_w, img_b):
    """Straight-alpha RGBA from a white-background and a black-background render.

    The rasteriser composites every pixel as (see cuda_rasterizer/forward.cu)

        out = S + T * bg

    where S is the accumulated colour and T the remaining transmittance.  The
    blending itself does not depend on bg, so the two renders share the very
    same S and T and therefore

        T = img_w - img_b          (bg = 1  minus  bg = 0)   -- per pixel,
                                                          -- identical in all
                                                          -- three channels
        a = 1 - T                  (accumulated opacity)
        C = S / a = img_b / a      (straight, i.e. non-premultiplied colour)

    and  C*a + bg*(1-a) reproduces the original render over any background.
    """
    t = (img_w - img_b).mean(dim=0, keepdim=True)      # (1, H, W)
    alpha = (1.0 - t).clamp(0.0, 1.0)                  # (1, H, W)
    color = img_b / alpha.clamp(min=1.0 / 255.0)       # (3, H, W)
    color = torch.where(alpha > (1.0 / 255.0), color, torch.zeros_like(color))
    return torch.cat([color, alpha], dim=0)            # (4, H, W)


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
    (alpha > 0.03) that is invisible against a white background.
    """
    if im.shape[2] == 4:
        a = im[..., 3:4].astype(np.float32) / 255.0
        comp = im[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a)
        return comp.sum(axis=2) < 720
    return im.sum(axis=2) < 720


def subject_bbox(path):
    """(x0, x1, y0, y1) of the subject pixels of a rendered frame."""
    im = load_frame(path)
    mask = subject_mask(im)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None, None, None
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def orientation_score(path):
    """Head-up check: the red robe is on top, the blue patterned hem at the
    bottom.  Only the central half of the subject is used, otherwise the wide
    white silk sleeves skew the top band.  Returns (R-B)top - (R-B)bottom:
    clearly negative for an upside-down render, clearly positive for a good
    one (a few frames are ambiguous, so this is only a coarse sanity check).
    """
    im = load_frame(path)
    mask = subject_mask(im)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    c0 = x0 + int(0.25 * w)
    c1 = x0 + int(0.75 * w)
    out = []
    for a, b in ((0.03, 0.18), (0.82, 0.97)):
        r0, r1 = y0 + int(a * h), y0 + int(b * h)
        sel = mask[r0:r1, c0:c1]
        if sel.sum() == 0:
            return None
        band = im[r0:r1, c0:c1][sel]
        out.append(float(band[:, 0].mean() - band[:, 2].mean()))
    return out[0] - out[1]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("-st", "--frame_st", type=int, default=870)
    ap.add_argument("-e", "--frame_ed", type=int, default=1001, help="exclusive")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cam", choices=["dataset", "supersplat", "portrait", "square"],
                    default="dataset")
    ap.add_argument("--cam_idx", type=int, default=1, help="front camera index in the rig")
    ap.add_argument("--width", type=int, default=0, help="0 = camera's own width")
    ap.add_argument("--height", type=int, default=0, help="0 = camera's own height")
    ap.add_argument("--fov", type=float, default=None,
                    help="supersplat/square mode: vertical fov in degrees "
                         "(default 45; with --camera_json the fov stored in the "
                         "json is used, so the framing is bit-identical)")
    ap.add_argument("--distance", type=float, default=1.35, help="supersplat mode: orbit distance")
    ap.add_argument("--margin", type=float, default=0.95,
                    help="portrait mode: max allowed |ndc| (0.95 = 5%% border)")
    ap.add_argument("--pullback", type=float, default=None,
                    help="square mode: use this pullback (m) instead of solving it")
    ap.add_argument("--yaw", type=float, default=None,
                    help="square mode: camera yaw in degrees (pan right positive)")
    ap.add_argument("--pitch", type=float, default=None,
                    help="square mode: camera pitch in degrees (tilt up positive)")
    ap.add_argument("--extra_ckt_dirs", nargs="*", default=[],
                    help="additional checkpoint directories: the square camera is "
                         "fitted on the gaussians of ALL of them, so one camera "
                         "covers every model and they stay comparable")
    ap.add_argument("--source_path", default=None,
                    help="dataset root (defaults to cfg_args.source_path, or to "
                         "the first segment's cfg_args for a collected batch)")
    ap.add_argument("--frame_stride", type=int, default=1,
                    help="render every Nth frame of the range")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--bounds_cache", default=None)
    ap.add_argument("--transparent", action="store_true",
                    help="write RGBA PNGs with a real alpha channel instead of "
                         "an opaque white background")
    ap.add_argument("--camera_json", default=None,
                    help="reuse the camera stored in a camera.json (e.g. from an "
                         "earlier render) so the framing is bit-identical")
    args = ap.parse_args()

    cfg = load_cfg_args(args.model_path)
    source_path = args.source_path or cfg.get("source_path") or find_source_path(args.model_path)
    if not source_path:
        raise SystemExit(
            f"no source_path found for {args.model_path} -- pass --source_path"
        )
    sh_degree = int(cfg.get("sh_degree", 3))
    ckt_dir = os.path.join(args.model_path, "ckt")
    # the square camera is fitted on the gaussians of every model given here,
    # so one camera covers all of them and they stay directly comparable
    ckt_dirs = [ckt_dir] + [d for d in args.extra_ckt_dirs if d]
    out_dir = args.out or os.path.join(
        args.model_path, f"render_front_{args.frame_st}_{args.frame_ed - 1}"
    )
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    pipe = get_pipeline()
    white_bg = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    black_bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    if args.transparent:
        print("[info] transparent mode: RGBA PNGs (white+black render -> alpha)")

    # ---------------- frames ---------------- #
    frames = [
        f
        for f in range(args.frame_st, args.frame_ed)
        if os.path.exists(os.path.join(ckt_dir, f"point_cloud_{f}.ply"))
    ]
    if args.frame_stride > 1:
        frames = frames[::args.frame_stride]
    if not frames:
        raise SystemExit(f"no point_cloud_*.ply found in {ckt_dir}")
    print(f"[info] {len(frames)} frames: {frames[0]}..{frames[-1]}")

    # ---------------- fixed camera ---------------- #
    if args.cam == "dataset":
        info = dataset_camera(source_path, args.cam_idx)
        width = args.width or info.width // 2
        height = args.height or info.height // 2
        R, T = info.R, info.T
        fov_x, fov_y = info.FovX, info.FovY
        cam = make_camera(R, T, fov_x, fov_y, width, height, name=info.image_name)
        print(
            f"[info] dataset camera #{args.cam_idx} ({info.image_name}) "
            f"{width}x{height} fov=({math.degrees(fov_x):.1f}, {math.degrees(fov_y):.1f}) deg"
        )
        cam_meta = {
            "mode": "dataset",
            "cam_idx": args.cam_idx,
            "width": width,
            "height": height,
            "fov_x": fov_x,
            "fov_y": fov_y,
        }
    elif args.cam == "portrait":
        # Same viewpoint as the rig's front camera, pulled back along its optical
        # axis until the whole body fits the portrait frame.
        info = dataset_camera(source_path, args.cam_idx)
        width = args.width or 1080
        height = args.height or 1440
        R, T, fov_x, fov_y, dist, worst = pullback_for_full_body(
            frames, ckt_dir, info, width, height, info.FovY, margin=args.margin
        )
        cam = make_camera(R, T, fov_x, fov_y, width, height, name=info.image_name)
        print(
            f"[info] portrait camera: rig cam#{args.cam_idx} pulled back {dist:.3f} "
            f"({width}x{height}) fov=({math.degrees(fov_x):.2f}, {math.degrees(fov_y):.2f}) deg "
            f"worst_ndc={worst:.3f}"
        )
        cam_meta = {
            "mode": "portrait",
            "cam_idx": args.cam_idx,
            "pullback": dist,
            "worst_ndc": worst,
            "width": width,
            "height": height,
            "fov_x": fov_x,
            "fov_y": fov_y,
        }
    elif args.cam == "square":
        # The rig's front camera, pulled back along its optical axis until the
        # whole body fits the square frame and re-aimed so the subject is
        # centred.  Fixed for every frame.
        info = dataset_camera(source_path, args.cam_idx)
        width = args.width or 1080
        height = args.height or 1080
        fixed = None
        fov_deg = args.fov
        if args.camera_json:
            # Reuse an already solved camera so the framing is bit-identical
            # to that earlier render (no re-fitting, no extra PLY passes).
            prev = json.load(open(args.camera_json))
            fixed = (prev["pullback"], prev["yaw_deg"], prev["pitch_deg"])
            width = int(prev.get("width", width))
            height = int(prev.get("height", height))
            if fov_deg is None and "fov_y" in prev:
                # take the fov from the stored camera: the framing is only
                # reproduced when the fov matches the one it was solved with
                fov_deg = math.degrees(float(prev["fov_y"]))
            print(f"[info] camera from {args.camera_json}: pullback={fixed[0]:.6f} "
                  f"yaw={fixed[1]:+.6f} pitch={fixed[2]:+.6f} {width}x{height} "
                  f"fov={fov_deg}")
        elif None not in (args.pullback, args.yaw, args.pitch):
            fixed = (args.pullback, args.yaw, args.pitch)
        elif any(v is not None for v in (args.pullback, args.yaw, args.pitch)):
            raise SystemExit("--pullback/--yaw/--pitch must be given together")
        if fov_deg is None:
            fov_deg = 45.0
        R, T, fov_x, fov_y, meta = solve_square_camera(
            frames, ckt_dirs, info, width, height, fov_deg, margin=args.margin,
            fixed=fixed
        )
        if args.camera_json:
            # keep the predicted bbox / probe frames of the original solve so
            # the framing check still runs
            for k in ("ndc_bbox", "worst_ndc", "probe_frames"):
                if k in prev:
                    meta[k] = prev[k]
        cam = make_camera(R, T, fov_x, fov_y, width, height, name=info.image_name)
        worst = meta["worst_ndc"]
        print(
            f"[info] square camera: rig cam#{args.cam_idx} pullback={meta['pullback']:.3f} m "
            f"yaw={meta['yaw_deg']:+.3f} deg pitch={meta['pitch_deg']:+.3f} deg "
            f"({width}x{height}) fov=({math.degrees(fov_x):.2f},{math.degrees(fov_y):.2f}) deg "
            f"worst_ndc={'n/a (fixed camera)' if worst is None else f'{worst:.4f}'}"
        )
        cam_meta = dict(meta, cam_idx=args.cam_idx)
    else:
        cache = args.bounds_cache or os.path.join(out_dir, "bounds.json")
        if os.path.exists(cache):
            d = json.load(open(cache))
            bmin, bmax = np.array(d["min"]), np.array(d["max"])
            print(f"[info] union bound from cache {cache}")
        else:
            lo = np.full(3, np.inf)
            hi = np.full(3, -np.inf)
            for i, f in enumerate(frames):
                mn, mx = ply_xyz_bounds(os.path.join(ckt_dir, f"point_cloud_{f}.ply"))
                lo, hi = np.minimum(lo, mn), np.maximum(hi, mx)
                if (i + 1) % 20 == 0:
                    print(f"[info] bounds {i + 1}/{len(frames)}", flush=True)
            bmin, bmax = lo, hi
            json.dump({"min": bmin.tolist(), "max": bmax.tolist()}, open(cache, "w"), indent=2)

        width = args.width or 1080
        height = args.height or 1920
        fov_deg = args.fov if args.fov is not None else 45.0
        R, T, fov_x, fov_y, cam_pos, focal, scene_radius = supersplat_front_camera(
            bmin, bmax, width, height, fov_deg, args.distance
        )
        cam = make_camera(R, T, fov_x, fov_y, width, height)
        print(
            f"[info] supersplat front camera pos={np.round(cam_pos, 4)} "
            f"target={np.round(focal, 4)} sceneRadius={scene_radius:.4f} "
            f"fov={fov_deg} dist={args.distance} {width}x{height}"
        )
        cam_meta = {
            "mode": "supersplat",
            "camera_position": cam_pos.tolist(),
            "focal_point": focal.tolist(),
            "scene_radius": scene_radius,
            "fov": fov_deg,
            "distance": args.distance,
            "width": width,
            "height": height,
        }

    json.dump(cam_meta, open(os.path.join(out_dir, "camera.json"), "w"), indent=2)

    # ---------------- render ---------------- #
    gaussians = GaussianModel(sh_degree)

    # probe frames (widest sleeves / first / last) are rendered first so a
    # broken framing is caught before the whole range is rendered
    W = int(cam_meta.get("width", 0) or 0)
    H = int(cam_meta.get("height", 0) or 0)
    probe = [f for f in cam_meta.get("probe_frames", []) if f in frames]
    order = probe + [f for f in frames if f not in probe]
    ndc = cam_meta.get("ndc_bbox")
    pred_px = None
    if ndc is not None and W and H:
        pred_px = ((ndc[0] + 1) / 2 * W, (ndc[2] + 1) / 2 * H,
                   (ndc[1] + 1) / 2 * W, (ndc[3] + 1) / 2 * H)

    for i, f in enumerate(order):
        load_ply_fast(gaussians, os.path.join(ckt_dir, f"point_cloud_{f}.ply"))
        with torch.no_grad():
            if args.transparent:
                # two renders with the very same gaussians -> exact alpha
                img_b = render(cam, gaussians, pipe, black_bg)["render"]
                img_w = render(cam, gaussians, pipe, white_bg)["render"]
                image = rgba_from_two_renders(img_w, img_b)
            else:
                image = render(cam, gaussians, pipe, white_bg)["render"]
        path = os.path.join(frames_dir, f"{f:05d}.png")
        save_image(image, path)
        if f in probe:
            x0, x1, y0, y1 = subject_bbox(path)
            ok = True
            if x0 is None:
                print(f"[check] frame {f}: EMPTY render", flush=True)
                ok = False
            else:
                # hard checks: the subject must be fully inside the frame and
                # upright.  The comparison against the predicted union bbox is
                # only a warning (the rendered splats reach a few pixels beyond
                # the gaussian centres the prediction is built from).
                inside = x0 >= 0 and y0 >= 0 and x1 < W - 1 and y1 < H - 1
                fits = (pred_px is None or
                        (x0 >= pred_px[0] - 40 and y0 >= pred_px[1] - 40 and
                         x1 <= pred_px[2] + 40 and y1 <= pred_px[3] + 40))
                flip = orientation_score(path)
                up = flip is None or flip > -15.0
                pred = ("n/a" if pred_px is None else
                        f"predicted union x[{pred_px[0]:.0f},{pred_px[2]:.0f}] "
                        f"y[{pred_px[1]:.0f},{pred_px[3]:.0f}]")
                print(f"[check] frame {f}: subject bbox x[{x0},{x1}] y[{y0},{y1}] "
                      f"of {W}x{H} | {pred} | inside={inside} "
                      f"fits={fits} head_up={flip if flip is None else round(flip, 1)}",
                      flush=True)
                ok = inside and up
                if pred_px is not None and not fits:
                    print(f"[check] frame {f}: WARNING rendered bbox differs from the "
                          f"prediction by more than 40 px", flush=True)
            if not ok:
                raise SystemExit(f"[check] frame {f} failed the framing check -- aborting")
        if (i + 1) % 10 == 0 or i == 0:
            print(f"[info] rendered {i + 1}/{len(frames)} (frame {f})", flush=True)

    print(f"[done] frames -> {frames_dir}")


if __name__ == "__main__":
    main()
