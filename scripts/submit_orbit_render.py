#!/usr/bin/env python
"""Submit the turntable render jobs for a frame range.

The frame range is split into chunks; every chunk is one Slurm job with one
GPU.  The jobs are spread over several partitions, because a single partition
either has no free GPU or is a long queue -- spreading them keeps the wall
clock down.

Every job uses the SAME solved camera (camera.json), so the orbit centre, the
orbit radius and the camera height are identical in all of them.

Usage:
    python scripts/submit_orbit_render.py --out <render_dir> \
        [--st 110] [--ed 2219] [--chunks 8] [--partition a,b,c]
"""

import argparse
import os
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(REPO, "trained_models", "lilang_new_5f")
DEFAULT_OUT = os.path.join(REPO, "renders", "lilang_new_5f_orbit")

# the partitions that worked for the earlier renders; emergency_* carries the
# high priority factor, the i64m1tga800ue one usually starts immediately
PARTITIONS = [
    ("emergency_gpua40", True),
    ("i64m1tga800ue", False),
    ("emergency_gpu", False),
    ("i64m1tga800u", False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--st", type=int, default=110)
    ap.add_argument("--ed", type=int, default=2219, help="exclusive")
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--partition", default=None,
                    help="comma separated list, cycles through them")
    ap.add_argument("--angle_per_frame", type=float, default=1.0)
    ap.add_argument("--angle_origin", type=int, default=110)
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--height", type=int, default=1536)
    ap.add_argument("--time", default="08:00:00")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    cam = os.path.join(args.out, "camera.json")
    if not os.path.exists(cam):
        raise SystemExit(f"no solved camera at {cam} -- solve it first")

    if args.partition:
        parts = []
        for p in args.partition.split(","):
            p = p.strip()
            parts.append((p, p.startswith("emergency")))
    else:
        parts = PARTITIONS

    n = args.ed - args.st
    step = (n + args.chunks - 1) // args.chunks
    jobs = []
    for i in range(args.chunks):
        st = args.st + i * step
        ed = min(args.ed, st + step)
        if st >= ed:
            break
        part, with_qos = parts[i % len(parts)]
        cmd = [
            "sbatch",
            "--partition", part,
            "--gres", "gpu:1",
            "--cpus-per-task", "8",
            "--mem", "32G",
            "--time", args.time,
            "--job-name", f"orbit_{st}_{ed-1}",
            "--output", os.path.join(REPO, "logs", "render_orbit_%j.log"),
            "--export",
            f"ALL,MODEL={args.model},OUT={args.out},FRAME_ST={st},FRAME_ED={ed},"
            f"MODE=sequence,ANGLE_PER_FRAME={args.angle_per_frame},"
            f"ANGLE_ORIGIN={args.angle_origin},WIDTH={args.width},"
            f"HEIGHT={args.height},CAM_JSON={cam}",
            os.path.join(REPO, "scripts", "render_orbit.sbatch"),
        ]
        if with_qos:
            cmd[3:3] = ["--qos", part]
        jobs.append((st, ed, part, cmd))
        if args.dry_run:
            print(" ".join(cmd))
        else:
            out = subprocess.run(cmd, capture_output=True, text=True)
            print(f"[submit] frames {st}..{ed-1} on {part}: "
                  f"{out.stdout.strip() or out.stderr.strip()}")

    print(f"[submit] {len(jobs)} jobs for {n} frames "
          f"({args.width}x{args.height}, {args.angle_per_frame} deg/frame)")


if __name__ == "__main__":
    main()
