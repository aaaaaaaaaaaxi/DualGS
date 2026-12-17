#!/usr/bin/env python3
"""对比两份压缩结果在**重叠块**上的 VQ 码本质量。

用法：
  python3 compare_compressed_runs.py --a <dirA> --b <dirB> --src <源ckt> [--max_blocks N]

两份压缩用同一批源帧、同样的 codebook_size / len_block，但 VQ 没固定随机种子，
所以两边的码本是**两次独立采样**，质量有差异。同一个块号覆盖同样的帧，
因此可以直接在同一批真实点上比 DC 相对误差 / PSNR。
"""

import argparse
import importlib.util
import json
import os
import sys
import zipfile

import numpy as np
from plyfile import PlyData

spec = importlib.util.spec_from_file_location(
    "vc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_compressed_5f.py")
)
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)


def decode_block(block_path, src_dir, start, n_frames):
    """返回该块每帧的 (dc_rel, rgb_psnr, sh_rel)。"""
    out = []
    with zipfile.ZipFile(block_path) as z:
        canonical = vc.load_canonical(z)
        cb = vc.load_codebooks(z)
        residuals = vc.load_residuals(z, n_frames)
        cur = {k: canonical[:, i].copy()
               for i, k in enumerate(("rgb", "sh_1", "sh_2", "sh_3"))}
        chain = [{k: v.copy() for k, v in cur.items()}]
        for slot in range(1, n_frames):
            r = residuals[slot]
            for k in ("rgb", "sh_1", "sh_2", "sh_3"):
                ii, vv = r[k]
                cur[k] = cur[k].copy()
                cur[k][ii] = vv
            chain.append({k: v.copy() for k, v in cur.items()})

        for slot in range(n_frames):
            fid = start + slot
            sp = os.path.join(src_dir, f"point_cloud_{fid}.ply")
            sd = PlyData.read(sp)
            se = sd.elements[0]
            sdc = np.stack([np.asarray(se[f"f_dc_{i}"], dtype=np.float64) for i in range(3)], axis=1)
            srest = np.stack([np.asarray(se[f"f_rest_{i}"], dtype=np.float64) for i in range(45)], axis=1)
            n_src = len(se)
            del sd, se

            sh = vc.un_shuffle_sh(np.concatenate([sdc, srest], axis=1))
            rgb_src = sh[:, 0:3]
            sh1_src, sh2_src, sh3_src = sh[:, 3:12], sh[:, 12:27], sh[:, 27:48]

            ix = chain[slot]
            rgb_rec = cb["rgb"][ix["rgb"][:n_src]]
            sh1_rec = cb["sh_1"][ix["sh_1"][:n_src]]
            sh2_rec = cb["sh_2"][ix["sh_2"][:n_src]]
            sh3_rec = cb["sh_3"][ix["sh_3"][:n_src]]

            den = np.linalg.norm(rgb_src)
            dc_rel = float(np.linalg.norm(rgb_rec - rgb_src) / den) if den > 0 else 0.0
            mse = float(np.mean((rgb_rec - rgb_src) ** 2))
            p_rgb = 10 * np.log10(1.0 / max(mse, 1e-30))

            s_all = np.concatenate([sh1_src, sh2_src, sh3_src], axis=1)
            r_all = np.concatenate([sh1_rec, sh2_rec, sh3_rec], axis=1)
            sden = np.linalg.norm(s_all)
            sh_rel = float(np.linalg.norm(r_all - s_all) / sden) if sden > 0 else 0.0

            out.append((fid, n_src, dc_rel, p_rgb, sh_rel))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--len_block", type=int, default=10)
    ap.add_argument("--st", type=int, default=110)
    ap.add_argument("--max_blocks", type=int, default=0)
    ap.add_argument("--json_out", default="")
    args = ap.parse_args()

    def blocks_of(root):
        d = os.path.join(root, "Data")
        return sorted(
            (os.path.join(d, f) for f in os.listdir(d) if f.startswith("Block")),
            key=lambda p: int(os.path.basename(p)[5:-7]),
        )

    ba, bb = blocks_of(args.a), blocks_of(args.b)
    common = []
    byidx_a = {int(os.path.basename(p)[5:-7]): p for p in ba}
    byidx_b = {int(os.path.basename(p)[5:-7]): p for p in bb}
    for k in sorted(set(byidx_a) & set(byidx_b)):
        common.append(k)
    if args.max_blocks:
        common = common[: args.max_blocks]
    print(f"A blocks={len(ba)}  B blocks={len(bb)}  common={len(common)}")

    res = {"a": [], "b": []}
    for bi in common:
        start = bi * args.len_block + args.st
        # 帧数按两边共同的（完整块都是 len_block）
        with zipfile.ZipFile(byidx_a[bi]) as z:
            nf = sum(1 for x in z.namelist() if x.startswith("point_cloud_") and x.endswith(".ply"))
        ra = decode_block(byidx_a[bi], args.src, start, nf)
        rb = decode_block(byidx_b[bi], args.src, start, nf)
        for (fid, n, dca, pa, sha), (_, _, dcb, pb, shb) in zip(ra, rb):
            res["a"].append((fid, n, dca, pa, sha))
            res["b"].append((fid, n, dcb, pb, shb))
        if bi % 5 == 0:
            ma = np.mean([r[2] for r in res["a"]]); mb = np.mean([r[2] for r in res["b"]])
            print(f"  block {bi}: A dc_rel={ma:.4%}  B dc_rel={mb:.4%}", flush=True)

    def stats(rows):
        dc = np.array([r[2] for r in rows]); ps = np.array([r[3] for r in rows]); sh = np.array([r[4] for r in rows])
        return {"dc_rel_mean": float(dc.mean()), "dc_rel_median": float(np.median(dc)),
                "rgb_psnr_mean": float(ps.mean()), "rgb_psnr_median": float(np.median(ps)),
                "sh_rel_mean": float(sh.mean()), "frames": len(rows)}

    sa, sb = stats(res["a"]), stats(res["b"])
    print("\n=== A ===", json.dumps(sa, indent=2))
    print("=== B ===", json.dumps(sb, indent=2))
    verdict = ("A 更好" if sa["dc_rel_mean"] < sb["dc_rel_mean"] else
               "B 更好" if sb["dc_rel_mean"] < sa["dc_rel_mean"] else "持平")
    print(f"\n结论(以 DC 相对误差为准): {verdict}  "
          f"(A={sa['dc_rel_mean']:.4%}, B={sb['dc_rel_mean']:.4%})")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"a": sa, "b": sb, "verdict": verdict,
                       "per_frame_a": res["a"], "per_frame_b": res["b"]}, f, indent=2)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
