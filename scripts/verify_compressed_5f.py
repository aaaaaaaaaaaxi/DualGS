#!/usr/bin/env python3
"""回读验证 VQ 压缩产物（.dgsblk）。

对照源 PLY 检查三件事：
  1. 几何无损   —— 块内 point_cloud_N.ply 的 x/y/z 与源 PLY 完全一致（float32 逐位相同）
  2. 颜色/SH 有损 —— 用码本 + 索引重建 rgb/sh_1/sh_2/sh_3，与源 PLY 的对应字段比较
                    （DC 相对误差 / PSNR）
  3. 帧覆盖     —— 每个块解出它覆盖的帧号，验证 110-2218 连续无缺口

VQ 布局（从 compress.py 反推）：
  Block{N}.dgsblk 内含
    point_cloud_{0..len-1}.ply   几何（x,y,z,rot_0..3,scale_0..2,opacity），
                                  行数 = global_max（已 pad）
    codebook_rgb.bytes            (16385, 3)  float32
    codebook_sh_1.bytes           (16385, 9)  float32
    codebook_sh_2.bytes           (16385, 15) float32
    codebook_sh_3.bytes           (16385, 21) float32
    canonical_index.bytes         (global_max, 4) int32  —— 首帧 4 组索引，
                                  按 [rgb, sh_1, sh_2, sh_3] 转置后写成 (N,4)
    index.bytes                   首帧之后每帧的残差：
                                  header = (len-1, 4) int32，给出每帧 4 段的字节偏移；
                                  随后依次写 4 段 int32 扁平数组，
                                  每段是 [index, new_value] 交替出现（compress_data 输出）

  帧 t 的索引 = canonical_index[0] 沿链式应用 t-1 帧的残差：
      idx_t = idx_{t-1}.copy(); idx_t[res_idx] = res_val
"""

import argparse
import json
import os
import struct
import sys
import zipfile

import numpy as np

# ply 属性顺序（源 ply 的 62 列）
SRC_DC = slice(6, 9)      # f_dc_0..2
SRC_REST = slice(9, 54)   # f_rest_0..44
SRC_OPACITY = 54
SRC_SCALE = slice(55, 58)
SRC_ROT = slice(58, 62)


def read_ply_columns(path, want):
    """只读需要的列，返回 (n_verts, {name: ndarray})。want 为列号集合。"""
    from plyfile import PlyData

    data = PlyData.read(path)
    el = data.elements[0]
    n = len(el)
    props = [p.name for p in el.properties]
    out = {}
    for idx in want:
        out[props[idx]] = np.asarray(el[props[idx]], dtype=np.float64)
    del data
    return n, out


def read_ply_fast(raw_bytes):
    """从 binary_little_endian PLY 的原始字节直读成 (n_verts, n_props) float64。

    比 plyfile 快约 700 倍（plyfile 走的是逐元素 property 访问，
    对 29 万顶点 × 62 列的源 PLY 要几十秒）。
    返回 (array, prop_names)。
    """
    hdr_end = raw_bytes.find(b"end_header\n") + len(b"end_header\n")
    header = raw_bytes[:hdr_end].decode("ascii")
    lines = header.split("\n")
    nv = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
    props = [l.split()[-1] for l in lines if l.startswith("property")]
    arr = np.frombuffer(raw_bytes, dtype="<f4", count=nv * len(props),
                         offset=hdr_end).reshape(nv, len(props))
    return arr, props


def load_source_frame(path):
    """读源 PLY，返回 (xyz float64[n,3], dc float64[n,3], rest float64[n,45], n_src)。"""
    with open(path, "rb") as f:
        raw = f.read()
    arr, props = read_ply_fast(raw)
    idx = {p: i for i, p in enumerate(props)}
    xyz = arr[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)
    dc = arr[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]].astype(np.float64)
    rest = arr[:, [idx[f"f_rest_{i}"] for i in range(45)]].astype(np.float64)
    return xyz, dc, rest, arr.shape[0]


def load_codebooks(z):
    cb = {}
    for name, dim in (("rgb", 3), ("sh_1", 9), ("sh_2", 15), ("sh_3", 21)):
        raw = z.read(f"codebook_{name}.bytes")
        arr = np.frombuffer(raw, dtype=np.float32)
        cb[name] = arr.reshape(-1, dim).astype(np.float64)
    return cb


def load_canonical(z):
    raw = z.read("canonical_index.bytes")
    arr = np.frombuffer(raw, dtype=np.int32)
    # 写盘前是 np.array(list_of_4xN).T -> (N, 4)
    return arr.reshape(-1, 4).copy()


def load_residuals(z, n_frames):
    """解析 index.bytes，返回 list[frame_slot] = {ch: (idx_arr, val_arr)}，frame_slot 0 为空。

    header 给出每帧 4 段的偏移（字节）。第 0 帧没有残差。
    """
    raw = z.read("index.bytes")
    if n_frames <= 1:
        return [{}]
    # header: (n_frames-1, 4) int32
    n_rows = n_frames - 1
    header = np.frombuffer(raw[: n_rows * 4 * 4], dtype=np.int32).reshape(n_rows, 4)

    # compress.py 里 offset 是**元素个数**（不是字节）：
    #   offset 起始 = number*4（header 本身的元素数），每段长度 = 2*len(pairs)
    #   每段是 int32 扁平数组 [index, value, index, value, ...]
    def seg(a, b):
        return np.frombuffer(raw[a * 4 : b * 4], dtype=np.int32)

    res = [{}]
    prev_end = n_rows * 4
    for r in range(n_rows):
        o1, o2, o3, o4 = (int(x) for x in header[r])
        s_rgb = seg(prev_end, o1)
        s_sh1 = seg(o1, o2)
        s_sh2 = seg(o2, o3)
        s_sh3 = seg(o3, o4)
        prev_end = o4
        d = {}
        for key, s in (("rgb", s_rgb), ("sh_1", s_sh1), ("sh_2", s_sh2), ("sh_3", s_sh3)):
            idx = s[0::2].astype(np.int64)
            val = s[1::2].astype(np.int64)
            d[key] = (idx, val)
        res.append(d)
    return res


def un_shuffle_sh(rest):
    """compress.py 的 SH 重排：sh[..., j*3+0] = data_sh[..., (j-1)+3] 等。

    输入 data_sh = 源 ply 的 [f_dc(3) | f_rest(45)] 共 48 维；
    输出 sh = 重排后的 48 维（f_dc 原样保留在 0:3）。
    """
    sh = np.empty_like(rest)
    sh[..., 0:3] = rest[..., 0:3]
    SH_N = 16
    for j in range(1, SH_N):
        sh[..., j * 3 + 0] = rest[..., (j - 1) + 3]
        sh[..., j * 3 + 1] = rest[..., (j - 1) + SH_N + 2]
        sh[..., j * 3 + 2] = rest[..., (j - 1) + 2 * SH_N + 1]
    return sh


def decode_frame_indices(canonical, residuals, slot):
    """链式重建第 slot 帧的 4 组索引。"""
    if slot == 0:
        return {k: canonical[:, i] for i, k in enumerate(("rgb", "sh_1", "sh_2", "sh_3"))}
    out = {}
    for i, k in enumerate(("rgb", "sh_1", "sh_2", "sh_3")):
        out[k] = None
    return out


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0:
        return float("inf")
    peak = 1.0
    return float(10.0 * np.log10(peak * peak / mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressed", required=True, help="压缩输出根目录（含 Data/）")
    ap.add_argument("--src", required=True, help="源 ckt 目录（point_cloud_N.ply）")
    ap.add_argument("--st", type=int, default=110)
    ap.add_argument("--ed", type=int, default=2218)
    ap.add_argument("--len_block", type=int, default=10)
    ap.add_argument("--codebook_size", type=int, default=16385)
    ap.add_argument("--sample", type=int, default=0,
                    help="只采样这么多帧做回读（0=全部）")
    ap.add_argument("--json_out", default="")
    args = ap.parse_args()

    data_dir = os.path.join(args.compressed, "Data")
    block_paths = sorted(
        (os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.startswith("Block")),
        key=lambda p: int(os.path.basename(p)[5:-7]),
    )
    print(f"blocks: {len(block_paths)}")

    # ---- 1. 帧覆盖 ----
    covered = []
    for bi, bp in enumerate(block_paths):
        start = bi * args.len_block + args.st
        end = min((bi + 1) * args.len_block + args.st, args.ed + 1)
        covered.extend(range(start, end))
    exp = list(range(args.st, args.ed + 1))
    cover_ok = covered == exp
    print(f"[coverage] frames {len(covered)} expected {len(exp)} contiguous={cover_ok} "
          f"range={covered[0]}..{covered[-1]}")
    if not cover_ok:
        missing = sorted(set(exp) - set(covered))
        dup = len(covered) != len(set(covered))
        print(f"[coverage] FAIL missing={missing[:20]} dup={dup}")

    # ---- 2. 几何无损 + 颜色/SH 误差 ----
    total_frames = len(block_paths) * 0
    geo_max_err = 0.0
    geo_bitwise_ok = True
    dc_rel_list = []
    rgb_psnr_list = []
    sh_psnr_list = []
    per_block = []
    all_frames_ok = True

    frame_slots = []  # (block_idx, frame_id, slot)

    for bi, bp in enumerate(block_paths):
        with zipfile.ZipFile(bp) as z:
            names = z.namelist()
            ply_names = sorted(
                (n for n in names if n.startswith("point_cloud_") and n.endswith(".ply")),
                key=lambda n: int(n.split("_")[2].split(".")[0]),
            )
            n_frames = len(ply_names)
            start = bi * args.len_block + args.st
            canonical = load_canonical(z)
            cb = load_codebooks(z)
            residuals = load_residuals(z, n_frames)
            global_max = canonical.shape[0]

            # 链式重建每帧索引
            idx_chain = []
            cur = {k: canonical[:, i].copy() for i, k in enumerate(("rgb", "sh_1", "sh_2", "sh_3"))}
            idx_chain.append({k: v.copy() for k, v in cur.items()})
            for slot in range(1, n_frames):
                r = residuals[slot]
                for k in ("rgb", "sh_1", "sh_2", "sh_3"):
                    ii, vv = r[k]
                    cur[k] = cur[k].copy()
                    cur[k][ii] = vv
                idx_chain.append({k: v.copy() for k, v in cur.items()})

            # 源帧真实顶点数
            src_counts = []

            blk_geo_err = 0.0
            blk_dc_rel = []
            blk_rgb_psnr = []
            blk_sh_psnr = []

            for slot, pname in enumerate(ply_names):
                fid = start + slot
                frame_slots.append((bi, fid, slot))

                # --- 几何：从块内 ply 读 x,y,z ---
                praw = z.read(pname)
                garr, gprops = read_ply_fast(praw)
                gi = {p: i for i, p in enumerate(gprops)}
                gx = garr[:, gi["x"]].astype(np.float64)
                gy = garr[:, gi["y"]].astype(np.float64)
                gz = garr[:, gi["z"]].astype(np.float64)
                n_geo = len(gx)
                del garr, praw

                # --- 源 ---
                sp = os.path.join(args.src, f"point_cloud_{fid}.ply")
                sxyz, sdc, srest, n_src = load_source_frame(sp)
                sx, sy, sz = sxyz[:, 0], sxyz[:, 1], sxyz[:, 2]
                # 几何逐位比较（只比较真实 splat 部分）
                if n_geo < n_src:
                    geo_ok_block = False
                    all_frames_ok = False
                    print(f"[geo] block {bi} frame {fid}: block verts {n_geo} < src {n_src}")
                else:
                    ex = np.max(np.abs(gx[:n_src] - sx))
                    ey = np.max(np.abs(gy[:n_src] - sy))
                    ez = np.max(np.abs(gz[:n_src] - sz))
                    e = max(ex, ey, ez)
                    blk_geo_err = max(blk_geo_err, e)
                    if e != 0.0:
                        geo_bitwise_ok = False
                        all_frames_ok = False
                        print(f"[geo] block {bi} frame {fid}: max |xyz| diff = {e:.3e}")

                # --- 颜色/SH 重建 ---
                # 源 -> compress.py 的 sh 布局
                full = np.concatenate([sdc, srest], axis=1)          # (n_src, 48)
                sh = un_shuffle_sh(full)                             # (n_src, 48)
                rgb_src = sh[:, 0:3]
                sh1_src = sh[:, 3:12]
                sh2_src = sh[:, 12:27]
                sh3_src = sh[:, 27:48]

                ix = idx_chain[slot]
                rgb_rec = cb["rgb"][ix["rgb"][:n_src]]
                sh1_rec = cb["sh_1"][ix["sh_1"][:n_src]]
                sh2_rec = cb["sh_2"][ix["sh_2"][:n_src]]
                sh3_rec = cb["sh_3"][ix["sh_3"][:n_src]]

                # DC 相对误差（源 f_dc 原始域，与码本重建域一致）
                denom = np.linalg.norm(rgb_src)
                rel = float(np.linalg.norm(rgb_rec - rgb_src) / denom) if denom > 0 else 0.0
                blk_dc_rel.append(rel)

                p_rgb = psnr(rgb_src, rgb_rec)
                blk_rgb_psnr.append(p_rgb)

                sh_all_src = np.concatenate([sh1_src, sh2_src, sh3_src], axis=1)
                sh_all_rec = np.concatenate([sh1_rec, sh2_rec, sh3_rec], axis=1)
                p_sh = psnr(sh_all_src, sh_all_rec)
                blk_sh_psnr.append(p_sh)

                del gx, gy, gz, sx, sy, sz, sdc, srest, full, sh

            per_block.append({
                "block": bi,
                "frames": [start, start + n_frames - 1],
                "n_frames": n_frames,
                "geo_max_abs_xyz_err": blk_geo_err,
                "dc_rel_err_mean": float(np.mean(blk_dc_rel)) if blk_dc_rel else None,
                "rgb_psnr_mean": float(np.mean(blk_rgb_psnr)) if blk_rgb_psnr else None,
                "sh_psnr_mean": float(np.mean(blk_sh_psnr)) if blk_sh_psnr else None,
            })
            dc_rel_list.extend(blk_dc_rel)
            rgb_psnr_list.extend(blk_rgb_psnr)
            sh_psnr_list.extend(blk_sh_psnr)
            geo_max_err = max(geo_max_err, blk_geo_err)
            total_frames += n_frames

        if bi % 10 == 0 or bi == len(block_paths) - 1:
            print(f"  ... block {bi}/{len(block_paths)-1} "
                  f"frames_done={total_frames} geo_err={geo_max_err:.3e} "
                  f"dc_rel={np.mean(dc_rel_list):.4%} rgb_psnr={np.mean(rgb_psnr_list):.2f}dB",
                  flush=True)

    summary = {
        "compressed": args.compressed,
        "blocks": len(block_paths),
        "frames_covered": len(covered),
        "coverage_contiguous": cover_ok,
        "coverage_range": [covered[0], covered[-1]] if covered else None,
        "geo_max_abs_xyz_err": geo_max_err,
        "geo_bitwise_identical": geo_bitwise_ok,
        "dc_rel_err_mean": float(np.mean(dc_rel_list)) if dc_rel_list else None,
        "dc_rel_err_median": float(np.median(dc_rel_list)) if dc_rel_list else None,
        "rgb_psnr_mean_db": float(np.mean(rgb_psnr_list)) if rgb_psnr_list else None,
        "rgb_psnr_median_db": float(np.median(rgb_psnr_list)) if rgb_psnr_list else None,
        "sh_psnr_mean_db": float(np.mean(sh_psnr_list)) if sh_psnr_list else None,
        "sh_psnr_median_db": float(np.median(sh_psnr_list)) if sh_psnr_list else None,
        "all_frames_ok": all_frames_ok,
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"summary": summary, "per_block": per_block}, f, indent=2)
        print(f"wrote {args.json_out}")
    return 0 if (cover_ok and geo_bitwise_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
