#!/usr/bin/env python3
"""
频闪 / 时域闪烁 (flicker) 指标栈 —— 只需 numpy + imageio，无额外依赖。

设计原则
--------
渲染视频里"帧间变化"来自两部分：真实运动 + 闪烁伪影。相邻帧差等朴素指标无法区分两者
（实测 GT 视频的 adj_mad 反而更低）。因此这里给出三层指标：

  [A] 无补偿、无参考（最便宜，适合批量 run 排名）
      adj_mad            mean|I_t - I_{t-1}|                    帧间差（运动+闪烁混合）
      temporal_std       mean_p std_t(I)                       逐像素时域波动（亮度呼吸/跳变）
      d2_energy          mean|I_t - 2I_{t-1} + I_{t-2}|        二阶时域差分，对抖动最敏感
      fft_hf_ratio       逐像素时间轴 FFT 的高频能量占比        (VBench-2.0 temporal flickering 思路)
      fft_hf_ratio_diff  同上，但在一阶差分上做 → 隔离"交替振荡"
      global_luma_cv     整帧亮度变异系数                        整体亮度呼吸

  [B] 运动补偿后的时域一致性（推荐主指标）
      warped_mse / warped_psnr   光流 warp 后残差               时域一致性误差
      lowmotion_mse             仅在"几乎不动"的像素上算残差    → 隔离视角移动导致的 popping
      aligned_hf_ratio           先把整段序列 warp 对齐再算高频占比 → 抵消运动的影响

  [C] 与 GT 对照
      --gt-frames DIR: 用真实序列做同样的计算，得到该指标的"噪声地板"，
                       输出 render 相对 GT 的超出量。

用法
----
  python scripts/flicker_metrics.py renders/lilang_new_5f_orbit/lilang_new_5f_orbit.mp4
  python scripts/flicker_metrics.py <frames_dir> --gt-frames eval/gt_2048_1500
  python scripts/flicker_metrics.py <video.mp4> --json out.json
"""
import argparse
import glob
import json
import math
import os

import numpy as np


# ------------------------------------------------------------------ io
def load_video(path, max_frames=60, max_side=480):
    import imageio.v2 as iio
    rd = iio.get_reader(path)
    frames = []
    for i, f in enumerate(rd):
        if i >= max_frames:
            break
        frames.append(f[..., :3])
    rd.close()
    a = np.stack(frames).astype(np.float32) / 255.0
    return _downscale(a, max_side)


def load_frames_dir(d, max_frames=60, max_side=480):
    from PIL import Image
    paths = sorted(glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg")))
    paths = paths[:max_frames]
    fr = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        s = min(1.0, max_side / max(im.width, im.height))
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
        fr.append(np.asarray(im, np.float32) / 255.0)
    if not fr:
        raise SystemExit(f"no frames found in {d}")
    return np.stack(fr)


def _downscale(a, max_side):
    H, W = a.shape[1:3]
    s = max_side / max(H, W)
    if s < 1:
        a = a[:, ::int(round(1 / s)), ::int(round(1 / s))]
    return a


def luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


# ------------------------------------------------------- [A] raw metrics
def pixel_metrics(l):
    x = l - l.mean(axis=0, keepdims=True)
    P = np.abs(np.fft.rfft(x, axis=0)) ** 2
    half = P.shape[0] // 2
    hf = float(np.mean(P[half + 1:].sum(axis=0) / (P.sum(axis=0) + 1e-12)))
    d = np.diff(l, axis=0)
    Pd = np.abs(np.fft.rfft(d - d.mean(axis=0, keepdims=True), axis=0)) ** 2
    hfd = float(np.mean(Pd[half + 1:].sum(axis=0) / (Pd.sum(axis=0) + 1e-12)))
    g = l.mean(axis=(1, 2))
    return dict(
        adj_mad=float(np.mean(np.abs(l[1:] - l[:-1]))),
        temporal_std=float(np.mean(l.std(axis=0))),
        d2_energy=float(np.mean(np.abs(l[2:] - 2 * l[1:-1] + l[:-2]))),
        fft_hf_ratio=hf,
        fft_hf_ratio_diff=hfd,
        global_luma_cv=float(g.std() / (g.mean() + 1e-12)),
    )


# ------------------------------------- block-matching optical flow (numpy)
def block_flow(gray, block=16, search=6):
    """粗粒度光流 gray_t -> gray_{t+1}，块匹配 + SAD。返回 (fx, fy) 像素位移。"""
    H, W = gray.shape
    bh, bw = H // block, W // block
    g = gray[:bh * block, :bw * block]
    pat = g.reshape(bh, block, bw, block).transpose(0, 2, 1, 3).reshape(bh * bw, block, block)
    best = np.full((bh * bw,), np.inf)
    bdx = np.zeros((bh * bw,))
    bdy = np.zeros((bh * bw,))
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            if dy == 0 and dx == 0:
                continue
            s = np.roll(np.roll(g, dy, axis=0), dx, axis=1)[:bh * block, :bw * block]
            s = s.reshape(bh, block, bw, block).transpose(0, 2, 1, 3).reshape(bh * bw, block, block)
            sad = np.abs(pat - s).sum(axis=(1, 2))
            if dy > 0:
                sad[:dy * bw] = np.inf
            if dy < 0:
                sad[(dy + bh) * bw:] = np.inf
            if dx > 0:
                sad[:dx] = np.inf
            if dx < 0:
                sad[dx:] = np.inf
            m = sad < best
            best[m] = sad[m]
            bdx[m] = dx
            bdy[m] = dy
    fx = np.zeros((H, W), np.float32)
    fy = np.zeros((H, W), np.float32)
    fx[:bh * block, :bw * block] = np.repeat(bdx.reshape(bh, bw), block, axis=0).repeat(block, axis=1)
    fy[:bh * block, :bw * block] = np.repeat(bdy.reshape(bh, bw), block, axis=0).repeat(block, axis=1)
    return fx, fy


def warp(img, fx, fy):
    """双线性采样 img(x + fx, y + fy)。"""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx, sy = xx + fx, yy + fy
    x0 = np.floor(sx).astype(np.int32); y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, W - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1); y0 = np.clip(y0, 0, H - 1)
    wx, wy = (sx - x0), (sy - y0)
    return (img[y0, x0] * (1 - wx) * (1 - wy) + img[y0, x1] * wx * (1 - wy) +
            img[y1, x0] * (1 - wx) * wy + img[y1, x1] * wx * wy).astype(np.float32)


# ------------------------------------------- [B] motion-compensated metrics
def aligned_sequence(l, block=16, search=6):
    """链式 warp，把整段序列对齐到第 0 帧，得到"去运动"序列。"""
    out = [l[0]]
    for t in range(l.shape[0] - 1):
        fx, fy = block_flow(l[t], block=block, search=search)
        out.append(warp(l[t + 1], fx, fy))
    return np.stack(out)


def aligned_hf_ratio(l, block=16, search=6):
    s = aligned_sequence(l, block=block, search=search)
    x = s - s.mean(axis=0, keepdims=True)
    P = np.abs(np.fft.rfft(x, axis=0)) ** 2
    half = P.shape[0] // 2
    return float(np.mean(P[half + 1:].sum(axis=0) / (P.sum(axis=0) + 1e-12)))


def flow_metrics(l, block=16, search=6, lowmotion_q=20.0):
    wmse, wpsnr, lmse, lfrac = [], [], [], []
    for t in range(l.shape[0] - 1):
        fx, fy = block_flow(l[t], block=block, search=search)
        err = (l[t] - warp(l[t + 1], fx, fy)) ** 2
        mse = float(err.mean())
        wmse.append(mse)
        wpsnr.append(10 * math.log10(1.0 / max(mse, 1e-12)))
        mag = np.sqrt(fx ** 2 + fy ** 2)
        m = mag <= np.percentile(mag, lowmotion_q)
        if m.sum() > 32:
            lmse.append(float(err[m].mean()))
            lfrac.append(float(m.mean()))
    return dict(
        warped_mse=float(np.mean(wmse)) if wmse else None,
        warped_psnr=float(np.mean(wpsnr)) if wpsnr else None,
        lowmotion_mse=float(np.mean(lmse)) if lmse else None,
        lowmotion_pixel_frac=float(np.mean(lfrac)) if lfrac else None,
    )


# ------------------------- [E] VBench 口径：temporal flickering（论文可比）
def _max_rad(fx, fy, top_pct=2.0):
    """VBench StaticFilter.get_score: 流量幅值最大的 top-2% 像素的均值。"""
    rad = np.sqrt(fx ** 2 + fy ** 2).ravel()
    k = max(1, int(rad.size * top_pct / 100))
    return float(np.mean(np.sort(rad)[::-1][:k]))


def vbench_static_filter(l, block=16, search=6):
    """复刻 VBench 的 static filter 判据（用块匹配光流代替 RAFT）。

    VBench 源码: vbench2_beta_long/static_filter.py
      thres      = 3.0 * (min(H,W)/256)
      count_num  = round(2 * (num_frames/16))
      clip 通过条件: 超过 thres 的帧数 <= count_num，且最后两帧 <= thres*count_num*2
    返回 (is_static, 每帧对 max_rad 列表)
    """
    H, W = l.shape[1:]
    thres = 3.0 * (min(H, W) / 256.0)
    count_num = max(1, round(2 * (l.shape[0] / 16.0)))
    scores = []
    for t in range(l.shape[0] - 1):
        fx, fy = block_flow(l[t], block=block, search=search)
        scores.append(_max_rad(fx, fy))
    if not scores:
        return False, []
    cnt = sum(1 for s in scores[:-2] if s > thres)
    ok = cnt <= count_num and all(s <= thres * count_num * 2 for s in scores[-2:])
    return ok, scores


def vbench_temporal_flickering(a, block=16, search=6):
    """VBench temporal flickering: score = (255 - mean MAE(相邻帧)) / 255，越高越稳。

    源码: vbench/temporal_flickering.py  (cal_score / mae_seq / calculate_mae)
    VBench 只在"静态片段"上计算，所以先过 static filter。
    """
    l = luma(a)
    ok, scores = vbench_static_filter(l, block=block, search=search)
    maes = [float(np.mean(np.abs(l[t + 1] - l[t]))) for t in range(l.shape[0] - 1)]
    mae255 = float(np.mean(maes) * 255.0)
    return dict(
        vbench_tf_score=(255.0 - mae255) / 255.0,     # 越高越好（仅当 is_static 时有效）
        vbench_tf_mae255=mae255,
        vbench_tf_is_static=bool(ok),
        vbench_tf_maxrad_mean=float(np.mean(scores)) if scores else None,
    )


def evaluate(a, block=16, search=6):
    l = luma(a)
    out = pixel_metrics(l)
    out.update(flow_metrics(l, block=block, search=search))
    out["aligned_hf_ratio"] = aligned_hf_ratio(l, block=block, search=search)
    out.update(vbench_temporal_flickering(a, block=block, search=search))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="视频文件 或 帧目录")
    ap.add_argument("--gt-frames", default=None, help="GT 帧目录，用于给出噪声地板")
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--max-side", type=int, default=384)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--search", type=int, default=6)
    ap.add_argument("--json", default=None, help="结果写入 json 文件")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        a = load_frames_dir(args.input, args.max_frames, args.max_side)
    else:
        a = load_video(args.input, args.max_frames, args.max_side)

    res = evaluate(a, block=args.block, search=args.search)
    out = {"input": args.input, "frames": int(a.shape[0]),
           "hw": [int(a.shape[1]), int(a.shape[2])], **res}

    if args.gt_frames:
        g = load_frames_dir(args.gt_frames, args.max_frames, args.max_side)
        gres = evaluate(g, block=args.block, search=args.search)
        out["gt"] = gres
        out["excess_over_gt"] = {
            k: (res[k] - gres[k])
            for k in ("aligned_hf_ratio", "d2_energy", "lowmotion_mse", "fft_hf_ratio")
            if isinstance(res.get(k), float) and isinstance(gres.get(k), float)
        }

    print(json.dumps(out, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
