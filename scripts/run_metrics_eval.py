#!/usr/bin/env python3
"""用**仓库原生** metrics.py 跑评测，只做两处必要的包装（不改 metrics.py 本体）。

为什么需要包装
--------------
metrics.py 的 `evaluate()` 里有两处在本项目规模下会直接 OOM：

1. `readImages()` 把该 scene 的**全部**图像一次性 `.cuda()`：
       2048x1500x3 float32 = 36.9 MB/张
       2109 帧 x (renders + gt) = 155 GB  -> 任何卡都放不下
   解法：**按分块建 scene 目录**。metrics.py 自己的
   `for method in os.listdir(test_dir)` 循环天然支持一个 scene 下多个
   "method" 子目录，每个子目录各算各的 —— 所以分块是 metrics.py 的原生能力，
   不需要改它的代码。分块后单块常驻显存 = 块大小 x 2 x 36.9 MB。

2. 全程没有 `torch.no_grad()`：`ssims.append(ssim(...))` 把带计算图的标量
   一直留在列表里，2109 帧的 VGG16 激活图累积到 TB 级。
   解法：`torch.set_grad_enabled(False)`。**数值完全等价**，只是不建图。

另外 LPIPS：metrics.py 逐帧调用 `lpipsPyTorch.lpips()`，而该函数每次都
**新建**一个 VGG16（加载 528MB 权重），2109 帧 x 2 个 model = 4218 次。
这里缓存 criterion 实例。

缓存是否改变数值？——不会。lpipsPyTorch 的 VGG16 **没有调用 .eval()**，
BatchNorm 处于 train 模式，其归一化用的是**当前 batch 的统计量**
（而非 running stats），所以输出只取决于输入图像，与实例的 running stats 无关。
`--verify_cache` 会实测确认这一点。
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import metrics as metrics_mod  # noqa: E402  仓库原生 metrics.py

_LPIPS_CACHE = {}


def cached_lpips(x, y, net_type="alex", version="0.1"):
    """与 lpipsPyTorch.lpips() 同语义，但复用 criterion 实例。"""
    device = x.device
    key = (net_type, version, str(device))
    if key not in _LPIPS_CACHE:
        from lpipsPyTorch.modules.lpips import LPIPS

        _LPIPS_CACHE[key] = LPIPS(net_type, version).to(device)
    with torch.no_grad():
        return _LPIPS_CACHE[key](x, y)


def verify_cache(n=4):
    """实测：新建实例 vs 缓存实例，数值是否一致。"""
    from lpipsPyTorch import lpips as lpips_orig

    torch.manual_seed(0)
    diffs = []
    for i in range(n):
        a = torch.rand(1, 3, 256, 256, device="cuda")
        b = (a * 0.8 + 0.1).clamp(0, 1)
        with torch.no_grad():
            v_fresh = float(lpips_orig(a, b, net_type="vgg"))
            v_cached = float(cached_lpips(a, b, net_type="vgg"))
        diffs.append(abs(v_fresh - v_cached))
        print(f"  pair {i}: fresh={v_fresh:.8f} cached={v_cached:.8f} diff={diffs[-1]:.3e}")
    mx = max(diffs)
    print(f"[verify] max |fresh - cached| = {mx:.3e} -> {'IDENTICAL' if mx < 1e-6 else 'DIFFERENT!'}")
    return mx < 1e-6


def aggregate(scene_dir, out_json):
    """把 metrics.py 写出的分块结果合并成一份汇总。"""
    pv_path = os.path.join(scene_dir, "per_view.json")
    rs_path = os.path.join(scene_dir, "results.json")
    if not os.path.exists(pv_path):
        print(f"[agg] no per_view.json in {scene_dir}")
        return None
    per_view = json.load(open(pv_path))
    res = json.load(open(rs_path)) if os.path.exists(rs_path) else {}

    flat = {"SSIM": {}, "PSNR": {}, "LPIPS": {}}
    for chunk, metrics in per_view.items():
        for m in flat:
            flat[m].update(metrics.get(m, {}))

    import numpy as np

    summary = {"scene_dir": scene_dir, "chunks": sorted(per_view.keys()),
               "n_chunks": len(per_view), "n_frames": len(flat["PSNR"])}
    for m in flat:
        vals = list(flat[m].values())
        summary[f"{m}_mean"] = float(np.mean(vals)) if vals else None
        summary[f"{m}_median"] = float(np.median(vals)) if vals else None
        summary[f"{m}_min"] = float(np.min(vals)) if vals else None
        summary[f"{m}_max"] = float(np.max(vals)) if vals else None
    summary["per_chunk"] = res
    if out_json:
        with open(out_json, "w") as f:
            json.dump({"summary": summary, "per_view": flat}, f, indent=2)
        print(f"[agg] wrote {out_json}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_paths", nargs="+", required=True,
                    help="scene 目录（含 train/<chunk>/{renders,gt}）")
    ap.add_argument("--verify_cache", action="store_true")
    ap.add_argument("--agg_out", default="", help="合并汇总 json 路径")
    ap.add_argument("--skip_eval", action="store_true", help="只做汇总，不重算")
    args = ap.parse_args()

    if args.verify_cache:
        ok = verify_cache()
        if not ok:
            print("[verify] cached LPIPS differs from fresh -- aborting")
            return 2

    if not args.skip_eval:
        # 关键：不建计算图（数值等价，避免 OOM）
        torch.set_grad_enabled(False)
        # 关键：复用 LPIPS criterion（数值等价，省 4218 次权重加载）
        metrics_mod.lpips = cached_lpips
        metrics_mod.evaluate(args.model_paths)

    summaries = []
    for sd in args.model_paths:
        out = args.agg_out
        if len(args.model_paths) > 1 and out:
            base, ext = os.path.splitext(out)
            out = f"{base}_{os.path.basename(sd.rstrip('/'))}{ext}"
        s = aggregate(sd, out)
        if s:
            summaries.append(s)
            print(json.dumps({k: v for k, v in s.items() if k != "per_chunk"},
                             indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
