#!/usr/bin/env python3
"""DualGS 重建全流程 GPU 时间台账。

从 .segplan/manifest_100f.tsv 读作业号，用 sacct 取每个作业的
状态 / 节点 / 起止时间 / 分配到的 GPU 数，算出 GPU·h（GPU 数 × 运行时长），
输出两份文件：

    .segplan/gpu_time_100f.tsv   每段一行的原始台账（可再加工）
    .segplan/gpu_time_100f.md    人看的汇总：分段表 + 全流程 GPU 时间 + 预估

用法：
    python3 scripts/gpu_time_ledger.py                # 刷新台账
    python3 scripts/gpu_time_ledger.py --manifest .segplan/manifest_100f.tsv
"""
import argparse
import os
import re
import subprocess
import time
from datetime import datetime, timedelta

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
DEFAULT_MANIFEST = os.path.join(ROOT, ".segplan", "manifest_100f.tsv")
DEFAULT_TSV = os.path.join(ROOT, ".segplan", "gpu_time_100f.tsv")
DEFAULT_MD = os.path.join(ROOT, ".segplan", "gpu_time_100f.md")

# 上一轮同数据集 100 帧段的实测均值（A800、节点空闲时）：约 15.6 min/帧。
# 没有已完成样本时用它做预估。
FALLBACK_MIN_PER_FRAME = 15.6

DONE_STATES = {"COMPLETED"}
BAD_STATES = {"FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY",
              "PREEMPTED", "BOOT_FAIL"}


def elapsed_to_h(el):
    """'1-03:12:45' -> 27.21 ; '16:24:40' -> 16.41（小时）。"""
    el = (el or "").strip()
    if not el or el in ("N/A", "INVALID"):
        return None
    days = 0
    if "-" in el:
        d, el = el.split("-", 1)
        try:
            days = int(d)
        except ValueError:
            return None
    parts = el.split(":")
    try:
        vals = [float(x) for x in parts]
    except ValueError:
        return None
    while len(vals) < 3:
        vals.insert(0, 0.0)
    return days * 24 + vals[0] + vals[1] / 60.0 + vals[2] / 3600.0


def parse_gres(tres):
    """AllocTRES 里取 GPU 数量：优先通用 gres/gpu=N，否则 gres/gpu:TYPE=N。"""
    m = re.search(r"gres/gpu=(\d+)", tres or "")
    if m:
        return int(m.group(1))
    m = re.search(r"gres/gpu:[a-z0-9]+=(\d+)", tres or "")
    if m:
        return int(m.group(1))
    return 0


def parse_dt(s):
    s = (s or "").strip()
    if not s or s in ("N/A", "Unknown", "INVALID", ""):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt)
        except ValueError:
            continue
    return None


def query_sacct(jobids):
    """一次查所有作业，返回 {jobid: dict}。"""
    if not jobids:
        return {}
    out = {}
    # 分批查询，避免命令行过长
    for i in range(0, len(jobids), 40):
        chunk = ",".join(jobids[i:i + 40])
        r = subprocess.run(
            ["sacct", "-X", "-j", chunk, "--start", "2026-01-01",
             "--format=JobIDRaw,State,Elapsed,Start,End,NodeList,AllocTRES%60",
             "-n", "-P"],
            capture_output=True, text=True)
        for line in r.stdout.splitlines():
            c = line.split("|")
            if len(c) < 7:
                continue
            jid, state, el, start, end, node, tres = c[0], c[1], c[2], c[3], c[4], c[5], c[6]
            if "." in jid:          # .batch / .extern 之类，作业级记录已在上面
                continue
            out[jid] = {
                "state": state.split()[0] if state else "UNKNOWN",
                "elapsed_h": elapsed_to_h(el),
                "start": start, "end": end,
                "node": node,
                "gpus": parse_gres(tres),
                "tres": tres,
            }
    return out


def frames_done(model_name):
    """该段已落盘的帧数（ckt/point_cloud_*.ply），用于算真实的每帧速率。"""
    d = os.path.join(ROOT, "trained_models", model_name, "ckt")
    if not os.path.isdir(d):
        return 0
    n = 0
    for fn in os.listdir(d):
        m = re.match(r"point_cloud_(\d+)\.ply$", fn)
        if m:
            n += 1
    return n


def read_manifest(path):
    if not os.path.isfile(path):
        raise SystemExit(f"找不到清单: {path}")
    with open(path) as f:
        hdr = f.readline().strip().split("\t")
        rows = []
        for line in f:
            if not line.strip():
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != len(hdr):
                continue
            rows.append(dict(zip(hdr, cols)))
    return hdr, rows


def refresh(args):
    """算一次并写盘，返回摘要行。"""
    return _refresh(args)


def _refresh(args):
    hdr, rows = read_manifest(args.manifest)
    acct = query_sacct([r["jobid"] for r in rows if r.get("jobid")])

    now = datetime.now()
    recs = []
    for r in rows:
        a = acct.get(r.get("jobid", ""), {})
        state = a.get("state", "PENDING" if r.get("jobid") else "NOT_SUBMITTED")
        el_h = a.get("elapsed_h")
        gpus = a.get("gpus") or 1
        gpu_h = el_h * gpus if el_h else None
        start = parse_dt(a.get("start"))
        end = parse_dt(a.get("end"))
        sub = parse_dt(r.get("submit_time", ""))
        wait_h = (start - sub).total_seconds() / 3600.0 if (start and sub) else None
        mn = r.get("model_name", "")
        fd = frames_done(mn) if mn else 0
        obs_mpf = (el_h * 60.0 / fd) if (el_h and fd) else None
        recs.append({
            "frame_st": int(r["frame_st"]), "frame_ed": int(r["frame_ed"]),
            "frames": int(r["frames"]), "model_name": mn,
            "frames_done": fd, "obs_mpf": obs_mpf,
            "jobid": r.get("jobid", ""), "partition": r.get("partition", ""),
            "gpu": r.get("gpu", ""), "time_limit": r.get("time_limit", ""),
            "state": state, "node": a.get("node", ""),
            "start": a.get("start", ""), "end": a.get("end", ""),
            "elapsed_h": el_h, "gpus": gpus, "gpu_h": gpu_h,
            "wait_h": wait_h,
            "min_per_frame": (el_h * 60.0 / int(r["frames"]))
            if (el_h and int(r["frames"])) else None,
        })

    # ---------- 统计 ----------
    done = [x for x in recs if x["state"] in DONE_STATES]
    running = [x for x in recs if x["state"] == "RUNNING"]
    pending = [x for x in recs if x["state"] in ("PENDING", "CONFIGURING",
                                                 "COMPLETING", "NOT_SUBMITTED")]
    bad = [x for x in recs if x["state"] in BAD_STATES]

    aborted_gpu_h = sum(x["gpu_h"] for x in bad if x["gpu_h"])
    used_gpu_h = sum(x["gpu_h"] for x in done + running + bad if x["gpu_h"])
    done_frames = sum(x["frames"] for x in done)
    done_gpu_h = sum(x["gpu_h"] for x in done if x["gpu_h"])

    # 预估：已完成段的实测 min/帧；没有就用上一轮经验值
    if done:
        mpf = sum(x["elapsed_h"] * 60.0 / x["frames"] for x in done) / len(done)
        mpf_src = "实测"
    else:
        mpf = FALLBACK_MIN_PER_FRAME
        mpf_src = "上一轮经验值"
    # --- 帧级预估：已落盘帧数 / 已跑时长 = 该段真实速率 ---
    running_rates = [x["obs_mpf"] for x in running if x["obs_mpf"]]
    done_rates = [x["obs_mpf"] for x in done if x["obs_mpf"]]
    all_rates = running_rates + done_rates
    if all_rates:
        med_rate = sorted(all_rates)[len(all_rates) // 2]
        rate_src = "帧级实测中位数"
    else:
        med_rate = FALLBACK_MIN_PER_FRAME
        rate_src = "上一轮经验值"

    # 运行中段：已跑的 + 按自身速率算剩余
    rem_running_h = 0.0
    for x in running:
        rate = x["obs_mpf"] or med_rate
        left = max(0, x["frames"] - x["frames_done"])
        rem_running_h += left * rate / 60.0
    # 排队/被取消段：按中位速率整段估
    todo_segs = pending + bad
    est_pending_h = sum(x["frames"] * med_rate / 60.0 for x in todo_segs)

    starts = [d for d in (parse_dt(x["start"]) for x in recs) if d]
    ends = [d for d in (parse_dt(x["end"]) for x in recs) if d]
    span_start = min(starts) if starts else None
    span_end = max(ends + [now]) if (ends or starts) else None
    wall_h = (span_end - span_start).total_seconds() / 3600.0 if span_start else 0.0

    total_frames = sum(x["frames"] for x in recs)
    projected_total_gpu_h = (done_gpu_h
                             + sum(x["gpu_h"] for x in running if x["gpu_h"])
                             + rem_running_h + est_pending_h)

    # ---------- 写 TSV ----------
    os.makedirs(os.path.dirname(args.tsv), exist_ok=True)
    cols = ["frame_st", "frame_ed", "frames", "frames_done", "jobid", "partition",
            "gpu", "state", "node", "start", "end", "elapsed_h", "gpus", "gpu_h",
            "wait_h", "obs_mpf", "model_name"]
    with open(args.tsv, "w") as f:
        f.write("\t".join(cols) + "\n")
        for x in recs:
            f.write("\t".join(
                "" if x[c] is None else
                (f"{x[c]:.2f}" if c in ("elapsed_h", "gpu_h", "wait_h", "obs_mpf")
                 else str(x[c]))
                for c in cols) + "\n")

    # ---------- 写 Markdown ----------
    by_part = {}
    for x in recs:
        by_part.setdefault(x["partition"], []).append(x)

    with open(args.md, "w") as f:
        f.write("# lilang_new 100 帧分段重建 —— GPU 时间台账\n\n")
        f.write(f"- 数据源：`/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new`\n")
        f.write(f"- 仓库：`/hpc2hdd/home/ntang745/workspace/DualGS`（train.py, DualGS）\n")
        f.write(f"- 分段：{len(recs)} 段 × 100 帧（末段 {recs[-1]['frames']} 帧），"
                f"共 {total_frames} 帧，覆盖 110-2218\n")
        f.write(f"- 输出：`trained_models/lilang_new_100f/segments/huangmeixi_<st>_<ed>`\n")
        f.write(f"- 本次刷新时间：{now.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## 全流程 GPU 时间\n\n")
        f.write("| 指标 | 数值 |\n|---|---|\n")
        f.write(f"| 分段数 / 帧数 | {len(recs)} 段 / {total_frames} 帧 |\n")
        f.write(f"| 已完成 | {len(done)} 段 / {done_frames} 帧 |\n")
        f.write(f"| 运行中 | {len(running)} 段 |\n")
        f.write(f"| 排队中 | {len(pending)} 段 |\n")
        f.write(f"| 异常 | {len(bad)} 段 |\n")
        f.write(f"| **已消耗 GPU 时间** | **{used_gpu_h:.1f} GPU·h**（已完成 {done_gpu_h:.1f}"
                f" + 运行中 {sum(x['gpu_h'] for x in running if x['gpu_h']):.1f}"
                f" + 被取消/失败 {aborted_gpu_h:.1f}）|\n")
        f.write(f"| 每帧耗时（已完成段均值 / {mpf_src}） | {mpf:.1f} min/帧 |\n")
        f.write(f"| 每帧耗时（{rate_src}） | {med_rate:.1f} min/帧 |\n")
        f.write(f"| 运行中段剩余预计 | {rem_running_h:.0f} GPU·h |\n")
        f.write(f"| **全流程 GPU 时间预估** | **{projected_total_gpu_h:.0f} GPU·h**"
                f"（已完成 {done_gpu_h:.0f} + 运行中 {sum(x['gpu_h'] for x in running if x['gpu_h']):.0f}"
                f" + 运行中剩余 {rem_running_h:.0f}"
                f" + 待跑/待重投 {est_pending_h:.0f}）|\n")
        f.write(f"| 流水线墙钟跨度 | {wall_h:.1f} h（{span_start.strftime('%m-%d %H:%M') if span_start else '-'} 起）|\n")
        avg_seg = f"{done_gpu_h / len(done):.1f}" if done else "-"
        f.write(f"| 平均每段 | {avg_seg} GPU·h（按已完成段）|\n\n")

        f.write("## 分段明细\n\n")
        f.write("| 帧段 | 帧数 | 已落盘 | 作业 | 分区 | 状态 | 节点 | 运行时长 | GPU·h | 实测 min/帧 | 排队 h |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for x in recs:
            el = f"{x['elapsed_h']:.2f}" if x["elapsed_h"] else "-"
            gh = f"{x['gpu_h']:.2f}" if x["gpu_h"] else "-"
            mpf_s = f"{x['obs_mpf']:.1f}" if x["obs_mpf"] else "-"
            wt = f"{x['wait_h']:.2f}" if x["wait_h"] is not None else "-"
            f.write(f"| {x['frame_st']}-{x['frame_ed']-1} | {x['frames']} | {x['frames_done']} | "
                    f"{x['jobid'] or '-'} | {x['partition']} | {x['state']} | {x['node'] or '-'} | "
                    f"{el} | {gh} | {mpf_s} | {wt} |\n")
        f.write("\n> 运行中作业的 min/帧 只是已开始部分的瞬时值（首帧 3 万次迭代的 JointGS "
                "训练占了大头），不参与预估——预估只用已完成段。\n\n")

        f.write("## 分区分布\n\n")
        f.write("| 分区 | 段数 | 已完成 | 运行中 | 排队 | GPU·h |\n|---|---|---|---|---|---|\n")
        for p, xs in sorted(by_part.items()):
            d = sum(1 for x in xs if x["state"] in DONE_STATES)
            rr = sum(1 for x in xs if x["state"] == "RUNNING")
            pp = sum(1 for x in xs if x["state"] in ("PENDING", "CONFIGURING", "NOT_SUBMITTED"))
            g = sum(x["gpu_h"] for x in xs if x["gpu_h"])
            f.write(f"| {p} | {len(xs)} | {d} | {rr} | {pp} | {g:.1f} |\n")
        f.write("\n")

        if bad:
            f.write("## 异常段（需补投）\n\n")
            for x in bad:
                gh = f"{x['gpu_h']:.2f}" if x["gpu_h"] else "-"
                f.write(f"- {x['frame_st']}-{x['frame_ed']-1} 作业 {x['jobid']} "
                        f"分区 {x['partition']} 状态 {x['state']} 已耗 {gh} GPU·h\n")
            f.write("\n补投：`python3 scripts/submit_lilang_new_100f.py --retry-failed`\n\n")

    summary = [
        f"分段 {len(recs)} | 完成 {len(done)} | 运行 {len(running)} | 排队 {len(pending)} | 异常 {len(bad)}",
        f"已消耗 {used_gpu_h:.1f} GPU·h | 全流程预估 {projected_total_gpu_h:.0f} GPU·h "
        f"({med_rate:.1f} min/帧, {rate_src})",
        f"运行中剩余 {rem_running_h:.0f} GPU·h | 待跑/待重投 {est_pending_h:.0f} GPU·h "
        f"({len(todo_segs)} 段)",
    ]
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--tsv", default=DEFAULT_TSV)
    ap.add_argument("--md", default=DEFAULT_MD)
    ap.add_argument("--watch", type=int, default=0,
                    help="持续刷新，每 N 分钟一次（0 = 只跑一次）")
    args = ap.parse_args()

    while True:
        summary = refresh(args)
        print(f"[{datetime.now().strftime('%m-%d %H:%M:%S')}] "
              f"台账已刷新: {args.tsv}")
        for line in summary:
            print("  " + line)
        if not args.watch:
            return 0
        time.sleep(args.watch * 60)


if __name__ == "__main__":
    raise SystemExit(main())
