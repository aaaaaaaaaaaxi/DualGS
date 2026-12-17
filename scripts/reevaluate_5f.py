#!/usr/bin/env python3
"""核对每一段的产出，把失败/缺失的段退回 DEFERRED 待重投。

判定依据
--------
1) 作业终态是 FAILED / CANCELLED / TIMEOUT / OUT_OF_MEMORY -> 段没跑出来。
2) 作业 COMPLETED 但产出文件数不足（ckt / track 的 ply 数应等于段帧数）
   -> 段没跑完。
3) 作业还 PENDING / RUNNING -> 不动。

对 status=NODE 的段（整节点 8 卡作业）：同一作业号下的 8 段共享一个作业终态，
但产出要逐段查 —— 只要有一段产出不全就单独退回那几段。

产出目录: trained_models/lilang_new_5f/huangmeixi_<st>_<ed>/
    ctk/*.ply         段内每帧一个
    track/ckt/*.ply   段内每帧一个
    joint_opt/*.npz   比段帧数少 1（首帧没有 joint）—— 不作为判据
"""
import glob
import os
import subprocess
import sys

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_5f.tsv")
OUT_ROOT = os.path.join(ROOT, "trained_models", "lilang_new_5f")
HDR = ["frame_st", "frame_ed", "frames", "partition", "gpu", "jobid", "status"]
BAD_STATES = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
              "BOOT_FAIL", "DEADLINE", "PREEMPTED"}


def read_manifest():
    rows = []
    with open(MANIFEST) as f:
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) == len(HDR):
                rows.append(dict(zip(HDR, c)))
    return rows


def write_manifest(rows):
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w") as f:
        f.write("\t".join(HDR) + "\n")
        for r in rows:
            f.write("\t".join(str(r[h]) for h in HDR) + "\n")
    os.replace(tmp, MANIFEST)


def job_states():
    """jobid -> state；squeue 优先（运行中的作业 sacct 还没落盘）"""
    st = {}
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%i %T"], capture_output=True, text=True)
    for line in r.stdout.strip().split("\n"):
        p = line.split()
        if len(p) == 2:
            st[p[0]] = p[1]
    r = subprocess.run(["sacct", "-X", "-S", "2026-11-09", "--format=JobID,State",
                        "-P", "-n"], capture_output=True, text=True)
    for line in r.stdout.strip().split("\n"):
        p = line.split("|")
        if len(p) == 2 and p[0].strip():
            st.setdefault(p[0].strip(), p[1].split()[0])
    return st


def output_counts(st, ed):
    d = os.path.join(OUT_ROOT, f"huangmeixi_{st}_{ed}")
    ckt = len(glob.glob(os.path.join(d, "ckt", "*.ply")))
    track = len(glob.glob(os.path.join(d, "track", "ckt", "*.ply")))
    return ckt, track


def main():
    rows = read_manifest()
    states = job_states()

    reverted = []
    for r in rows:
        if r["status"] not in ("OK", "NODE"):
            continue
        st, ed = int(r["frame_st"]), int(r["frame_ed"])
        need = ed - st
        jid = (r["jobid"] or "").strip()
        state = states.get(jid)

        if state in BAD_STATES:
            reverted.append((st, ed, f"作业{jid}={state}"))
            r["status"] = "DEFERRED"
            r["jobid"] = ""
            r["partition"] = ""
            continue

        ckt, track = output_counts(st, ed)
        if ckt >= need and track >= need:
            continue

        if state is None:
            # 作业已经不在队列里（sacct 过期），但产出不全 -> 退回重投
            reverted.append((st, ed, f"产出缺失 ckt={ckt} track={track}"))
            r["status"] = "DEFERRED"
            r["jobid"] = ""
            r["partition"] = ""
        elif state in ("COMPLETED",):
            reverted.append((st, ed, f"COMPLETED但产出不足 ckt={ckt} track={track}"))
            r["status"] = "DEFERRED"
            r["jobid"] = ""
            r["partition"] = ""

    if reverted:
        write_manifest(rows)
    print(f"核对 {len(rows)} 段，退回 {len(reverted)} 段待重投")
    for st, ed, why in reverted[:30]:
        print(f"  {st}-{ed}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
