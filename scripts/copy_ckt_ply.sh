#!/usr/bin/env bash
# 从 list 中的多个 folder 的 ckt/ 子目录复制所有 .ply 文件到 DEST
# 为避免同名覆盖，复制时在文件名前加上 "<folder>_"

set -u

# ===== 在这里编辑 list =====
FOLDERS=(
    caiyunzhuiyue_10
    caiyunzhuiyue_11
    caiyunzhuiyue_12
    caiyunzhuiyue_13
    caiyunzhuiyue_14
    caiyunzhuiyue_15
    caiyunzhuiyue_16
    caiyunzhuiyue_17
    caiyunzhuiyue_18
    caiyunzhuiyue_19
    caiyunzhuiyue_20
    caiyunzhuiyue_21
    caiyunzhuiyue_22
    caiyunzhuiyue_23
    caiyunzhuiyue_24
    caiyunzhuiyue_25
    caiyunzhuiyue_26
    caiyunzhuiyue_27
    caiyunzhuiyue_28
    caiyunzhuiyue_29
)

BASE="/hpc2hdd/home/ntang745/workspace/DualGS/trained_models"
DEST="/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/caiyunzhuiyue/ckt"
# ===========================

mkdir -p "$DEST"

total_copied=0
total_missing=0
total_empty=0

for folder in "${FOLDERS[@]}"; do
    src="$BASE/$folder/ckt"
    if [ ! -d "$src" ]; then
        echo "[MISSING] $src 不存在"
        total_missing=$((total_missing + 1))
        continue
    fi

    # 用 null-delimited 遍历 *.ply，兼容空格/特殊字符
    copied=0
    while IFS= read -r -d '' f; do
        cp -n "$f" "$DEST/${folder}_$(basename "$f")"
        copied=$((copied + 1))
    done < <(find "$src" -maxdepth 1 -type f -name '*.ply' -print0)

    if [ "$copied" -eq 0 ]; then
        echo "[EMPTY]   $src 下没有 .ply 文件"
        total_empty=$((total_empty + 1))
    else
        echo "[OK]      $src  -> $copied 个 .ply"
        total_copied=$((total_copied + copied))
    fi
done

echo "----"
echo "总计复制: $total_copied 个 .ply"
echo "源目录缺失: $total_missing 个"
echo "源目录为空: $total_empty 个"
echo "目标目录: $DEST"