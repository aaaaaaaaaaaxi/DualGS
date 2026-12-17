#!/bin/bash
#SBATCH --job-name=dualgs_hmx_870_880
#SBATCH --partition=i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/slurm_huangmeixi_870_880_%j.out

# 与 run.sh 中 huangmeixi_870_880 那条命令一致，只是包了一层 slurm，
# 便于在无 GPU 的管理节点上直接提交（等价于 srun --pty bash 后再手动 nohup）。
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate dualgs

cd /hpc2hdd/home/ntang745/workspace/DualGS

# --- GPU 占用采样器 ---------------------------------------------------
# 集群策略：显存/利用率需持续高于 20%，否则连续 9 小时后作业会被管理员结束。
# 作业内 nvidia-smi 只枚举出被分配的那一张卡（index 0），不能用 -i 过滤。
nohup bash scripts/gpu_sampler.sh logs/gpu_usage_huangmeixi_870_880.csv > /dev/null 2>&1 &
SAMPLER_PID=$!
trap 'kill $SAMPLER_PID 2>/dev/null' EXIT

python train.py \
  -s /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  -m /hpc2hdd/home/ntang745/workspace/DualGS/trained_models/huangmeixi_870_880 \
  --frame_st 870 --frame_ed 880 \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > logs/train_huangmeixi_870_880.log 2>&1
