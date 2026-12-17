#!/bin/bash
#SBATCH --partition=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=diag2
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/diag2_%j.out
export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
echo "orig CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES-<unset>}] SLURM_JOB_GPUS=[${SLURM_JOB_GPUS-<unset>}]"
echo "--- nvidia-smi 全部 ---"; nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
echo "--- 试 CUDA_VISIBLE_DEVICES=0 ---"
CUDA_VISIBLE_DEVICES=0 /hpc2hdd/home/ntang745/.conda/envs/compress/bin/python -c "
import torch,os
print('  CVD=',repr(os.environ.get('CUDA_VISIBLE_DEVICES')),'available=',torch.cuda.is_available(),'count=',torch.cuda.device_count())
try:
    print('  name=',torch.cuda.get_device_name(0))
    x=torch.randn(1000,1000,device='cuda'); print('  matmul ok:', float((x@x).sum()))
except Exception as e: print('  ERR',e)
"
