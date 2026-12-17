#!/bin/bash
#SBATCH --partition=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=diag_cuda
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/diag_cuda_%j.out
export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
echo "host=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES-<unset>}]"
echo "SLURM_JOB_GPUS=[${SLURM_JOB_GPUS-<unset>}]"
echo "SLURM_STEP_GPUS=[${SLURM_STEP_GPUS-<unset>}]"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "--- nvidia-smi ---"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
echo "--- /dev/nvidia* ---"
ls -la /dev/nvidia* 2>&1 | head
echo "--- torch (compress env) ---"
/hpc2hdd/home/ntang745/.conda/envs/compress/bin/python -c "
import torch,os
print('CUDA_VISIBLE_DEVICES=',repr(os.environ.get('CUDA_VISIBLE_DEVICES')))
print('available=',torch.cuda.is_available(),'count=',torch.cuda.device_count())
try: print('name=',torch.cuda.get_device_name(0))
except Exception as e: print('ERR',e)
"
echo "--- torch (dualgs env) ---"
/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python -c "
import torch,os
print('available=',torch.cuda.is_available(),'count=',torch.cuda.device_count())
try: print('name=',torch.cuda.get_device_name(0))
except Exception as e: print('ERR',e)
"
