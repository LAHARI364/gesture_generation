#!/bin/bash
#SBATCH --job-name=baseline_b0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm_logs/baseline_b0_%j.out
#SBATCH --error=slurm_logs/baseline_b0_%j.err

module load compiler/cuda/12.2
export LD_LIBRARY_PATH="/home/apps/opt/lib64:/home/apps/opt/lib:/scratch/scratch26/24ec10047/gesture_project/miniconda3/envs/listener_base/lib:/scratch/scratch26/24ec10047/gesture_project/miniconda3/lib:$LD_LIBRARY_PATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

source /scratch/scratch26/24ec10047/gesture_project/venvs/convofusion/bin/activate
python -u /scratch/scratch26/24ec10047/gesture_project/gesture_generation/scripts/run_baseline_b0.py