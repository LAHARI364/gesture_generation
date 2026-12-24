#!/bin/bash
#SBATCH --job-name=baseline_b0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=slurm_logs/baseline_b0_%j.out
#SBATCH --error=slurm_logs/baseline_b0_%j.err

module load compiler/cuda/12.2
export LD_LIBRARY_PATH="/scratch/scratch26/24ec10047/gesture_project/libs:/home/apps/opt/lib64:/home/apps/opt/lib:$LD_LIBRARY_PATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export FFMPEG_BIN="/home/apps/DL-CondaPy3.7-new/bin/ffmpeg"

source /scratch/scratch26/24ec10047/gesture_project/venvs/convofusion/bin/activate
VERSION_TXT="${TRACK_A_VERSION:-/scratch/scratch26/24na10055/gesture_project/storage/cache/VERSION.txt}"

if [ -f "$VERSION_TXT" ]; then
  python -u /scratch/scratch26/24ec10047/gesture_project/gesture_generation/scripts/run_baseline_b0.py --version "$VERSION_TXT"
else
  python -u /scratch/scratch26/24ec10047/gesture_project/gesture_generation/scripts/run_baseline_b0.py
fi