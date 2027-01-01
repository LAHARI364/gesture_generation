#!/bin/bash
#SBATCH --job-name=stage5_sync
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=slurm_logs/stage5_%j.out
#SBATCH --error=slurm_logs/stage5_%j.err

set -eo pipefail
module load compiler/cuda/12.2
export LD_LIBRARY_PATH="/scratch/scratch26/24ec10047/gesture_project/libs:/home/apps/opt/lib64:/home/apps/opt/lib:$LD_LIBRARY_PATH"
export PATH="/home/apps/DL-CondaPy3.7-new/bin:$PATH"
export HF_HOME="/scratch/scratch26/24ec10047/gesture_project/models/hf"
export TTS_HOME="/scratch/scratch26/24ec10047/gesture_project/models/tts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export COQUI_TOS_AGREED=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

REPO="/scratch/scratch26/24ec10047/gesture_project/gesture_generation"
source /scratch/scratch26/24ec10047/gesture_project/venvs/tts/bin/activate
cd "$REPO"

echo "=== 1. Stage 5 Contract & Shape Unit Tests ==="
python -m unittest -v tests/test_stage5.py

echo "=== 2. Stage 5 Speech-to-Motion Behavioral & SyncNet Verification ==="
python -u scripts/run_stage5_speech_motion_sync.py --num_per_mode 4