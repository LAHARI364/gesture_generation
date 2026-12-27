#!/bin/bash
#SBATCH --job-name=b0_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=slurm_logs/b0_full_%j.out
#SBATCH --error=slurm_logs/b0_full_%j.err

set -eo pipefail
module load compiler/cuda/12.2
export LD_LIBRARY_PATH="/scratch/scratch26/24ec10047/gesture_project/libs:/home/apps/opt/lib64:/home/apps/opt/lib:$LD_LIBRARY_PATH"
export PATH="/home/apps/DL-CondaPy3.7-new/bin:$PATH"
export HF_HOME="/scratch/scratch26/24ec10047/gesture_project/models/hf"
export TTS_HOME="/scratch/scratch26/24ec10047/gesture_project/models/tts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export COQUI_TOS_AGREED=1

REPO="/scratch/scratch26/24ec10047/gesture_project/gesture_generation"

echo "=== Stage A: Steps 1-3 + 5 (Qwen2.5 + XTTS-v2) ==="
source /scratch/scratch26/24ec10047/gesture_project/venvs/tts/bin/activate
python -u "$REPO/scripts/run_b0_stage_tts.py"
deactivate

echo "=== Stage B: Steps 6-7 + SyncNet (Wav2Lip + LSE-C/LSE-D) ==="
source /scratch/scratch26/24ec10047/gesture_project/venvs/render/bin/activate
python -u "$REPO/scripts/run_b0_render_syncnet.py"