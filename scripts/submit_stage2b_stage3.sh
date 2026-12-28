#!/bin/bash
#SBATCH --job-name=stage2b_3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm_logs/stage2b_3_%j.out
#SBATCH --error=slurm_logs/stage2b_3_%j.err

set -eo pipefail
module load compiler/cuda/12.2
export LD_LIBRARY_PATH="/scratch/scratch26/24ec10047/gesture_project/libs:/home/apps/opt/lib64:/home/apps/opt/lib:$LD_LIBRARY_PATH"
export PATH="/home/apps/DL-CondaPy3.7-new/bin:$PATH"
export HF_HOME="/scratch/scratch26/24ec10047/gesture_project/models/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

REPO="/scratch/scratch26/24ec10047/gesture_project/gesture_generation"
source /scratch/scratch26/24ec10047/gesture_project/venvs/tts/bin/activate
cd "$REPO"

echo "=== 1. Unit Tests ==="
python -m unittest -v tests/test_stage2b_stage3.py

echo "=== 2. Stage 2 (Person B): 8 Personas x 120 Stimuli Divergence Benchmark ==="
python -u scripts/test_persona_divergence.py --num_stimuli 120 --use_llm

echo "=== 3. Stage 3: 20-Clip Track A Contract Integration Sync ==="
python -u scripts/run_stage3_contract_sync.py --num_clips 20 --use_llm