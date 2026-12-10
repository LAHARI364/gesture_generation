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
PYTHON_LIB_DIR=$(dirname $(find /scratch/scratch26/24ec10047/gesture_project /home/apps -name "libpython3.10.so.1.0" 2>/dev/null | head -n 1))
export LD_LIBRARY_PATH="$PYTHON_LIB_DIR:$LD_LIBRARY_PATH"

source /scratch/scratch26/24ec10047/gesture_project/venvs/convofusion/bin/activate
python /scratch/scratch26/24ec10047/gesture_project/gesture_generation/scripts/run_baseline_b0.py