#!/bin/bash
#SBATCH --job-name=m3_features
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
set -e
module load compiler/cuda/12.2
source "$PROJECT/setup.sh"
cd "$PROJECT/milestone3"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="$PROJECT/models/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
python -u -m scripts.m3_features extract --batch "${M3_BATCH:-8}"
