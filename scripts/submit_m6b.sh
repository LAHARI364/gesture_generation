#!/bin/bash
#SBATCH --job-name=m6_targets
#SBATCH --account=shreyaai
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/m6b_%j.out
#SBATCH --error=slurm_logs/m6b_%j.err
set -eo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/setup_track_a.sh"
cd "$PROJECT/milestone6"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u -m scripts.m6_labels
