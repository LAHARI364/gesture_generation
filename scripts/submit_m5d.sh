#!/bin/bash
#SBATCH --job-name=m5_integrate
#SBATCH --account=shreyaai
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/m5d_%j.out
#SBATCH --error=slurm_logs/m5d_%j.err
set -eo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/setup_track_a.sh"
export M5_JOB="$1" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$PROJECT/milestone4"
python -u -m scripts.audit_m5d
