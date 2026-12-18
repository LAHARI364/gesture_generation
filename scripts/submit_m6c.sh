#!/bin/bash
#SBATCH --job-name=m6_audit
#SBATCH --account=shreyaai
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/m6c_%j.out
#SBATCH --error=slurm_logs/m6c_%j.err
set -eo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/setup_track_a.sh"
cd "$PROJECT/milestone6c"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u -m scripts.audit_m6c "$1"
