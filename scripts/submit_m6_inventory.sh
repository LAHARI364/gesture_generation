#!/bin/bash
#SBATCH --job-name=m6_inventory
#SBATCH --account=shreyaai
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/m6a_%j.out
#SBATCH --error=slurm_logs/m6a_%j.err
set -eo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/setup_track_a.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$PROJECT/milestone6"
python -u scripts/m6_inventory.py "$SOURCE_CACHE/manifest_subset.csv" "$PARTNER/storage/data" "$PROJECT/reports/m6a_${SLURM_JOB_ID}.json"
