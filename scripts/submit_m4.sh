#!/bin/bash
#SBATCH --job-name=m4_audit
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
set -e
umask 077
source "$PROJECT/setup_track_a.sh"
cd "$PROJECT/milestone4"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
M3_DIR=$(awk '/^Output: / {dir=$2} END {print dir}' "$PROJECT/slurm_logs/m3_${M3_JOB}.out")
if [[ -z "$M3_DIR" || ! -s "$M3_DIR/COMPLETE.json" ]]; then
    echo "No completed cache from M3 job $M3_JOB" >&2
    exit 1
fi
mkdir -p "$REPORT_ROOT"
python -u -m scripts.audit_m4 "$SOURCE_CACHE" "$M2_FULL" "$M3_DIR" "$REPORT_ROOT/m4_${SLURM_JOB_ID}.json"
