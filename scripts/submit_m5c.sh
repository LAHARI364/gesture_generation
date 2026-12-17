#!/bin/bash
#SBATCH --account=shreyaai
#SBATCH --partition=shared
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --job-name=m5_motion
#SBATCH --output=slurm_logs/m5_%j.out
#SBATCH --error=slurm_logs/m5_%j.err
set -eo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/setup_track_a.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PROJECT/milestone5"
run_motion() {
 python -u -m scripts.m5c --model "$PROJECT/private/SMPLH_NEUTRAL.npz" \
 --manifest "$SOURCE_CACHE/manifest_subset.csv" --out "$PROJECT/storage/cache/m5c" --hands flat --axes flip-yz "$@"
}
run_motion
if [[ ${1:-} == --full ]]; then
    run_motion --full
fi
