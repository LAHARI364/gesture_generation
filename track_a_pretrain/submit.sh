#!/bin/bash
#SBATCH --job-name=gesture_A
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
work="$SLURM_SUBMIT_DIR"
home_project="${GESTURE_ROOT:?Set GESTURE_ROOT}"
cd "$home_project"
setup="${GESTURE_SETUP:-$home_project/setup_track_a.sh}"
if [ ! -r "$setup" ]; then setup="$home_project/setup.sh"; fi
test -r "$setup" || { echo "Missing setup in $home_project" >&2; exit 1; }
source "$setup"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "Using $setup and $(command -v python)"
python -V
export PYTHONPATH="$SLURM_SUBMIT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest -v test_prepare tests.test_m6c tests.test_m6_split tests.test_persona_loader
python -u prepare.py --version "${TRACK_A_VERSION:-$home_project/storage/cache/VERSION.txt}" \
 --partner "${GESTURE_PARTNER:?Set GESTURE_PARTNER}" \
 --out "$work/runs/$SLURM_JOB_ID" "$@"
