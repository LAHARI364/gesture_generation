#!/bin/bash
#SBATCH --job-name=m2_text
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -e
: "${PROJECT:?Source setup_track_a.sh before submission}"
source "$PROJECT/setup_track_a.sh"
cd "$PROJECT/milestone2"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$CACHE_ROOT/transcripts/$SLURM_JOB_ID"
manifest="$SOURCE_CACHE/manifest_subset.csv"
python -u -m scripts.cache_transcripts "$manifest" --inspect
python -u -m scripts.cache_transcripts "$manifest" --out "$out" --limit 100
python -u -m scripts.cache_transcripts "$manifest" --out "$out"
