#!/bin/bash
set -e
: "${PROJECT:?Set PROJECT to your scratch project}"
: "${M2_FULL:?Set M2_FULL to the passing full transcript directory}"
source "$PROJECT/setup.sh"
cd "$PROJECT/milestone3"
mkdir -p "$PROJECT/slurm_logs" "$PROJECT/models"
export M2_FULL PROJECT
if [ "${1:-}" != resume ]; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    python -u -m scripts.m3_features prepare
fi
python - <<'PY'
import os
from pathlib import Path
from scripts.m3_features import index, select
jobs, meta = index(Path(os.environ["M2_FULL"]), Path(os.environ["PARTNER"])/"storage/cache/manifest_subset.csv")
print("Input", meta)
print("WavLM windows", sum(map(len,jobs.values())), "speaker windows",sum(len(select(j,"text_emotion")) for j in jobs.values()))
PY
if squeue -h -u "$USER" -n m3_features | grep -q .; then
    echo "An m3_features job is already queued or running."
    exit 1
fi
job=$(sbatch --parsable --account="${M3_ACCOUNT:-shreyaai}" --export=ALL \
    --output="$PROJECT/slurm_logs/m3_%j.out" --error="$PROJECT/slurm_logs/m3_%j.err" scripts/submit_m3.sh)
echo "${job%%;*}" > "$PROJECT/milestone3/latest_job"
echo "Submitted $job"
