#!/bin/bash
set -e
: "${PROJECT:?source your environment}" "${M2_FULL:?set M2_FULL}"
export M3_JOB=${1:-$(cat "$PROJECT/milestone3/latest_job")}
[[ "$M3_JOB" =~ ^[0-9]+$ ]] || exit 1
cd "$PROJECT/milestone4"
options=()
if squeue -h -j "$M3_JOB" -o '%i' 2>/dev/null | grep -qx "$M3_JOB"; then
    options+=(--dependency="afterok:$M3_JOB" --kill-on-invalid-dep=yes)
else
    grep -qx 'MILESTONE 3 COMPLETE' "$PROJECT/slurm_logs/m3_${M3_JOB}.out" || {
        echo "M3 $M3_JOB has no success marker. Check M3 before submitting." >&2
        exit 1
    }
fi
job=$(sbatch --parsable --export=ALL --account="${M4_ACCOUNT:-shreyaai}" \
    --output="$PROJECT/slurm_logs/m4_%j.out" --error="$PROJECT/slurm_logs/m4_%j.err" \
    "${options[@]}" scripts/submit_m4.sh)
echo "${job%%;*}" > latest_job
echo "M4 job $job follows M3 job $M3_JOB"
