# Track A pretraining

This directory uses the parent repository's scripts, schemas, tests and utils. Run Slurm commands from here. The original development snapshot was 5b7b40b.

## Cluster setup

Keep project paths, account details and job numbers in your shell or an ignored file. Set GESTURE_ROOT to your project, GESTURE_PARTNER to the shared project and SBATCH_ACCOUNT to your Slurm allocation. Create logs and runs before submission.

```bash
mkdir -p logs runs
PYTHONPATH=.. python -m unittest -v test_prepare tests.test_m6c tests.test_m6_split tests.test_persona_loader
```

The project must supply setup_track_a.sh for data loading (Python 3.10, NumPy and Pydantic 2) and setup.sh for the offline PyTorch/ConvoFusion environment. They must export PROJECT and PARTNER as appropriate. The jobs expect the versioned Track A cache, shared baseline_convofusion, original model inventory and local T5 weights. Keep these private and outside Git.

## Run order

Submit each script with sbatch, check its logs and report, and export the numeric job ID under the name below before proceeding. Reuse prior verified runs by making their runs directory available here and exporting their IDs. Never commit the run directory.

1. Run `sbatch submit.sh --full` and export DATA_JOB. Inspect summary.json and confirm all rows were read. The original WAV parser can fail on floating-point WAV headers. Use retry_timing.sh for this specific timing failure after a complete read.
2. Run retry_timing.sh and export TIMING_JOB. Require TIMING_OK. Run verify_A11_T5.sh and export VERIFY_JOB. Require PART_A_PASS. The earlier finish_partA.sh is retained for historical reference and was superseded by the T5 verification.
3. Run PartB_pilot.sh and export AUDIO_JOB. The downstream scripts require the 120-step audio adapter. Run PartB_eval.sh and export EVAL_JOB for the development experiments.
4. PartB_B5.sh tests reaction and persona conditioning. PartB_persona.sh compares ordinary and ranking losses. PartB_smoke.sh checks joint updates, recovery and timing. These use development clips drawn from training.
5. PartB_train.sh starts five epochs of audio and personality adapter training using DATA_JOB, VERIFY_JOB and AUDIO_JOB. It freezes ConvoFusion and excludes the reaction branch. Allow 20 GiB temporary scratch space. Set RESUME_JOB to a previous training job with latest.pt to continue an interrupted run. Unset it for a fresh run.

## Evidence before training

The 64-step GPU smoke test recorded 0.104 seconds per batch of 16, 1.86 GiB peak allocated GPU memory and a maximum recovery difference of 3.73e-9. These are pilot measurements. Correct personality did not reliably outperform swapped or average conditioning. Reaction tests used supplied labels. Generated gesture quality remains unevaluated.

The full run uses 22,795 training windows and 4,500 validation windows. It selects best.pt by listener-averaged denoising error without recorded listener audio on 2,695 validation windows from 18 held-out listeners. This is a model-selection metric, not an independent test. Keep the other validation listeners separate.
