# Experimental anchored motion
Requires M5A scripts/m5_fk.py. Submit from PROJECT with
`sbatch milestone5/scripts/submit_m5c.sh --full`. Omit --full for pilot only.
A 100-pair pilot runs first. Use the same command after timeout, with unchanged inputs.
Do not start overlapping runs. Each configuration gets a distinct directory.

Neutral-shape FK with zero input translation retains joint rotations, including global orientation.
Raw source_translation and source_valid arrays are stored at original recording rate in each archive.
Read window keys from the manifest formatted to two decimal places and valid_<key> for masks.
Use the manifest FPS and t0. The output is 25 Hz, 100x189, with masked samples zeroed.
The Python CLI also accepts --translation original for comparison (without anchored quality gate).
Mapping follows M5B. Head and toe ends are estimated. Flat hand convention remains provisional.
preview.svg shows three valid poses of the first available window from front and side.
Inspect clipping, posture and wrists. Blue indicates left arm and orange right.
Quality guardrails are exploratory: no empty windows, >=99% head above hips,
median and p95 mean joint displacement <=0.02 and <=0.08 model units per adjacent valid frame.
These do not validate anatomical accuracy or FGD compatibility.
If quality fails, inspect the report in stdout before proceeding.
Keep outputs private. No trained model, data, or licensed weights in Git.
