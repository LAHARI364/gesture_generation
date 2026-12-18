# M6B experimental reaction targets
Launch from PROJECT with sbatch milestone6/scripts/submit_m6b.sh.
Use the same command after timeout. Completed recording parts are reused for
unchanged manifest, policy, script and input file sizes and modification times.
The cluster snapshot depends on the inventory report from job 1276310.
Outputs are in manifest order. Match row, listener and speaker stems, t0 and split.
Keep all listener evidence on the target side. A null card masks reaction loss only.

Assume annotation times are seconds in half-open intervals. Reject impossible
spans for the recording. Review timestamp units before training. Overlap must be
at least 0.5 seconds. English keyword rules are approximate and may confuse
subjects or negation. IS labels take priority. Visual cues support amusement
only. Rationale mentions are retained separately. Mask conflicting or unresolved
mentions. The original annotations stay in source JSON. No raw text is exported.

The policy defines permitted categories. The score-column order is unconfirmed.
No categorical lookup is performed. Store means and use dominant-channel
stability >=0.60 and positive median top-two margin. Require >=60% valid
finite movement frames with valence/arousal in [-1,1]. Provisional heuristics:
happy if V>=.35 and A>=.1, sad if V<=-.30 and A<=0, neutral if
abs(V)<=.08 and abs(A)<=.12. Other weak cases are masked.
These choices trade coverage for caution. Review distributions on training data.
Confidence is temporal overlap fraction or stability times coverage, not
calibrated probability. Do not compare across sources. Intensity is normalized
arousal. Exclude imputed intensity from intensity loss. Secondary is unset.
Use human-derived and weak results separately. Neither is gold-standard evaluation.
