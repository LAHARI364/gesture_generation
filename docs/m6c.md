# Track A integration
Run scripts/pack_m6c.py from the repository root. Paste its stdout in the
authenticated cluster shell. Submit milestone6c/scripts/submit_m6c.sh from
PROJECT with the successful M6B job number as argument. The audit expects
the M5D job 1275883 snapshot. It reads existing caches and writes
reports/m6c_JOB.json as a candidate master version. Review coverage,
timestamp assumptions, minority categories and masks before publication.
The version contains internal filesystem paths. Keep it on the cluster.
The audit measures consistency, not label accuracy or FGD validity.

    from utils.track_a import TrackA
    train = TrackA.open(version_path, split="train")
    (inputs, speaker_motion), ((targets, listener_motion), reaction) = train[0]
    conditioning = train.inputs(0)

Use only conditioning for inference. Motion pairs contain normalized features
and their frame masks. Gate reaction classification with reaction.category_mask
and intensity loss with reaction.intensity_mask. Missing reactions never remove
other supervision. Report human-derived and weak-label results separately.
