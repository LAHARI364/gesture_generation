# Evaluation split
The existing M1 participant hash assigns a pair to validation if either
participant is held out. A listener may appear on both sides when their
validation partner is held out. Preserve the manifest and report this overlap.
For unseen-listener evaluation restrict validation rows to held_out(listener_pkey)
from scripts.validate_manifest. Report sample counts and category masks for
that subset separately. Full validation measures a mixture of held-out roles.
The split audit checks both roles and never reassigns a row.
