# Track A — Multimodal Dataset Pipeline

## Release

Version: track_a_v1.0-experimental

The pipeline prepares paired conversational windows for
persona-aware listener generation using Seamless Interaction.

## Dataset statistics

| Metric | Count |
|---|---:|
| Cached personas | 2347 |
| Unique subset listeners | 168 |
| Paired windows | 27295 |
| Training windows | 22795 |
| Validation windows | 4500 |
| Unique motion windows | 48646 |
| Motion recordings | 2484 |
| Valid motion frames | 4856553 |
| Masked motion frames | 8047 |

## Modalities

- Big Five personality vectors in OCEAN order
- Speaker and listener transcripts
- WavLM Base Plus speech representations
- DistilRoBERTa text emotion features
- wav2vec2 audio emotion features
- SMPL-H reconstructed motion
- Reaction cards and supervision masks
- Reply-mode targets

## Motion representation

- 25 FPS
- Four-second windows
- 100 frames per window
- 63 landmarks
- 189 features per frame
- Translation-anchored representation
- Original translation retained separately
- Frame-level validity masks

## Reaction supervision

| Source | Windows |
|---|---:|
| Weak emotion-derived | 5298 |
| Human annotation-derived | 56 |
| Masked | 21941 |

Reaction classification loss must respect category_mask.
Intensity loss must respect intensity_mask.

Generated labels are experimental supervision.
They must not be presented as independent ground truth.

## Dataset loading

    from utils.track_a import TrackA

    train = TrackA.open(version_path, split="train")
    val = TrackA.open(version_path, split="val")

    inputs, targets = train[0]
    conditioning = train.inputs(0)

The version_path argument points to the private master
storage/cache/VERSION.txt on the cluster.

Use only conditioning inputs during inference.
Listener motion, listener audio, reaction labels and
reply targets must remain on the supervision side.

## Evaluation protocol

The original participant-hash split is preserved.
A pair enters validation when either participant is held out.

Validation contains 2695 windows with a held-out listener
across 18 held-out listeners.

Eight listeners occur in both partitions under the
pair-level assignment rule.

Report strictly held-out listener evaluation separately.
Use held_out(listener_pkey) from scripts.validate_manifest.

## Limitations

- Head and toe endpoints are estimated.
- Flat-hand rotation convention requires confirmation.
- Global translation is removed from reconstructed motion.
- FGD compatibility remains unvalidated.
- Reaction labels have limited coverage and class imbalance.
- Emotion score channel ordering remains unverified.
- Annotation timestamps are assumed to be seconds.
- Reaction confidence is heuristic.
- 370 paired windows have missing speaker text features.

## Storage

Dataset archives, generated caches, conversation data,
licensed models and environment directories remain outside Git.

## Validation

M5 motion extraction and multimodal integration passed.
M6 dataset integration and participant-hash validation passed.

Engineering validation does not establish scientific
validity of downstream model evaluation.
