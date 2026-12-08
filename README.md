# Persona-Aware Listener Generation

Two-person research implementation building a speech-first, Big Five persona-conditioned dyadic listener reaction pipeline on top of ConvoFusion and Seamless Interaction.

## Architecture Flow
1. **Understand (`understand/`):** Whisper transcript, WavLM audio features, RoBERTa text emotion, wav2vec2 vocal emotion.
2. **Reaction Agent (`agent/`):** Persona-conditioned LLM predicting `ReactionCard`.
3. **Reply Planner (`planner/`):** Constrained-decoding LLM predicting `REPLY` / `BACKCHANNEL` / `SILENT` + text (<= 8 words).
4. **Speech (`speech/`):** Persona-consistent TTS synthesis (skipped if `SILENT`).
5. **Motion (`motion/`):** Modified ConvoFusion conditioned on Persona + Listener Audio cross-attention streams.
6. **Render (`render/`):** Video renderer outputting 2–5s listener reaction clips.

## Storage Layout (PARAM Shakti)
- Code, schemas (`schemas/`), configs (`configs/config.yaml`), and evaluation tables live in Git.
- Heavy datasets (`data/`), cached tensors (`cache/`), checkpoints (`checkpoints/`), and renders (`outputs/`) live in `/scratch/scratch26/24ec10047/gesture_project/storage/`.
