# Milestone 3 · WavLM and emotion features

Run the tests with NumPy installed in the local environment using python -m unittest tests.test_m3.
Use scripts/pack_m3.py from the repository root to emit a checksum-checked transfer block for an existing trusted shell. It writes only the three cluster scripts into PROJECT/milestone3. Inspect the block before use. Alternatively copy those scripts via authenticated SCP. Set PROJECT, PARTNER and HF_HOME through setup.sh. Export M2_FULL as the successful full cache directory. Run bash "$PROJECT/milestone3/scripts/start_m3.sh" on the login node. The default account is shreyaai, overridable via M3_ACCOUNT. The Slurm wrapper assumes the existing setup.sh, shared scratch and CUDA module. No updates to the shared environment are required.

## Inputs and models

Use the Milestone 2 JSONL and original manifest, with checksums. Window identity is the full input path and start in seconds. Basename collisions and inconsistent repeated text fail early. Use real speaker transcripts only for text classification. Both roles enter the WavLM cache, which must be partitioned by role at consumption. Never expose ground-truth listener speech to a prediction task that would lack it at inference.

- microsoft/wavlm-base-plus outputs 199 by 768 last-layer FP16 values per 4-second 16 kHz window.
- j-hartmann/emotion-english-distilroberta-base is an English DistilRoBERTa classifier. Score order is anger, disgust, fear, joy, neutral, sadness, surprise.
- superb/wav2vec2-base-superb-er is a wav2vec2 utterance classifier. Score order is neu, hap, ang, sad. Natural conversations differ from its training domain. Treat these as model estimates. No mapping onto the project reaction taxonomy is applied here.

The first preparation resolves emotion revisions and stores immutable snapshot identifiers under models/m3_lock.json. Keep this file on scratch. Future runs reuse those snapshots. Feature outputs are versioned by model lock, M2 hashes and extractor code. Original audio files are assumed unchanged. Changes to the audio require a new cache namespace. Do not use this pipeline on untrusted checkpoints.

## Storage and recovery

Read the output path from the log. Within storage/cache/m3/<signature>/ each modality has its own directory and VERSION.txt. For each recording use <stem>.npz and a two-decimal key such as 4.00. Read with allow_pickle=False. Text and audio probabilities use float32. An all-zero text vector represents unavailable text and must be masked. Audio scores still exist for windows without timed words. Exclude unvoiced windows when interpreting vocal emotion. Missing text can reflect alignment gaps.

Files publish by atomic replacement after validation. Interrupted jobs can retain temporary files. On TIMEOUT run the same start script with argument resume and the same M2_FULL. On CUDA memory failure set M3_BATCH=4 before retry. On short audio or conflicting timestamps investigate before changing data. The runner checks existing files and recomputes invalid entries file by file. A successful run emits COMPLETE.json and MILESTONE 3 COMPLETE. Review the counts and empty-text rate. Do not use partial directories as complete caches. This is a single sequential job. No GPU is reserved after Slurm finishes.
