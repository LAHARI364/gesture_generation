# Milestone 4 · Paired feature dataset

Requires the validated subset and persona cache, a full M2 run, and the matching completed M3 output. Uses NumPy and Pydantic 2. No GPU or model weights required. From the repository root run the following in Python with paths to the three directories.

```python
from utils.feature_dataset import FeatureDataset
ds = FeatureDataset(source, transcripts, features, split="train")
x = ds.inputs(0)          # speaker and listener persona only
x, y = ds[0]              # includes observed training targets
print(x.speaker.wavlm_features.shape)
```

Use split="val" for validation. Omit split only for combined audits. A directed example is identified by speaker file, listener file and time interval. A clip ID alone is not unique. This loader is for cached research windows. It does not run live inference, train a model, or replace the example engine. Only pass x to a predictive planner. Keep y.listener_text, y.listener_wavlm and y.window.reply_mode out of the planner input. Motion training may use ground-truth audio under a separately specified protocol.

Text scores are an empty dictionary for unavailable text. Mask them in downstream models. Audio scores keep the four native checkpoint labels, including for speech-poor windows. No speech activity decision is inferred from these probabilities. The incomplete-source flags refer to recording-level missing annotations. WavLM arrays are NumPy float16. Convert explicitly to tensors and batch with a custom collator when training.

From a local clone run python scripts/pack_m4.py to generate the checked deployment block for the existing authenticated cluster shell. It includes the required M1 and M3 helpers. Set PROJECT and M2_FULL, then run bash "$PROJECT/milestone4/scripts/start_m4.sh" M3_JOB_ID. For active M3 jobs this requests an afterok dependency. For finished jobs it requires the success log marker. If M3 times out, call the launcher again with the successful replacement job ID. Default account shreyaai can be overridden with M4_ACCOUNT.

The CPU audit checks exact M2/M3 manifest and cache hashes, version tags, feature coverage, role assignments, row order, timing, persona mapping and feature contents. It reads every example without making a second copy of the feature cache. It checks structure and consistency, not semantic correctness of model predictions. No conversation text is included in the resulting report. Do not commit caches or logs.
