# Track A · Window-aligned transcripts

From the repo root use Python 3.10+ and run
```bash
python -m unittest -v tests.test_transcript
python -m scripts.cache_transcripts "$SOURCE_CACHE/manifest_subset.csv" --inspect
python -m scripts.cache_transcripts "$SOURCE_CACHE/manifest_subset.csv" --out "$CACHE_ROOT/transcripts" --limit 100
```
Omit --limit for all rows. Use Slurm on the cluster. The included submission script executes the inspection, smoke test and full subset in that order. No network, GPU or package downloads are needed. The environment setup must export PROJECT, SOURCE_CACHE and CACHE_ROOT.

## Contract
Each unique run creates a sample- or full- directory. A passing run publishes windows.jsonl, report.json and VERSION.txt. Each JSON line preserves the ordered pair, filenames, interaction, group, times and original listener_mode. speaker and listener contain text, count, span in seconds, a mode derived from that role's speech, and incomplete_recording. Only listener.mode is evaluated against listener_mode. Keep the text and paths on approved storage. Never use listener ground-truth text as an inference input to the reply planner.

A word overlaps when end > t0 and start < t1. A crossing word may appear twice. Preserve source order. Ignore null boundaries exactly as in build_manifest.py. Compute the span from the first start to last end without clipping. Zero timed words means SILENT under this annotation policy. One or two words with span strictly below one second mean BACKCHANNEL. Otherwise use REPLY.

## Review
Use the same manifest version as Milestone 1. Check 27295 rows written, counts for both roles, and 8295 BACKCHANNEL, 9500 REPLY and 9500 SILENT listener labels. The code checks both word counts and the mode on every row. Missing or incompatible data can produce failures. Investigate the reported CSV lines. An incomplete recording can affect multiple rows. Missing timing or a transcript segment lacking word alignment is counted separately. Inspect those counts even when passed is true. Empty timed text does not prove acoustic silence. A failed run can retain windows.partial for diagnosis. Do not consume it. Rerun in a new job after corrections.

## Baseline
The patch aligns B0 text to its 5.12-second audio read. Timed words take priority. Whole segment transcript fallback requires a fully contained timed segment. Missing metadata raises an error. The fixed placeholder is removed. Before B0 inference, verify shared project paths, empty-string handling and the paired inputs. The original motion mapping and metric implementations remain unsuitable for paper results.

## Full dataset extraction results

Execution date: 17 December 2026

Compute environment: PARAM Shakti CPU partition

### Transcript extraction

| Metric | Result |
|---|---:|
| Selected windows | 27295 |
| Successfully written windows | 27295 |
| Unique recordings | 2484 |
| Reply windows | 9500 |
| Backchannel windows | 8295 |
| Silent windows | 9500 |
| Validation errors | 0 |

### Annotation quality

| Metric | Result |
|---|---:|
| Untimed words | 1397 |
| Segments without words | 0 |
| Speaker rows referencing incomplete recordings | 9277 |
| Listener rows referencing incomplete recordings | 8475 |

Words with missing timestamps were excluded from temporal
alignment to maintain consistency with the original manifest.

Incomplete-source flags operate at recording level and do
not directly measure the number of affected four-second windows.

### Validation

All 27295 paired windows were successfully processed.

The recalculated speaker and listener word counts and
listener response modes matched the source manifest.

The original participant-based dataset splits were preserved.

### Reproducibility

Source manifest SHA-256:

890caf5bd98eb4aed1130bfa7a774afb05a9f6230029ae6f44b55d7bb7f8afa3

The generated cache includes a preprocessing version file,
manifest checksum, parser checksum and output checksum.

### Baseline status

The B0 transcript extraction implementation has been corrected.
Full baseline inference and evaluation remain pending the
motion representation and evaluation metric corrections.
