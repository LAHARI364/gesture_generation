# Track A · Manifest and persona audit

Use Python 3.10 or newer and Pydantic 2. From the repository root run

```bash
python -m unittest -v tests.test_persona_loader tests.test_manifest
python -m scripts.validate_personas "$PARTNER/storage/cache/persona"
python -m scripts.validate_manifest "$PARTNER/storage/cache" --check-files
```

The last command includes the persona audit. Redirect stdout to a JSON file outside Git. Exit 0 means all enabled checks passed. Exit 1 indicates findings or a runtime failure. Look at the JSON and stderr together. The report counts rows per input and valid rows per split and mode. Examples are capped at 15. Fix upstream causes before interpreting downstream errors. A bad pair can also trigger a subset error.

The audit expects the original build_manifest.py naming and MD5 split, listener-only persona requirement and make_subset.py quiet-window rule. It preserves both directions and never changes the split. Subset comparisons require matching text for all 12 source columns, so numeric reformatting may require review. The optional file check reads one byte of each referenced sibling for valid pairs. It does not decode media or inspect motion tensors. Run it only on trusted manifests on the cluster. Word counts alone cannot establish the under-one-second backchannel rule. Timing verification requires raw annotations. Declared OCEAN order cannot prove the original trait columns were correct.

Compare valid_personas and rows.subset to the handover counts of 2347 and 27295 for this snapshot. Counts are deliberately not hardcoded as pass conditions. Compare rows.pairs to the source export. A missing export or unexpected change deserves investigation. Check the report before claiming the dataset passed. Never commit raw datasets, reports containing participant paths, virtual environments or model files.

## Dataset audit results — 17 December 2026

The validation pipeline was executed on PARAM Shakti using
the shared CPU partition and Python 3.10.13.

### Audit summary

| Metric | Result |
|---|---:|
| Valid persona records | 2347 |
| Original paired windows | 127000 |
| Selected windows | 27295 |
| Unique recordings | 2498 |
| Validation errors | 0 |
| Execution time | 246 seconds |

### Original manifest

| Mode | Train | Validation |
|---|---:|---:|
| BACKCHANNEL | 7857 | 2678 |
| REPLY | 55017 | 18373 |
| SILENT | 31486 | 11589 |
| Total | 94360 | 32640 |

### Selected subset

| Mode | Train | Validation |
|---|---:|---:|
| BACKCHANNEL | 6795 | 1500 |
| REPLY | 8000 | 1500 |
| SILENT | 8000 | 1500 |
| Total | 22795 | 4500 |

### Identifier compatibility

The initial audit identified a legitimate alphanumeric
participant identifier in the original metadata.

The validator was updated to preserve optional uppercase
participant suffixes. Regression tests were added to prevent
silent identifier truncation.

The corrected audit passed all implemented checks.

### Testing

- 14 unit tests passed on macOS.
- 14 unit tests passed on PARAM Shakti.
- Full manifest and subset validation passed.
- Referenced file accessibility checks passed.
- All cached persona records passed validation.

### Remaining validation work

- Word-level transcript timing verification.
- Audio and motion content integrity.
- Converted motion representation validation.
- Generated feature cache validation.
