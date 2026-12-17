"""Validate every directed window. Output summary contains no conversation text."""
import argparse
import json
from pathlib import Path
from scripts.m3_features import save
from utils.feature_dataset import FeatureDataset, audit


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "transcripts", "features", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        data = FeatureDataset(args.source, args.transcripts, args.features)
        result = audit(data)
    except Exception as exc:
        save(args.report, dict(passed=False, error=type(exc).__name__))
        raise
    save(args.report, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
