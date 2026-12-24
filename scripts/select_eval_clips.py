import csv
import hashlib
import json
from pathlib import Path

MANIFEST = Path("/scratch/scratch26/24ec10047/gesture_project/storage/cache/manifest_subset.csv")
OUT = Path(__file__).resolve().parent.parent / "evaluation" / "phase0_eval_clips.json"


def held_out(key: str) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 10 == 0


def main():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == "val" and held_out(r["listener_pkey"])]

    selected = []
    for mode in ("REPLY", "BACKCHANNEL", "SILENT"):
        mode_rows = [r for r in rows if r["listener_mode"] == mode][:5]
        for r in mode_rows:
            selected.append(
                {
                    "interaction": r["interaction"],
                    "speaker_file": r["speaker_file"],
                    "listener_file": r["listener_file"],
                    "speaker_pkey": r["speaker_pkey"],
                    "listener_pkey": r["listener_pkey"],
                    "t0": float(r["t0"]),
                    "t1": float(r["t1"]),
                    "fps": float(r["fps"]),
                    "listener_mode": r["listener_mode"],
                }
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(selected)} evaluation clips to {OUT}")


if __name__ == "__main__":
    main()