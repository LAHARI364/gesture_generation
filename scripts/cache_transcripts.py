"""Build paired text for each manifest row. No GPU, no raw text in reports."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from utils.transcript import parse, window

ROLES = ("speaker", "listener")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect(manifest):
    seen = set()
    with manifest.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["listener_mode"] in seen:
                continue
            seen.add(row["listener_mode"])
            for role in ROLES:
                path = Path(row[role + "_file"]).with_suffix(".json")
                meta = json.loads(path.read_text(encoding="utf-8"))
                segs = meta.get("metadata:transcript") or []
                first = next((s for s in segs if s.get("words")), {})
                word = first.get("words", [{}])[0]
                print(row["listener_mode"], role, "segments", len(segs),
                      "segment keys", sorted(first), "word keys", sorted(word))
            if len(seen) == 3:
                break


def build(manifest, out, limit=None):
    out.mkdir(parents=True, exist_ok=True)
    counts, problems, modes = Counter(), Counter(), Counter()
    examples, seen, paths = [], set(), set()
    source = digest(manifest)

    @lru_cache(maxsize=32)
    def read(path):
        rec = parse(json.loads(path.read_text(encoding="utf-8")))
        if path not in paths:
            paths.add(path)
            counts["untimed_words"] += rec.untimed
            counts["segments_without_words"] += rec.transcript_only
        return rec

    def issue(name, line):
        problems[name] += 1
        if len(examples) < 12:
            examples.append(dict(csv_line=line, problem=name))

    # Each run uses a new directory so a failed run cannot replace a valid cache.
    run = Path(tempfile.mkdtemp(prefix="sample-" if limit else "full-", dir=out))
    print("Run:", run, flush=True)
    tmp = run / "windows.partial"
    with manifest.open(newline="", encoding="utf-8-sig") as f, tmp.open("w") as dest:
        for line, row in enumerate(csv.DictReader(f), 2):
            if limit and counts["rows"] >= limit:
                break
            counts["rows"] += 1
            try:
                a, b = float(row["t0"]), float(row["t1"])
                if abs(b-a-4) > 1e-6:
                    raise ValueError("expected four seconds")
                key = (row["speaker_file"], row["listener_file"], a, b)
                if key in seen:
                    raise ValueError("duplicate directed window")
                seen.add(key)
                item = {k: row[k] for k in ("interaction", "speaker_pkey", "listener_pkey",
                                             "group", "listener_mode", "speaker_file", "listener_file")}
                item.update(t0=a, t1=b)
                for role in ROLES:
                    path = Path(row[role + "_file"]).with_suffix(".json")
                    w = window(read(path), a, b)
                    if w["count"] != int(row["n_" + role + "_words"]):
                        issue(role + " word count mismatch", line)
                    if w["incomplete_recording"]:
                        counts[role + "_rows_with_incomplete_source"] += 1
                    item[role] = w
                mode = item["listener"]["mode"]
                modes[mode] += 1
                if row["listener_mode"] != mode:
                    issue("listener mode mismatch", line)
                dest.write(json.dumps(item, allow_nan=False) + "\n")
                counts["written"] += 1
            except (KeyError, TypeError, ValueError, OSError) as exc:
                msg = str(exc) if isinstance(exc, ValueError) and not isinstance(
                    exc, (UnicodeError, json.JSONDecodeError)) else type(exc).__name__
                issue(msg[:100], line)
            if counts["rows"] % 5000 == 0:
                print("Processed", counts["rows"], flush=True)
    if not counts["rows"]:
        issue("empty manifest", 1)
    if digest(manifest) != source:
        issue("manifest changed during run", 1)
    report = dict(passed=not problems, manifest_sha256=source, limit=limit,
                  recordings=len(paths), counts=counts, listener_modes=modes,
                  errors=problems, examples=examples)
    if not problems:
        os.replace(tmp, run / "windows.jsonl")
        (run / "VERSION.txt").write_text(
            "transcript-v1 | 4s overlap | timed words only | untrimmed span < 1s and 1-2 words\n"
            + "manifest_sha256=" + source + "\n"
            + "parser_sha256=" + digest(Path(__file__).resolve().parents[1]/"utils/transcript.py")
            + "\ncache_sha256=" + digest(run/"windows.jsonl") + "\n")
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.inspect:
        inspect(args.manifest)
    else:
        if not args.out or (args.limit is not None and args.limit < 1):
            parser.error("supply --out and a positive --limit if used")
        report = build(args.manifest, args.out, args.limit)
        print(json.dumps(report, indent=2))
        raise SystemExit(int(not report["passed"]))
