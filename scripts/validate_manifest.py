"""Read-only audit of the existing pair manifest and its subset."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from schemas.constants import ReplyMode
from schemas.models import ClipWindow
from scripts.validate_personas import audit
from utils.persona_loader import KEY

FIELDS = ("interaction speaker_file listener_file speaker_pkey listener_pkey "
          "t0 t1 fps listener_mode n_listener_words n_speaker_words group").split()
NAME = re.compile(r"(V\d+)_S(\d+)_I(\d+)_P(\d{4}[A-Z]?)(?=_|$)")


def held_out(key):
    # Keep identical to scripts/build_manifest.py. Never create a new split.
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 10 == 0


def expected_group(speaker, listener):
    return "val" if held_out(speaker) or held_out(listener) else "train"


def check_row(r, personas):
    sp, li = r["speaker_pkey"], r["listener_pkey"]
    if not KEY.fullmatch(sp) or not KEY.fullmatch(li) or sp == li:
        raise ValueError("invalid or identical participants")
    if li not in personas:
        raise ValueError(f"missing or invalid listener persona {li}")
    for role in ("speaker", "listener"):
        path = Path(r[role + "_file"])
        match = NAME.match(path.stem)
        if not match or path.suffix != ".npz":
            raise ValueError(f"invalid {role} motion filename")
        vendor, session, interaction, pid = match.groups()
        if (r[role + "_pkey"] != f"{vendor}_{pid}" or
                r["interaction"] != f"{vendor}_{session}_{interaction}"):
            raise ValueError(f"{role} filename disagrees with participant or interaction")
    start, end, fps = (float(r[k]) for k in ("t0", "t1", "fps"))
    if not (all(map(math.isfinite, (start, end, fps))) and start >= 0 and
            fps > 0 and abs(end - start - 4) < 1e-6):
        raise ValueError("invalid time, duration or fps")
    if r["group"] != expected_group(sp, li):
        raise ValueError("participant hash split mismatch")
    mode = ReplyMode(r["listener_mode"])
    n, m = int(r["n_listener_words"]), int(r["n_speaker_words"])
    if (min(n, m) < 0 or (n == 0) != (mode == ReplyMode.SILENT)
            or (mode == ReplyMode.BACKCHANNEL and n > 2)):
        raise ValueError("word count inconsistent with reply mode")
    ClipWindow(clip_id=r["interaction"], speaker_id=sp, listener_id=li,
               start_s=start, end_s=end, reply_mode=mode, split=r["group"])
    return start, end


def validate(cache, check_files=False):
    people, problems = audit(cache / "persona")
    counts, errors, examples = Counter(), Counter(), []
    pairs, files = {}, set()

    def issue(kind, detail):
        errors[kind] += 1
        if len(examples) < 15:
            examples.append(f"{kind}: {detail}")

    for problem in problems:
        issue("persona", problem)
    for tag in ("pairs", "subset"):
        path = cache / f"manifest_{tag}.csv"
        seen = set()
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream, strict=True)
                header = rows.fieldnames or []
                missing = set(FIELDS) - set(header)
                if missing or len(header) != len(set(header)):
                    raise ValueError(f"missing columns {sorted(missing)} or duplicate headers")
                for line, r in enumerate(rows, 2):
                    counts[tag] += 1
                    try:
                        if None in r or not all((r[k] or "").strip() for k in FIELDS):
                            raise ValueError("blank field or malformed CSV row")
                        start, end = check_row(r, people)
                        key = (r["speaker_file"], r["listener_file"], start, end)
                        if key in seen:
                            raise ValueError("duplicate directed window")
                        seen.add(key)
                        signature = tuple(r[k] for k in FIELDS)
                        if tag == "pairs":
                            pairs[key] = signature
                            files.update(key[:2])
                        elif pairs.get(key) != signature:
                            raise ValueError("subset row missing or changed in pairs")
                        elif int(r["n_speaker_words"]) == 0 and r["listener_mode"] != "SILENT":
                            raise ValueError("speaker silent with active listener in subset")
                        counts[f"{tag}/{r['group']}/{r['listener_mode']}"] += 1
                    except ValueError as exc:
                        issue(tag, f"line {line}: {exc}")
                if not counts[tag]:
                    issue(tag, "empty CSV")
        except (OSError, ValueError, csv.Error) as exc:
            issue(tag, str(exc))
    if check_files:
        for name in sorted(files):
            for ext in (".npz", ".json", ".wav"):
                path = Path(name).with_suffix(ext)
                try:
                    with path.open("rb") as stream:
                        if not stream.read(1):
                            raise ValueError("empty file")
                except (OSError, ValueError) as exc:
                    issue("file", f"{path}: {exc}")
    return dict(valid_personas=len(people), rows=counts, unique_recordings=len(files),
                checked_files=check_files, errors=errors, examples=examples,
                passed=not errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check-files", action="store_true")
    args = parser.parse_args()
    result = validate(args.cache, args.check_files)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(not result["passed"]))
