"""Lazy, CPU-only paired listener dataset. Ground truth is separate from inputs."""
import csv
import hashlib
import json
from collections import Counter, OrderedDict
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
from schemas.models import ClipWindow, Persona, SpeakerAnalysis
from scripts.m3_features import LABELS, MODELS, index, require, select
from scripts.validate_manifest import check_row
from utils.persona_loader import KEY, load_persona


@dataclass
class Inputs:
    speaker: SpeakerAnalysis
    persona: Persona
    incomplete_speaker_source: bool


@dataclass
class Targets:
    window: ClipWindow
    listener_text: str
    listener_wavlm: np.ndarray
    incomplete_listener_source: bool


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def scores(kind, array, missing=False):
    labels = LABELS[kind]
    require(array.shape == (len(labels),) and array.dtype == np.float32,
            "wrong shape or dtype for " + kind)
    if missing:
        require(not array.any(), "nonzero score for unavailable text")
        return {}
    require(np.isfinite(array).all() and array.min() >= 0 and array.max() <= 1
            and abs(float(array.sum()) - 1) <= 1e-4, "invalid probabilities for " + kind)
    return dict(zip(labels, array.tolist()))


class FeatureDataset:
    """Open one instance per worker. No open NPZ handles or tensors kept between calls."""

    def __init__(self, source, transcripts, features, split=None):
        require(split in (None, "train", "val"), "invalid split")
        source, transcripts, self.base = map(Path, (source, transcripts, features))
        self.done = read_json(self.base/"COMPLETE.json")
        contract = read_json(self.base/"contract.json")
        signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        require(self.done["passed"] is True and self.done["signature"] == signature,
                "incomplete M3 or changed contract")
        require(contract["labels"] == LABELS and contract["sr"] == 16000
                and contract["seconds"] == 4, "unsupported M3 configuration")
        for kind, model in MODELS.items():
            spec = contract["models"][kind]
            require(spec["model"] == model and spec["revision"], "model mismatch " + kind)
        manifest = source/"manifest_subset.csv"
        jobs, meta = index(transcripts, manifest)
        for field, value in meta.items():
            require(value == contract[field] == self.done[field], "M2/M3 mismatch: "+field)
        self.keys = {}
        for kind in MODELS:
            expected = {p.stem: set(select(items, kind)) for p, items in jobs.items()}
            expected = {stem: keys for stem, keys in expected.items() if keys}
            counts = dict(files=len(expected), windows=sum(map(len, expected.values())))
            require(self.done["counts"][kind] == counts, "coverage mismatch " + kind)
            require(read_json(self.base/kind/"VERSION.txt") == dict(contract, kind=kind, counts=counts),
                    "version mismatch " + kind)
            self.keys[kind] = expected
        require(sum(not text and speaker for entries in jobs.values()
                    for _, text, speaker in entries.values()) == self.done["missing_text_windows"],
                "missing-text count mismatch")
        del jobs
        self.rows, self.people, self.sources = [], {}, {}
        seen = set()
        with manifest.open(newline="", encoding="utf-8-sig") as f, (transcripts/"windows.jsonl").open(encoding="utf8") as g:
            for n, (csv_row, line) in enumerate(zip_longest(csv.DictReader(f), g), 1):
                require(csv_row and line, "different row counts")
                row = json.loads(line)
                fields = ("speaker_file", "listener_file", "interaction", "speaker_pkey",
                          "listener_pkey", "group", "listener_mode")
                require(all(csv_row[k] == row[k] for k in fields), f"alignment error row {n}")
                person = row["listener_pkey"]
                require(KEY.fullmatch(person), f"invalid listener row {n}")
                if person not in self.people:
                    path = source/"persona"/(person+".json")
                    self.people[person] = load_persona(path)
                    self.sources[person] = read_json(path).get("persona_source")
                times = check_row(csv_row, self.people)
                require(times == (row["t0"], row["t1"]), f"time mismatch row {n}")
                identity = (row["speaker_file"], row["listener_file"], times)
                require(identity not in seen, f"duplicate row {n}")
                seen.add(identity)
                for role in ("speaker", "listener"):
                    rec = row[role]
                    require(rec["count"] == int(csv_row["n_"+role+"_words"]) and
                            bool(rec["text"].strip()) == bool(rec["count"]),
                            f"{role} text mismatch row {n}")
                require(row["listener"]["mode"] == row["listener_mode"], f"mode mismatch row {n}")
                if split is None or row["group"] == split:
                    self.rows.append(row)

    def __len__(self):
        return len(self.rows)

    def _read(self, row, role, kind):
        stem = Path(row[role+"_file"]).stem
        file = self.base/kind/(stem+".npz")
        key = f"{row['t0']:.2f}"
        if getattr(self, "_archives", None) is None:
            with np.load(file, allow_pickle=False) as z:
                return self._array(z, file, kind, stem, key)
        if file not in self._archives:
            if len(self._archives) >= 24:
                self._archives.popitem(last=False)[1].close()
            self._archives[file] = np.load(file, allow_pickle=False)
        self._archives.move_to_end(file)
        return self._array(self._archives[file], file, kind, stem, key)

    def _array(self, z, file, kind, stem, key):
        require(len(z.files) == len(self.keys[kind][stem]) and
                    set(z.files) == self.keys[kind][stem], "timestamp mismatch "+str(file))
        x = z[key]
        if kind == "wavlm":
            require(x.shape == (199, 768) and x.dtype == np.float16 and np.isfinite(x).all(),
                    f"invalid WavLM {file} {key}")
        return x

    def inputs(self, i):
        """Use for planner/agent conditioning. No target audio, transcript or mode."""
        r = self.rows[i]
        text = r["speaker"]["text"].strip()
        analysis = SpeakerAnalysis(
            transcript=text, wavlm_features=self._read(r, "speaker", "wavlm"),
            text_emotion=scores("text_emotion", self._read(r, "speaker", "text_emotion"), not text),
            audio_emotion=scores("audio_emotion", self._read(r, "speaker", "audio_emotion")))
        return Inputs(analysis, self.people[r["listener_pkey"]].model_copy(deep=True),
                      r["speaker"]["incomplete_recording"])

    def __getitem__(self, i):
        r = self.rows[i]
        x = self.inputs(i)
        clip = ClipWindow(clip_id=r["interaction"], speaker_id=r["speaker_pkey"],
                          listener_id=r["listener_pkey"], start_s=r["t0"], end_s=r["t1"],
                          reply_mode=r["listener_mode"], persona=x.persona.model_copy(deep=True),
                          persona_source=self.sources[r["listener_pkey"]], split=r["group"])
        return x, Targets(clip, r["listener"]["text"], self._read(r, "listener", "wavlm"),
                          r["listener"]["incomplete_recording"])


def audit(ds):
    # Only the sequential CPU audit reuses open archives.
    ds._archives = OrderedDict()
    try:
        return _audit(ds)
    finally:
        for archive in ds._archives.values():
            archive.close()
        del ds._archives


def _audit(ds):
    splits, modes = Counter(), Counter()
    empty = 0
    for n in range(len(ds)):
        x, y = ds[n]
        splits[y.window.split] += 1
        modes[y.window.reply_mode.value] += 1
        empty += not x.speaker.text_emotion
        if (n+1) % 2000 == 0:
            print(f"Checked {n+1}/{len(ds)}", flush=True)
    require(len(ds) > 0, "no rows")
    return dict(passed=True, rows=len(ds), listeners=len(ds.people), splits=splits,
                modes=modes, rows_missing_text=empty, m3_signature=ds.done["signature"],
                manifest=ds.done["manifest"], transcripts=ds.done["transcripts"])
