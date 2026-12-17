"""Offline paired WavLM and speaker emotion extraction. Run as python -m scripts.m3_features."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

MODELS = {
    "wavlm": "microsoft/wavlm-base-plus",
    "text_emotion": "j-hartmann/emotion-english-distilroberta-base",
    "audio_emotion": "superb/wav2vec2-base-superb-er",
}
LABELS = {
    "text_emotion": ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
    "audio_emotion": ["neu", "hap", "ang", "sad"],
}
N = 64000


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def atomic(dest):
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, value):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def index(source, manifest):
    report = json.loads((source/"report.json").read_text())
    data = source/"windows.jsonl"
    version = dict(line.split("=", 1) for line in (source/"VERSION.txt").read_text().splitlines()
                   if "=" in line)
    require(report["passed"] and report["limit"] is None, "Require a passing full M2 cache")
    require(sha(manifest) == report["manifest_sha256"] == version["manifest_sha256"],
            "Manifest changed since M2")
    require(sha(data) == version["cache_sha256"], "M2 cache checksum mismatch")
    jobs, stems = defaultdict(dict), {}
    count = 0
    with data.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            count += 1
            t = row["t0"]
            require(0 <= t < float("inf") and abs(row["t1"]-t-4) < 1e-6, "Bad time")
            key = f"{t:.2f}"
            require(float(key) == t, "Timestamp exceeds cache precision")
            for role in ("speaker", "listener"):
                path = Path(row[role+"_file"])
                require(stems.setdefault(path.stem, path) == path, "Recording basename collision")
                text = row[role]["text"].strip()
                entry = jobs[path].setdefault(key, [t, text, False])
                require(entry[1] == text, "Conflicting text for one recording/time")
                entry[2] |= role == "speaker"
    require(count > 0 and count == report["counts"]["written"] == report["counts"]["rows"],
            "M2 row count mismatch")
    return jobs, dict(rows=count, recordings=len(jobs), manifest=version["manifest_sha256"],
                      transcripts=version["cache_sha256"])


def prepare(root):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer, Wav2Vec2FeatureExtractor
    lock = root/"models/m3_lock.json"
    previous = json.loads(lock.read_text()) if lock.exists() else {}
    result = {}
    for kind, name in MODELS.items():
        print("Preparing", name, flush=True)
        revision = previous.get(kind, {}).get("revision")
        if kind == "wavlm":
            revision = "4c66d4806a428f2e922ccfa1a962776e232d487b"
        allowed = ["config.json", "preprocessor_config.json", "pytorch_model.bin",
                   "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "merges.txt", "vocab.json"]
        opts = dict(repo_id=name, revision=revision, allow_patterns=allowed, max_workers=2)
        try:
            p = Path(snapshot_download(**opts, local_files_only=True))
            if not (p/"config.json").is_file() or not any((p/n).is_file() for n in allowed[2:4]):
                raise FileNotFoundError()
            if not revision:
                raise FileNotFoundError()
        except (OSError, ValueError):
            p = Path(snapshot_download(**opts))
        cfg = AutoConfig.from_pretrained(str(p), local_files_only=True)
        require(any((p/n).is_file() for n in allowed[2:4]), "Weights missing: "+name)
        if kind in LABELS:
            labels = [cfg.id2label[i] for i in range(cfg.num_labels)]
            require(labels == LABELS[kind], f"Unexpected labels: {labels}")
        if kind == "text_emotion":
            AutoTokenizer.from_pretrained(str(p), use_fast=False, local_files_only=True)
        else:
            fe = Wav2Vec2FeatureExtractor.from_pretrained(str(p), local_files_only=True)
            require(fe.sampling_rate == 16000, "Unexpected sample rate")
        result[kind] = dict(model=name, path=str(p), revision=p.name)
    save(lock, result)
    print("Offline model files ready:", lock)


def valid(path, kind, expected):
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as z:
            if sorted(z.files) != sorted(expected):
                return False
            for key, (_, text, _) in expected.items():
                x = z[key]
                if not np.isfinite(x).all():
                    return False
                if kind == "wavlm":
                    if x.shape != (199, 768) or x.dtype != np.float16:
                        return False
                else:
                    if x.shape != (len(LABELS[kind]),) or x.dtype != np.float32:
                        return False
                    if kind == "text_emotion" and not text:
                        if x.any():
                            return False
                    elif x.min() < 0 or x.max() > 1 or abs(float(x.sum())-1) > 1e-4:
                        return False
        return True
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def write_npz(path, kind, expected, arrays):
    import numpy as np
    with atomic(path) as tmp:
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
        require(valid(tmp, kind, expected), "Invalid features: "+str(path))


def select(entries, kind):
    return {k: v for k, v in entries.items() if kind == "wavlm" or v[2]}


def segment(wav, t):
    start = round(t * 16000)
    x = wav[start:start+N]
    require(len(x) == N, f"Short audio window at {t}s, got {len(x)} samples")
    return x


class Runner:
    def __init__(self, models):
        import torch
        from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                                  WavLMModel, Wav2Vec2FeatureExtractor,
                                  Wav2Vec2ForSequenceClassification)
        require(torch.cuda.is_available(), "GPU required")
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        self.features, self.nets = {}, {}
        classes = dict(wavlm=WavLMModel, audio_emotion=Wav2Vec2ForSequenceClassification,
                       text_emotion=AutoModelForSequenceClassification)
        for k, info in models.items():
            path = info["path"]
            print("Loading", k, info["revision"], flush=True)
            if k == "text_emotion":
                self.features[k] = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                                 use_fast=False)
            else:
                self.features[k] = Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True)
            net, details = classes[k].from_pretrained(path, local_files_only=True,
                                                      output_loading_info=True)
            require(not details["missing_keys"] and not details.get("mismatched_keys"),
                    "Incomplete checkpoint: "+str(details["missing_keys"][:6]))
            self.nets[k] = net.eval().to("cuda")

    def predict(self, kind, entries, wav, batch):
        import numpy as np
        import torch
        fe, net = self.features[kind], self.nets[kind]
        result, keys = {}, []
        for key, (_, text, _) in entries.items():
            if kind == "text_emotion" and not text:
                result[key] = np.zeros(len(LABELS[kind]), dtype=np.float32)
            else:
                keys.append(key)
        for i in range(0, len(keys), batch):
            chunk = keys[i:i+batch]
            if kind == "text_emotion":
                inp = fe([entries[key][1] for key in chunk], padding=True, truncation=True,
                         max_length=512, return_tensors="pt")
            else:
                xs = [segment(wav, entries[key][0]) for key in chunk]
                inp = fe(xs, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                output = net(**{k: v.to("cuda") for k, v in inp.items()})
                if kind == "wavlm":
                    y = output.last_hidden_state.half()
                else:
                    y = output.logits.float().softmax(dim=-1)
                result.update(zip(chunk, y.cpu().numpy()))
        return result


def run(root, source, manifest, batch, verify=False):
    import fcntl
    import numpy as np
    base = root/"storage/cache"
    jobs, meta = index(source, manifest)
    models = json.loads((root/"models/m3_lock.json").read_text())
    require(set(models) == set(MODELS), "Incomplete model lock")
    contract = dict(**meta, models=models, labels=LABELS, sr=16000, seconds=4,
                    code=sha(Path(__file__)), empty_text="all zeros; ignore for scoring",
                    audio="all speaker windows, including those without timed words")
    signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    out = base/"m3"/signature[:16]
    out.mkdir(parents=True, exist_ok=True)
    print("Output:", out, flush=True)
    with (base/"m3/.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for kind in MODELS:
            (out/kind).mkdir(exist_ok=True)
        save(out/"contract.json", contract)
        if (out/"COMPLETE.json").exists():
            (out/"COMPLETE.json").unlink()
        stats = {k: dict(files=0, windows=0) for k in MODELS}
        empty = 0
        runner = None
        for number, (path, entries) in enumerate(sorted(jobs.items()), 1):
            wav = None
            for kind in MODELS:
                wanted = select(entries, kind)
                if not wanted:
                    continue
                target = out/kind/(path.stem+".npz")
                if not valid(target, kind, wanted):
                    require(not verify, "Missing or invalid file: "+str(target))
                    if runner is None:
                        runner = Runner(models)
                    if kind != "text_emotion" and wav is None:
                        import librosa
                        wav, _ = librosa.load(str(path.with_suffix(".wav")), sr=16000, mono=True)
                        require(np.isfinite(wav).all(), "Nonfinite audio: "+str(path))
                    arrays = runner.predict(kind, wanted, wav, batch)
                    write_npz(target, kind, wanted, arrays)
                stats[kind]["files"] += 1
                stats[kind]["windows"] += len(wanted)
                if kind == "text_emotion":
                    empty += sum(not value[1] for value in wanted.values())
            if number == 1 or number % 50 == 0:
                print(f"{number}/{len(jobs)} recordings validated", flush=True)
        report = dict(passed=True, **meta, counts=stats, missing_text_windows=empty,
                      signature=signature, output=str(out))
        for kind in MODELS:
            save(out/kind/"VERSION.txt", dict(**contract, kind=kind, counts=stats[kind]))
        save(out/"COMPLETE.json", report)
        print(json.dumps(report, indent=2), flush=True)
        print("MILESTONE 3 COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "extract", "verify"))
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    require(args.batch > 0, "batch must be positive")
    os.umask(0o077)
    root = Path(os.environ["PROJECT"])
    if args.action == "prepare":
        prepare(root)
    else:
        run(root, Path(os.environ["M2_FULL"]), Path(os.environ["PARTNER"]) /
            "storage/cache/manifest_subset.csv", args.batch, args.action == "verify")


if __name__ == "__main__":
    main()
