import os, sys
import librosa, numpy as np, pandas as pd, torch
from transformers import AutoFeatureExtractor, WavLMModel

BASE = "/scratch/scratch26/24ec10047/gesture_project/storage/cache"
OUT = f"{BASE}/wavlm"
os.makedirs(OUT, exist_ok=True)
SR, WIN = 16000, 4.0
dev = "cuda" if torch.cuda.is_available() else "cpu"

name = "microsoft/wavlm-base-plus"
fe = AutoFeatureExtractor.from_pretrained(name)
model = WavLMModel.from_pretrained(name).to(dev).eval()

sub = pd.read_csv(f"{BASE}/manifest_subset.csv")
jobs = pd.concat([sub[["speaker_file", "t0"]].rename(columns={"speaker_file": "f"}),
                  sub[["listener_file", "t0"]].rename(columns={"listener_file": "f"})]).drop_duplicates()
files = sorted(jobs.f.unique())
print("files:", len(files), "| windows:", len(jobs), flush=True)

for i, f in enumerate(files):
    out = f"{OUT}/{os.path.basename(f)[:-4]}.npz"
    if os.path.exists(out):
        continue
    wav, _ = librosa.load(f[:-4] + ".wav", sr=SR)
    t0s = sorted(jobs[jobs.f == f].t0.unique())
    feats = {}
    for k in range(0, len(t0s), 16):
        chunk = t0s[k:k + 16]
        segs = [wav[int(t * SR):int((t + WIN) * SR)] for t in chunk]
        segs = [s for s in segs if len(s) == int(WIN * SR)]
        if not segs:
            continue
        x = fe(segs, sampling_rate=SR, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            h = model(x).last_hidden_state.half().cpu().numpy()
        for t, a in zip([t for t in chunk if int((t + WIN) * SR) <= len(wav)], h):
            feats[f"{t:.2f}"] = a
    np.savez(out, **feats)
    if i % 20 == 0:
        print(f"{i}/{len(files)} {os.path.basename(f)}", flush=True)

open(f"{OUT}/VERSION.txt", "w").write(f"{name}, last_hidden_state, fp16, 16kHz, 4s windows\n")
print("done", flush=True)