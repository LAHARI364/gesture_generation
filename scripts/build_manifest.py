import glob, hashlib, json, os, re
from collections import defaultdict
import numpy as np
import pandas as pd
import soundfile as sf

BASE = "/scratch/scratch26/24ec10047/gesture_project/storage"
ROOT = f"{BASE}/data/seamless_full"
PERSONA = f"{BASE}/cache/persona"
OUT = f"{BASE}/cache/manifest_pairs.csv"
WIN = 4.0  # seconds

rx = re.compile(r"^(V\d+)_S(\d+)_I(\d+)_P(\d{4})")
have = {f[:-5] for f in os.listdir(PERSONA)}

by_inter = defaultdict(list)
for f in glob.glob(f"{ROOT}/*/train/*/*/*.npz"):
    m = rx.match(os.path.basename(f))
    if m:
        v, s, i, p = m.groups()
        by_inter[(v, s, i)].append((f, f"{v}_{p}"))

def is_val_person(pkey):  # ~10% of participants held out, never seen in train
    return int(hashlib.md5(pkey.encode()).hexdigest(), 16) % 10 == 0

def words_in(meta, t0, t1):
    out = []
    for seg in meta.get("metadata:transcript", []):
        for w in seg.get("words", []):
            s, e = w.get("start"), w.get("end")
            if s is None or e is None:
                continue
            if e > t0 and s < t1:
                out.append(w)
    return out

def reply_mode(ws):
    if not ws:
        return "SILENT"
    span = ws[-1].get("end", 0) - ws[0].get("start", 0)
    return "BACKCHANNEL" if len(ws) <= 2 and span < 1.0 else "REPLY"

cache = {}
def load(f):
    if f not in cache:
        base = f[:-4]
        meta = json.load(open(base + ".json"))
        valid = np.load(f)["smplh:is_valid"].astype(bool)
        dur = sf.info(base + ".wav").duration
        cache[f] = (meta, valid, len(valid) / dur)
    return cache[f]

rows, skipped = [], 0
for key, items in by_inter.items():
    if len(items) != 2:
        skipped += 1
        continue
    for (sp_f, sp_k), (li_f, li_k) in [(items[0], items[1]), (items[1], items[0])]:
        if li_k not in have:
            continue
        try:
            sm, sv, sfps = load(sp_f)
            lm, lv, lfps = load(li_f)
        except Exception as e:
            print("skip", key, e); skipped += 1; continue
        fps = min(sfps, lfps)
        n = min(len(sv), len(lv))
        t = 0.0
        while (t + WIN) * fps <= n:
            a, b = int(t * fps), int((t + WIN) * fps)
            if sv[a:b].mean() >= 0.9 and lv[a:b].mean() >= 0.9:
                lw, sw = words_in(lm, t, t + WIN), words_in(sm, t, t + WIN)
                rows.append(dict(
                    interaction="_".join(key), speaker_file=sp_f, listener_file=li_f,
                    speaker_pkey=sp_k, listener_pkey=li_k, t0=round(t, 2), t1=round(t + WIN, 2),
                    fps=round(fps, 3), listener_mode=reply_mode(lw),
                    n_listener_words=len(lw), n_speaker_words=len(sw),
                    group="val" if (is_val_person(sp_k) or is_val_person(li_k)) else "train"))
            t += WIN

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print("interactions skipped:", skipped, "| windows:", len(df))
print("fps range:", df.fps.min(), df.fps.max())
print(df.group.value_counts().to_string())
print(df.listener_mode.value_counts().to_string())