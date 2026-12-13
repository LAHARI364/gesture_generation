import glob, json, os
import numpy as np
import pandas as pd

ROOT = "/scratch/scratch26/24ec10047/gesture_project/storage/data"
SPLIT = f"{ROOT}/seamless_splits/improvised/dev"

print("== top-level data dir ==")
print(sorted(os.listdir(ROOT))[:30])

npzs = sorted(glob.glob(f"{SPLIT}/**/*.npz", recursive=True))
print("\n== clips in dev:", len(npzs))
print("example:", npzs[0])

print("\n== npz keys (first clip) ==")
d = np.load(npzs[0], allow_pickle=True)
for k in d.files:
    print(k, d[k].shape, d[k].dtype)

print("\n== sibling files of first clip ==")
stem = npzs[0][:-4]
for f in sorted(glob.glob(stem + ".*")):
    print(os.path.basename(f), os.path.getsize(f))

print("\n== json keys (first clip) ==")
jp = stem + ".json"
if os.path.exists(jp):
    j = json.load(open(jp))
    for k, v in j.items():
        print(k, type(v).__name__, (len(v) if hasattr(v, "__len__") else v))
    print("transcript sample:", str(j.get("metadata:transcript"))[:300])

print("\n== csv files ==")
for p in glob.glob(f"{ROOT}/**/*.csv", recursive=True)[:10]:
    df = pd.read_csv(p)
    print(p, df.shape)
    print(list(df.columns))
    print(df.head(2).to_string()[:600])