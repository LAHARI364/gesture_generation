import pandas as pd

BASE = "/scratch/scratch26/24ec10047/gesture_project/storage/cache"
df = pd.read_csv(f"{BASE}/manifest_pairs.csv")

talk = df[df.n_speaker_words > 0]
quiet = df[(df.n_speaker_words == 0) & (df.listener_mode == "SILENT")]  # "nothing happens" cases
quiet = quiet.sample(frac=0.15, random_state=0)
pool = pd.concat([talk, quiet])

CAP = {"train": 8000, "val": 1500}  # per reply mode
parts = []
for g, cap in CAP.items():
    for mode, d in pool[pool.group == g].groupby("listener_mode"):
        parts.append(d.sample(min(cap, len(d)), random_state=0))
sub = pd.concat(parts).sort_values(["speaker_file", "t0"]).reset_index(drop=True)
sub.to_csv(f"{BASE}/manifest_subset.csv", index=False)
print(len(sub), "windows")
print(sub.groupby(["group", "listener_mode"]).size().to_string())
print("speaker files:", sub.speaker_file.nunique(), "| listener files:", sub.listener_file.nunique())