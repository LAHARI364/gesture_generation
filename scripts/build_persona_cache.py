import json
from pathlib import Path
import pandas as pd

ASSETS = Path("/scratch/scratch26/24ec10047/gesture_project/storage/data/seamless_interaction/assets")
OUT = Path("/scratch/scratch26/24ec10047/gesture_project/storage/cache/persona")
OUT.mkdir(parents=True, exist_ok=True)

COLS = ["openness_raw", "conscientiousness_raw", "extraversion_raw",
        "agreeableness_raw", "neuroticism_raw"]  # O, C, E, A, N
HIGH = ["curious and open to new ideas", "organized and careful",
        "outgoing and talkative", "warm and cooperative",
        "anxious and emotionally reactive"]
LOW = ["practical and prefers the familiar", "spontaneous and relaxed",
       "reserved and quiet", "blunt and skeptical",
       "calm and emotionally steady"]

df = pd.read_csv(ASSETS / "participants.csv", dtype=str)
n_total = len(df)
for c in COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")  # 'Undisclosed' -> NaN
df = df.dropna(subset=COLS)
n_dup = df.duplicated(["vendor_id", "participant_id"]).sum()
df = df.drop_duplicates(["vendor_id", "participant_id"])
print(f"rows: {n_total}, usable: {len(df)}, duplicate ids dropped: {n_dup}")
print("raw range:", df[COLS].min().min(), df[COLS].max().max())

def card(vec):
    parts = [HIGH[i] if v >= 0.65 else LOW[i]
             for i, v in enumerate(vec) if v >= 0.65 or v <= 0.35]
    return ("This person is " + ", ".join(parts) + ".") if parts else \
           "This person has a balanced, middle-of-the-road personality."

for _, r in df.iterrows():
    assert all(pd.notna(r[c]) for c in COLS), r.participant_id
    vec = [min(1.0, max(0.0, (float(r[c]) - 1) / 4)) for c in COLS]
    key = f"V{str(r.vendor_id).zfill(2)}_{r.participant_id}"
    rec = {"participant_id": key, "vector": [round(v, 4) for v in vec],
           "order": "OCEAN", "card": card(vec), "persona_source": "real"}
    (OUT / f"{key}.json").write_text(json.dumps(rec, indent=2))

print("saved to", OUT)