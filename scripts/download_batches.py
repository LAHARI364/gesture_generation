import sys, glob, os
from seamless_interaction.fs import DatasetConfig, SeamlessInteractionFS

OUT = "/scratch/scratch26/24ec10047/gesture_project/storage/data/seamless_full"
label = sys.argv[1]
for b in map(int, sys.argv[2:]):
    fs = SeamlessInteractionFS(config=DatasetConfig(
        label=label, split="train", num_workers=8, local_dir=OUT))
    fs.download_batch_from_hf(batch_idx=b)
    for f in glob.glob(f"{OUT}/{label}/train/{b:04d}/**/*.mp4", recursive=True):
        os.remove(f)   # only audio, transcript and motion are needed
    print(f"batch {b} done", flush=True)