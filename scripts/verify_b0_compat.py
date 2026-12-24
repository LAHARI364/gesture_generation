import glob
import os
import sys
from pathlib import Path
import torch
from omegaconf import OmegaConf

CONVOFUSION_DIR = "/scratch/scratch26/24ec10047/gesture_project/baseline_convofusion"
sys.path.insert(0, CONVOFUSION_DIR)
os.chdir(CONVOFUSION_DIR)

from convofusion.models.get_model import get_model


class DummyDataModule:
    nfeats = 189
    njoints = 63

    def renorm2ori(self, x):
        return x

    def rep6d2joints(self, x):
        if x.ndim == 4:
            return x
        B, T, D = x.shape
        if D == 189:
            return x.reshape(B, T, 63, 3)
        return x[:, :, 3:].reshape(B, T, 63, 6)[:, :, :, :3]


def inspect_ckpt(name, path):
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
    print(f"\n=== {name}: {Path(path).name} ===")
    print("Top-level keys:", list(ckpt.keys())[:10] if isinstance(ckpt, dict) else type(ckpt))
    print("Total tensors:", len(sd))
    for k, v in list(sd.items())[:10]:
        print(f"  {k}: {tuple(v.shape)}")
    return sd


def main():
    cfg_path = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/config_*_train.yaml")[0]
    vae_ckpt = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdnd_joints_vae_*/checkpoints/*.ckpt")[0]
    diff_ckpt = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/checkpoints/*.ckpt")[0]
    eval_ckpts = glob.glob(f"{CONVOFUSION_DIR}/experiments/eval/archive/**/*", recursive=True)

    cfg = OmegaConf.load(cfg_path)
    print("=== Original ConvoFusion Config ===")
    print("model keys:", list(cfg.model.keys()))
    print("model_type:", cfg.model.get("model_type"), "| condition:", cfg.model.get("condition"))
    print("DATASET keys:", {k: cfg.DATASET.get(k) for k in ("NFEATS", "NJOINTS", "FPS") if k in cfg.DATASET})

    cfg.TRAIN.PRETRAINED_VAE = vae_ckpt
    cfg.TEST.CHECKPOINTS = diff_ckpt
    cfg.DATASET.NFEATS = 189
    cfg.DATASET.NJOINTS = 63

    model = get_model(cfg, DummyDataModule()).eval()
    diff_sd = inspect_ckpt("Diffusion", diff_ckpt)
    inspect_ckpt("VAE", vae_ckpt)

    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(diff_sd.keys())
    print(f"\nDiffusion load check -> missing: {len(model_keys - ckpt_keys)}, unexpected: {len(ckpt_keys - model_keys)}")
    if model_keys - ckpt_keys:
        print("  missing sample:", sorted(model_keys - ckpt_keys)[:5])
    if ckpt_keys - model_keys:
        print("  unexpected sample:", sorted(ckpt_keys - model_keys)[:5])

    print("\n=== Eval Archive Files (FGD) ===")
    for p in sorted(eval_ckpts):
        if os.path.isfile(p):
            print(" ", p)
            if p.endswith((".ckpt", ".pth", ".pt")):
                try:
                    inspect_ckpt("Eval", p)
                except Exception as exc:
                    print("  Could not load:", exc)


if __name__ == "__main__":
    main()