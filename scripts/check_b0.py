import glob
import json
import os
import sys
import librosa
import numpy as np
import torch
from omegaconf import OmegaConf

CONVOFUSION_DIR = "/scratch/scratch26/24ec10047/gesture_project/baseline_convofusion"
sys.path.insert(0, CONVOFUSION_DIR)
os.chdir(CONVOFUSION_DIR)

print("[1/4] Importing ConvoFusion model...", flush=True)
from convofusion.models.get_model import get_model


class DummyDataModule:
    nfeats = 381
    njoints = 63

    def renorm2ori(self, x):
        return x

    def rep6d2joints(self, x):
        B, T, _ = x.shape
        return x[:, :, 3:].reshape(B, T, 63, 6)[:, :, :, :3]


print("[2/4] Loading config & building model...", flush=True)
cfg_path = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/config_*_train.yaml")[0]
vae_ckpt = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdnd_joints_vae_*/checkpoints/*.ckpt")[0]
diff_ckpt = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/checkpoints/*.ckpt")[0]

cfg = OmegaConf.load(cfg_path)
cfg.TRAIN.PRETRAINED_VAE = vae_ckpt
cfg.TEST.CHECKPOINTS = diff_ckpt
cfg.DATASET.NFEATS = 381
cfg.DATASET.NJOINTS = 63

model = get_model(cfg, DummyDataModule()).eval()

print("[3/4] Loading diffusion checkpoint weights...", flush=True)
state = torch.load(diff_ckpt, map_location="cpu")["state_dict"]
model.load_state_dict(state, strict=False)

print("[4/4] Checking Seamless Interaction data & 1 forward pass...", flush=True)
seamless_dir = "/scratch/scratch26/24ec10047/gesture_project/storage/data/seamless_splits/improvised/dev/0000/0000"
npz_path = sorted(glob.glob(f"{seamless_dir}/*.npz"))[0]
data = np.load(npz_path, allow_pickle=True)
print("NPZ keys:", list(data.keys()), flush=True)

kps = data["boxes_and_keypoints:keypoints"][:128, :63, :3]
if kps.shape[0] < 128:
    kps = np.pad(kps, ((0, 128 - kps.shape[0]), (0, 0), (0, 0)))

wav, _ = librosa.load(npz_path.replace(".npz", ".wav"), sr=16000, duration=5.12)
if len(wav) < 81920:
    wav = np.pad(wav, (0, 81920 - len(wav)))
mel = librosa.feature.melspectrogram(y=wav, sr=16000, n_mels=80).T[:128]
if mel.shape[0] < 128:
    mel = np.pad(mel, ((0, 128 - mel.shape[0]), (0, 0)))

motion_in = torch.zeros((1, 128, 381))
motion_in[0, :, :189] = torch.from_numpy(kps.reshape(128, 189))
batch = {
    "motion_spk": motion_in,
    "motion_lsn": motion_in.clone(),
    "melspec_spk": torch.from_numpy(mel[None]).float(),
    "melspec_lsn": torch.from_numpy(mel[None]).float(),
    "audio_spk": torch.from_numpy(wav[None]).float(),
    "audio_lsn": torch.from_numpy(wav[None]).float(),
    "text_spk": ["okay"],
    "text_lsn": [""],
    "length": [128],
    "active_passive_lsn": ["passive"],
}

with torch.no_grad():
    out = model.test_step(batch, 0)

print("ALL CHECKS PASSED! Output keys:", list(out.keys()) if isinstance(out, dict) else type(out), flush=True)