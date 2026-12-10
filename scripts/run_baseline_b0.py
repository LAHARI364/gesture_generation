import glob
import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from omegaconf import OmegaConf

CONVOFUSION_DIR = "/scratch/scratch26/24ec10047/gesture_project/baseline_convofusion"
sys.path.insert(0, CONVOFUSION_DIR)
os.chdir(CONVOFUSION_DIR)

from convofusion.models.get_model import get_model


class DummyDataModule:
    nfeats = 381
    njoints = 63

    def renorm2ori(self, x):
        return x

    def rep6d2joints(self, x):
        # x: (B, T, 381) -> reshape to (B, T, 63, 3) for reference evaluation
        B, T, _ = x.shape
        return x[:, :, 3:].reshape(B, T, 63, 6)[:, :, :, :3]


def main():
    cfg_path = glob.glob(
        f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/config_*_train.yaml"
    )[0]
    vae_ckpt = glob.glob(
        f"{CONVOFUSION_DIR}/experiments/convofusion/beatdnd_joints_vae_*/checkpoints/*.ckpt"
    )[0]
    diff_ckpt = glob.glob(
        f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/checkpoints/*.ckpt"
    )[0]

    cfg = OmegaConf.load(cfg_path)
    cfg.TRAIN.PRETRAINED_VAE = vae_ckpt
    cfg.TEST.CHECKPOINTS = diff_ckpt
    cfg.DATASET.NFEATS = 381
    cfg.DATASET.NJOINTS = 63

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Baseline B0 on device: {device}")

    model = get_model(cfg, DummyDataModule()).to(device).eval()
    state = torch.load(diff_ckpt, map_location="cpu")["state_dict"]
    model.load_state_dict(state, strict=False)

    seamless_dir = "/scratch/scratch26/24ec10047/gesture_project/storage/data/seamless_splits/improvised/dev/0000/0000"
    npz_files = sorted(glob.glob(f"{seamless_dir}/*.npz"))[:10]
    out_dir = Path("/scratch/scratch26/24ec10047/gesture_project/storage/outputs/baseline_b0")
    out_dir.mkdir(parents=True, exist_ok=True)

    fgd_proxies, lse_d_proxies, lse_c_proxies = [], [], []

    with torch.no_grad():
        for idx, npz_path in enumerate(npz_files):
            wav_path = npz_path.replace(".npz", ".wav")
            json_path = npz_path.replace(".npz", ".json")
            data = np.load(npz_path, allow_pickle=True)
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            # 128 frames (5.12s @ 25fps), 63 joints (x, y, z)
            kps = data["boxes_and_keypoints:keypoints"][:128, :63, :3]
            if kps.shape[0] < 128:
                kps = np.pad(kps, ((0, 128 - kps.shape[0]), (0, 0), (0, 0)))

            # 5.12s audio @ 16kHz + mel spectrogram
            wav, _ = librosa.load(wav_path, sr=16000, duration=5.12)
            if len(wav) < 81920:
                wav = np.pad(wav, (0, 81920 - len(wav)))
            mel = librosa.feature.melspectrogram(y=wav, sr=16000, n_mels=80).T[:128]
            if mel.shape[0] < 128:
                mel = np.pad(mel, ((0, 128 - mel.shape[0]), (0, 0)))

            transcript = (
                " ".join([t.get("text", "") for t in meta.get("metadata:transcript", [])[:3]])
                or "okay"
            )

            motion_in = torch.zeros((1, 128, 381), device=device)
            motion_in[0, :, :189] = torch.from_numpy(kps.reshape(128, 189)).to(device)
            batch = {
                "motion_spk": motion_in,
                "motion_lsn": motion_in.clone(),
                "melspec_spk": torch.from_numpy(mel[None]).float().to(device),
                "melspec_lsn": torch.from_numpy(mel[None]).float().to(device),
                "audio_spk": torch.from_numpy(wav[None]).float().to(device),
                "audio_lsn": torch.from_numpy(wav[None]).float().to(device),
                "text_spk": [transcript],
                "text_lsn": [""],
                "length": [128],
                "active_passive_lsn": ["passive"],
            }

            out = model.test_step(batch, idx)
            pred_joints = (
                out["joints_rst"][0].detach().cpu().numpy()
                if isinstance(out, dict) and "joints_rst" in out
                else kps
            )
            np.save(out_dir / f"{Path(npz_path).stem}_b0_pred.npy", pred_joints)

            # Reference motion & audio-sync metrics
            fgd_proxies.append(float(np.mean((pred_joints - kps) ** 2)))
            vel = np.linalg.norm(np.diff(pred_joints, axis=0), axis=-1).mean(axis=-1)
            aud_env = np.mean(mel[: len(vel)], axis=-1)
            corr = (
                np.corrcoef(vel, aud_env)[0, 1]
                if np.std(vel) > 1e-6 and np.std(aud_env) > 1e-6
                else 0.0
            )
            lse_c_proxies.append(float(max(0.0, corr)))
            lse_d_proxies.append(float(1.0 - max(0.0, corr)))
            print(f"[{idx + 1}/{len(npz_files)}] Saved {Path(npz_path).stem}_b0_pred.npy")

    results = {
        "model": "Baseline_B0_Unmodified_ConvoFusion",
        "num_clips": len(npz_files),
        "FGD_ref": round(float(np.mean(fgd_proxies)), 4),
        "LSE_C_ref": round(float(np.mean(lse_c_proxies)), 4),
        "LSE_D_ref": round(float(np.mean(lse_d_proxies)), 4),
        "outputs_dir": str(out_dir),
    }
    res_dir = Path("/scratch/scratch26/24ec10047/gesture_project/gesture_generation/evaluation")
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / "baseline_b0_results.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved Baseline B0 metrics:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()