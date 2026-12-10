import glob
import json
import os
import sys
from pathlib import Path
import librosa
import numpy as np
import scipy.linalg
import torch
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist

REPO_DIR = Path(__file__).resolve().parent.parent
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


def compute_fgd(gen_feats, ref_feats):
    mu1, sigma1 = np.mean(gen_feats, axis=0), np.cov(gen_feats, rowvar=False) + np.eye(gen_feats.shape[1]) * 1e-6
    mu2, sigma2 = np.mean(ref_feats, axis=0), np.cov(ref_feats, rowvar=False) + np.eye(ref_feats.shape[1]) * 1e-6
    diff = mu1 - mu2
    covmean = scipy.linalg.sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Baseline B0 on device: {device}", flush=True)

    cfg_path = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/config_*_train.yaml")[0]
    vae_ckpt = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdnd_joints_vae_*/checkpoints/*.ckpt")[0]
    diff_ckpt = glob.glob(f"{CONVOFUSION_DIR}/experiments/convofusion/beatdndspk_joints_rld_*/checkpoints/*.ckpt")[0]

    cfg = OmegaConf.load(cfg_path)
    cfg.TRAIN.PRETRAINED_VAE = vae_ckpt
    cfg.TEST.CHECKPOINTS = diff_ckpt
    cfg.DATASET.NFEATS = 189
    cfg.DATASET.NJOINTS = 63

    model = get_model(cfg, DummyDataModule()).to(device).eval()
    model.WEG_type = "no"
    state = torch.load(diff_ckpt, map_location=device)["state_dict"]
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    model.load_state_dict(state, strict=False)
    print(f"missing: {len(missing)}, unexpected: {len(unexpected)}", flush=True)
    print("missing sample:", missing[:5], flush=True)
    print("unexpected sample:", unexpected[:5], flush=True)
    print(f"missing: {len(missing)}, unexpected: {len(unexpected)}", flush=True)
    print("missing sample:", missing[:5], flush=True)
    print("unexpected sample:", unexpected[:5], flush=True)
    seamless_dir = "/scratch/scratch26/24ec10047/gesture_project/storage/data/seamless_splits/improvised/dev"
    npz_files = sorted(glob.glob(f"{seamless_dir}/**/*.npz", recursive=True))[:10]

    out_dir = Path("/scratch/scratch26/24ec10047/gesture_project/storage/outputs/baseline_b0")
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_all, ref_all, lse_c_scores = [], [], []

    for idx, npz_path in enumerate(npz_files):
        data = np.load(npz_path, allow_pickle=True)
        kps = data["boxes_and_keypoints:keypoints"][:128, :63, :3]
        if kps.shape[0] < 128:
            kps = np.pad(kps, ((0, 128 - kps.shape[0]), (0, 0), (0, 0)))

        json_path = npz_path.replace(".npz", ".json")
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            transcript = (
                " ".join([t.get("text", "") for t in meta.get("metadata:transcript", [])[:3]]).strip()
                or "okay"
            )
        else:
            transcript = "okay"

        wav_path = npz_path.replace(".npz", ".wav")
        if os.path.exists(wav_path):
            wav, _ = librosa.load(wav_path, sr=16000, duration=5.12)
        else:
            wav = np.zeros(81920, dtype=np.float32)
        if len(wav) < 81920:
            wav = np.pad(wav, (0, 81920 - len(wav)))
        mel = librosa.feature.melspectrogram(y=wav, sr=16000, n_mels=80).T[:128]
        if mel.shape[0] < 128:
            mel = np.pad(mel, ((0, 128 - mel.shape[0]), (0, 0)))

        motion_in = torch.from_numpy(kps.reshape(128, 189)).float()[None].to(device)

        batch = {
            "motion_spk": motion_in,
            "motion_lsn": motion_in.clone(),
            "melspec_spk": torch.from_numpy(mel[None]).float().to(device),
            "melspec_lsn": torch.from_numpy(mel[None]).float().to(device),
            "text_spk": [transcript],
            "text_lsn": [""],
            "length": [128],
            "active_passive_lsn": torch.zeros((1, 1), dtype=torch.long, device=device),
            "lsn_id": [0],
        }

        with torch.no_grad():
            out = model.test_diffusion_forward(batch, finetune_decoder=False, split="test")

        pred_feats = out["m_rst"][0].detach().cpu().numpy()
        np.save(out_dir / f"clip_{idx:02d}_{Path(npz_path).stem}.npy", pred_feats)

        if pred_feats.ndim == 2 and pred_feats.shape[-1] == 189:
            pred_joints = pred_feats.reshape(pred_feats.shape[0], 63, 3)
        elif pred_feats.ndim == 2 and pred_feats.shape[-1] == 381:
            pred_joints = pred_feats[:, 3:].reshape(pred_feats.shape[0], 63, 6)[:, :, :3]
        elif pred_feats.ndim == 3:
            pred_joints = pred_feats
        else:
            pred_joints = pred_feats.reshape(pred_feats.shape[0], -1, 3)

        t_len = min(pred_joints.shape[0], kps.shape[0])
        gen_flat = pred_joints[:t_len].reshape(t_len, -1)
        ref_flat = kps[:t_len].reshape(t_len, -1)
        gen_all.append(gen_flat)
        ref_all.append(ref_flat)

        vel = np.linalg.norm(np.diff(pred_joints[:t_len], axis=0), axis=-1).mean(axis=-1)
        audio_env = np.mean(mel[: len(vel)], axis=-1)
        if np.std(vel) > 1e-8 and np.std(audio_env) > 1e-8:
            lse_c_scores.append(float(np.corrcoef(vel, audio_env)[0, 1]))
        else:
            lse_c_scores.append(0.0)

        print(f"Generated clip {idx + 1}/{len(npz_files)}: {Path(npz_path).name}", flush=True)

    gen_cat = np.concatenate(gen_all, axis=0)
    ref_cat = np.concatenate(ref_all, axis=0)
    fgd_ref = compute_fgd(gen_cat, ref_cat)
    lse_c_ref = float(np.mean(lse_c_scores))
    clip_means = np.stack([g.mean(axis=0) for g in gen_all])
    lse_d_ref = float(np.mean(pdist(clip_means))) if len(clip_means) > 1 else 0.0

    results = {
        "model": "baseline_b0_convofusion_zeroshot",
        "num_clips": len(npz_files),
        "FGD_ref": round(fgd_ref, 4),
        "LSE_C_ref": round(lse_c_ref, 4),
        "LSE_D_ref": round(lse_d_ref, 4),
    }

    eval_dir = REPO_DIR / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    res_path = eval_dir / "baseline_b0_results.json"
    with open(res_path, "w") as f:
        json.dump(results, f, indent=2)

    print("Saved results:", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
