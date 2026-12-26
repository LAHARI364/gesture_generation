import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
import soundfile as sf
import torch
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist

REPO_DIR = Path(__file__).resolve().parent.parent
CONVOFUSION_DIR = "/scratch/scratch26/24ec10047/gesture_project/baseline_convofusion"
sys.path.insert(0, str(REPO_DIR))
from utils.transcript import parse, window as transcript_window

sys.path.insert(0, CONVOFUSION_DIR)
sys.path.insert(0, str(Path(CONVOFUSION_DIR) / "quant_eval"))
os.chdir(CONVOFUSION_DIR)
from convofusion.models.get_model import get_model
from motion_autoencoder import HalfEmbeddingNet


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


def safe_speaker_transcript(json_path: str, t0: float, t1: float) -> str:
    if not os.path.exists(json_path):
        return "okay"
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    try:
        rec = parse(meta)
        txt = transcript_window(rec, t0, t1)["text"].strip()
        if txt:
            return txt
    except Exception:
        pass
    segs = meta.get("metadata:transcript", []) or []
    fallback = " ".join(
        str(s.get("transcript", "")).strip()
        for s in segs
        if s.get("start") is not None and s.get("end") is not None and float(s["end"]) > t0 and float(s["start"]) < t1
    ).strip()
    return fallback or "okay"


def pad_100_to_128(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] >= 128:
        return arr[:128]
    pad_len = 128 - arr.shape[0]
    last = np.repeat(arr[-1:], pad_len, axis=0)
    return np.concatenate([arr, last], axis=0)


def render_skeleton_mp4(joints_100: np.ndarray, wav: np.ndarray, out_mp4: Path, fps: int = 25) -> bool:
    ffmpeg_bin = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if not ffmpeg_bin or not os.path.exists(ffmpeg_bin):
        return False
    tmp_dir = out_mp4.parent / f"_tmp_{out_mp4.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wav_path = tmp_dir / "audio.wav"
    sf.write(wav_path, wav[: 4 * 16000], 16000)

    pts = joints_100.reshape(-1, 63, 3)
    body_edges = [
        (0, 1), (1, 2), (2, 5), (5, 6), (6, 7), (1, 9), (9, 10), (10, 11),
        (1, 4), (4, 3), (3, 13), (13, 14), (14, 15), (15, 16),
        (3, 18), (18, 19), (19, 20), (20, 21), (13, 18),
    ]

    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    for t in range(len(pts)):
        ax.clear()
        frame = pts[t]
        ax.scatter(frame[:, 0], frame[:, 1], s=6, c="#1f77b4")
        for a, b in body_edges:
            ax.plot([frame[a, 0], frame[b, 0]], [frame[a, 1], frame[b, 1]], c="#222222", lw=1.2)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.5, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.savefig(tmp_dir / f"frame_{t:04d}.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    cmd = [
        ffmpeg_bin, "-y", "-framerate", str(fps),
        "-i", str(tmp_dir / "frame_%04d.png"),
        "-i", str(wav_path),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "mpeg4", "-q:v", "5", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return True


def frechet_distance(feats_a: np.ndarray, feats_b: np.ndarray) -> float:
    mu1, mu2 = np.mean(feats_a, axis=0), np.mean(feats_b, axis=0)
    sigma1 = np.cov(feats_a, rowvar=False) + np.eye(feats_a.shape[1]) * 1e-6
    sigma2 = np.cov(feats_b, rowvar=False) + np.eye(feats_b.shape[1]) * 1e-6
    covmean = scipy.linalg.sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def compute_fidnet_fgd(pred_128_list, gt_128_list, device):
    fid_path = Path(CONVOFUSION_DIR) / "experiments" / "eval" / "fid_eval.zip"
    if not fid_path.exists():
        return None, "fid_eval.zip not found"
    ckpt = torch.load(fid_path, map_location=device)
    state = {k.replace("module.", ""): v for k, v in ckpt["model_state"].items()}
    fid_net = HalfEmbeddingNet(pose_length=128, pose_dim=189, feature_length=300).to(device).eval()
    fid_net.load_state_dict(state, strict=True)

    # dyadic_eval.py expects 1x metre scale (without dataset.py's *3 factor)
    pred_t = torch.from_numpy(np.stack(pred_128_list) / 3.0).float().to(device)
    gt_t = torch.from_numpy(np.stack(gt_128_list) / 3.0).float().to(device)
    with torch.no_grad():
        pred_emb = fid_net(pred_t).detach().cpu().numpy()
        gt_emb = fid_net(gt_t).detach().cpu().numpy()
    return round(frechet_distance(pred_emb, gt_emb), 4), "HalfEmbeddingNet loaded strict=True (note: low sample count N < 300)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=Path, default=None, help="Path to Track A storage/cache/VERSION.txt")
    ap.add_argument("--max_clips", type=int, default=15)
    args = ap.parse_args()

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
    model.load_state_dict(state, strict=False)

    motion_root = None
    if args.version and args.version.exists():
        motion_root = Path(json.loads(args.version.read_text())["paths"]["motion"])
        print("Using M5C normalized motion cache:", motion_root, flush=True)

    eval_json = REPO_DIR / "evaluation" / "phase0_eval_clips.json"
    if eval_json.exists():
        clips = json.loads(eval_json.read_text(encoding="utf-8"))[: args.max_clips]
    else:
        seamless_dir = "/scratch/scratch26/24ec10047/gesture_project/storage/data/seamless_splits/improvised/dev"
        clips = [
            {"speaker_file": p, "listener_file": p, "t0": 0.0, "t1": 4.0, "listener_mode": "UNKNOWN", "interaction": Path(p).stem}
            for p in sorted(glob.glob(f"{seamless_dir}/**/*.npz", recursive=True))[: args.max_clips]
        ]

    out_base = Path("/scratch/scratch26/24ec10047/gesture_project/storage/outputs/baseline_b0")
    motion_dir = out_base / "motions"
    video_dir = out_base / "videos"
    motion_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    gen_all, pred_128_all, gt_128_all, vel_corrs, valid_mses = [], [], [], [], []
    rendered_videos = 0

    for idx, c in enumerate(clips):
        sp_npz = c["speaker_file"]
        li_npz = c["listener_file"]
        t0, t1 = float(c["t0"]), float(c["t1"])
        key = f"{t0:.2f}"

        if motion_root is not None:
            with np.load(motion_root / (Path(sp_npz).stem + ".npz"), allow_pickle=False) as z:
                sp_motion_100 = z[key]
            with np.load(motion_root / (Path(li_npz).stem + ".npz"), allow_pickle=False) as z:
                li_motion_100, li_mask_100 = z[key], z["valid_" + key]
        else:
            d = np.load(sp_npz, allow_pickle=True)
            sp_motion_100 = d["boxes_and_keypoints:keypoints"][:100, :63, :3].reshape(-1, 189).astype(np.float32)
            if sp_motion_100.shape[0] < 100:
                sp_motion_100 = np.pad(sp_motion_100, ((0, 100 - sp_motion_100.shape[0]), (0, 0)))
            li_motion_100 = sp_motion_100.copy()
            li_mask_100 = np.ones((100,), dtype=bool)

        sp_motion_128 = pad_100_to_128(sp_motion_100)
        li_motion_128 = pad_100_to_128(li_motion_100)

        transcript = safe_speaker_transcript(sp_npz.replace(".npz", ".json"), t0, t1)

        wav_path = sp_npz.replace(".npz", ".wav")
        if os.path.exists(wav_path):
            wav, _ = librosa.load(wav_path, sr=16000, offset=t0, duration=5.12)
        else:
            wav = np.zeros(81920, dtype=np.float32)
        if len(wav) < 81920:
            wav = np.pad(wav, (0, 81920 - len(wav)))
        mel = librosa.feature.melspectrogram(y=wav, sr=16000, n_mels=80).T[:128]
        if mel.shape[0] < 128:
            mel = np.pad(mel, ((0, 128 - mel.shape[0]), (0, 0)))

        batch = {
            "motion_spk": torch.from_numpy(sp_motion_128[None]).float().to(device),
            "motion_lsn": torch.from_numpy(li_motion_128[None]).float().to(device),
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

        pred_128 = out["m_rst"][0].detach().cpu().numpy()
        pred_100 = pred_128[:100]

        clip_tag = f"clip_{idx:02d}_{c['interaction']}_{c.get('listener_mode', 'UNK')}"
        np.save(motion_dir / f"{clip_tag}_100f.npy", pred_100)
        np.save(motion_dir / f"{clip_tag}_128f.npy", pred_128)

        pred_joints_100 = pred_100.reshape(100, 63, 3)
        if render_skeleton_mp4(pred_joints_100, wav, video_dir / f"{clip_tag}.mp4"):
            rendered_videos += 1

        if li_mask_100.any():
            valid_mses.append(float(np.mean((pred_100[li_mask_100] - li_motion_100[li_mask_100]) ** 2)))

        gen_all.append(pred_100)
        pred_128_all.append(pred_128)
        gt_128_all.append(li_motion_128)

        vel = np.linalg.norm(np.diff(pred_joints_100, axis=0), axis=-1).mean(axis=-1)
        audio_env = np.mean(mel[: len(vel)], axis=-1)
        if np.std(vel) > 1e-8 and np.std(audio_env) > 1e-8:
            vel_corrs.append(float(np.corrcoef(vel, audio_env)[0, 1]))
        else:
            vel_corrs.append(0.0)

        print(f"[{idx + 1}/{len(clips)}] {clip_tag} | spk='{transcript[:40]}'", flush=True)

    fgd_score, fgd_note = (None, "No M5C ground truth")
    if motion_root is not None:
        try:
            fgd_score, fgd_note = compute_fidnet_fgd(pred_128_all, gt_128_all, device)
        except Exception as exc:
            fgd_note = f"FIDNet error: {exc}"

    clip_means = np.stack([g.mean(axis=0) for g in gen_all])
    results = {
        "model": "baseline_b0_convofusion_zeroshot",
        "num_clips": len(clips),
        "motion_source": str(motion_root) if motion_root else "raw_seamless_fallback",
        "rendered_videos": rendered_videos,
        "valid_masked_mse": round(float(np.mean(valid_mses)), 4) if valid_mses else None,
        "body_audio_vel_corr": round(float(np.mean(vel_corrs)), 4),
        "motion_diversity_pdist": round(float(np.mean(pdist(clip_means))), 4) if len(clip_means) > 1 else 0.0,
        "fgd_fidnet_preliminary": fgd_score,
        "fgd_compatible": fgd_score is not None,
        "fgd_note": fgd_note,
        "lse_c": None,
        "lse_d": None,
        "lse_note": "Requires face renderer (LivePortrait/GAGAvatar) + Wav2Lip + SyncNet on REPLY/BACKCHANNEL clips.",
        "outputs_dir": str(out_base),
    }

    res_path = REPO_DIR / "evaluation" / "baseline_b0_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved results:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()