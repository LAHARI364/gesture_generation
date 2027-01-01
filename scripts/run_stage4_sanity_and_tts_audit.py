import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from motion.persona_convofusion import PersonaAudioConditionedConvoFusion, encode_reaction_vector
from personas.registry import load_all_eval_personas
from schemas.constants import ReplyMode
from schemas.models import ReactionCard, ReplyPlan
from speech.tts_wrapper import compare_wavlm_real_vs_synth, extract_wavlm_16k, synthesize_reply
from utils.track_a import TrackA


def run_tts_and_wavlm_gap_audit(train_ds: TrackA, num_samples: int = 12) -> dict:
    eval_personas = load_all_eval_personas()
    samples = []
    cos_sims, pooled_sims, l2_dists = [], [], []
    backchannel_durations = []
    silent_max_amps = []

    picked = 0
    for i in range(len(train_ds)):
        (cond, _), ((targets, _), rx_target) = train_ds[i]
        mode = targets.window.reply_mode
        text = (targets.listener_text or "").strip()
        if mode != ReplyMode.SILENT and not text:
            continue

        # Enforce plan contract word limits
        if mode == ReplyMode.SILENT:
            plan = ReplyPlan(mode=ReplyMode.SILENT, text="")
        elif mode == ReplyMode.BACKCHANNEL:
            words = text.split()[:2]
            plan = ReplyPlan(mode=ReplyMode.BACKCHANNEL, text=" ".join(words) if words else "Mm-hmm.")
        else:
            words = text.split()[:8]
            plan = ReplyPlan(mode=ReplyMode.REPLY, text=" ".join(words) if words else "I understand.")

        card = rx_target.card if rx_target.card is not None else ReactionCard(category="neutral", intensity=0.5)
        persona = cond.persona.model_copy(deep=True)
        # Attach a valid evaluation voice reference for XTTS-v2
        persona.voice_ref = eval_personas[picked % len(eval_personas)].voice_ref

        wav_16k, active_dur_s = synthesize_reply(plan, card, persona, use_tts=True, window_s=4.0)
        assert wav_16k.shape == (64000,), f"Expected 64000 samples, got {wav_16k.shape}"

        if mode == ReplyMode.SILENT:
            silent_max_amps.append(float(np.max(np.abs(wav_16k))))
        elif mode == ReplyMode.BACKCHANNEL:
            backchannel_durations.append(active_dur_s)

        synth_wavlm = extract_wavlm_16k(wav_16k)
        gap = compare_wavlm_real_vs_synth(targets.listener_wavlm, synth_wavlm)
        if mode != ReplyMode.SILENT:
            cos_sims.append(gap["frame_cosine_sim"])
            pooled_sims.append(gap["pooled_cosine_sim"])
            l2_dists.append(gap["mean_frame_l2"])

        samples.append({
            "track_a_idx": i,
            "mode": mode.value,
            "text": plan.text,
            "active_dur_s": active_dur_s,
            **gap,
        })
        print(
            f"[TTS Audit {picked + 1}/{num_samples}] mode={mode.value} dur={active_dur_s:.2f}s "
            f"pooled_cos={gap['pooled_cosine_sim']:.4f} frame_cos={gap['frame_cosine_sim']:.4f}",
            flush=True,
        )
        picked += 1
        if picked >= num_samples:
            break

    mean_pooled = round(float(np.mean(pooled_sims)), 4) if pooled_sims else 0.0
    domain_gap_detected = mean_pooled < 0.85
    return {
        "num_clips": len(samples),
        "sample_rate_hz": 16000,
        "window_samples": 64000,
        "silent_max_amplitude": max(silent_max_amps) if silent_max_amps else 0.0,
        "max_backchannel_duration_s": max(backchannel_durations) if backchannel_durations else 0.0,
        "backchannels_under_1s": all(d < 1.0 for d in backchannel_durations),
        "spoken_mean_frame_cosine_sim": round(float(np.mean(cos_sims)), 4) if cos_sims else None,
        "spoken_mean_pooled_cosine_sim": mean_pooled,
        "spoken_mean_frame_l2": round(float(np.mean(l2_dists)), 4) if l2_dists else None,
        "domain_gap_detected": domain_gap_detected,
        "recommendation": (
            "Mix real + synthetic TTS WavLM features during Stage 6 training (pooled cosine < 0.85)."
            if domain_gap_detected
            else "TTS WavLM embeddings align closely with real Seamless listener audio."
        ),
        "samples": samples,
    }


def run_convofusion_sanity_overfit(
    train_ds: TrackA, num_clips: int = 32, steps: int = 120, base_ckpt: str = ""
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    sample_indices = np.linspace(0, len(train_ds) - 1, num=min(num_clips, len(train_ds)), dtype=int)
    spk_motions, spk_wavlms, lsn_motions, lsn_masks, lsn_wavlms, oceans, rx_vecs, has_rx = [], [], [], [], [], [], [], []
    for idx in sample_indices:
        (cond, (spk_m, spk_mask)), ((targets, (lsn_m, lsn_mask)), rx_target) = train_ds[int(idx)]
        spk_clean = np.where(spk_mask[:, None], spk_m, 0.0).astype(np.float32)
        spk_motions.append(spk_clean)
        spk_wavlms.append(np.asarray(cond.speaker.wavlm_features, dtype=np.float32))
        lsn_motions.append(lsn_m)
        lsn_masks.append(lsn_mask)
        lsn_wavlms.append(np.asarray(targets.listener_wavlm, dtype=np.float32))
        oceans.append(cond.persona.big_five)
        has_rx.append(rx_target.card is not None)
        if rx_target.card is not None:
            rx_vecs.append(encode_reaction_vector(rx_target.card.category, rx_target.card.intensity, device=torch.device("cpu")).numpy())
        else:
            rx_vecs.append(np.zeros(11, dtype=np.float32))

    spk_m_t = torch.tensor(np.stack(spk_motions), dtype=torch.float32, device=device)
    spk_w_t = torch.tensor(np.stack(spk_wavlms), dtype=torch.float32, device=device)
    lsn_m_t = torch.tensor(np.stack(lsn_motions), dtype=torch.float32, device=device)
    mask_t = torch.tensor(np.stack(lsn_masks), dtype=torch.bool, device=device).unsqueeze(-1).float()
    lsn_w_t = torch.tensor(np.stack(lsn_wavlms), dtype=torch.float32, device=device)
    ocean_t = torch.tensor(np.stack(oceans), dtype=torch.float32, device=device)
    rx_t = torch.tensor(np.stack(rx_vecs), dtype=torch.float32, device=device)
    has_rx_t = torch.tensor(has_rx, dtype=torch.bool, device=device)

    model = PersonaAudioConditionedConvoFusion(null_dropout_prob=0.15).to(device)
    if base_ckpt:
        model.load_base_backbone(base_ckpt, freeze=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    frozen_params = [p for p in model.parameters() if not p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=2e-3, weight_decay=1e-4)

    initial_loss = None
    final_loss = None
    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        t_val = torch.rand((num_clips, 1), device=device)
        noise = torch.randn_like(lsn_m_t)
        noisy = (1.0 - t_val.unsqueeze(-1)) * lsn_m_t + t_val.unsqueeze(-1) * noise

        drop_rx = (~has_rx_t) | (torch.rand(num_clips, device=device) < 0.15)
        pred_eps = model.predict_noise(
            noisy, t_val, spk_m_t, spk_w_t,
            lsn_wavlm=lsn_w_t, persona_ocean=ocean_t, reaction_vec=rx_t,
            drop_reaction=drop_rx,
        )
        sq_err = ((pred_eps - noise) ** 2) * mask_t
        loss = sq_err.sum() / torch.clamp(mask_t.sum() * lsn_m_t.shape[-1], min=1.0)
        loss.backward()
        optimizer.step()

        if step == 1:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())
        if step % 30 == 0 or step == 1:
            print(f"[Overfit Step {step:03d}/{steps}] masked_diffusion_mse={final_loss:.5f}", flush=True)

    # Save sanity overfit checkpoint
    ckpt_out = Path("/scratch/scratch26/24ec10047/gesture_project/storage/checkpoints/stage4_sanity_overfit.pt")
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "steps": steps, "num_clips": num_clips}, ckpt_out)

    # Stream-nulling & CFG sensitivity checks on first 8 clips
    model.eval()
    sub = slice(0, min(8, num_clips))
    m_full = model.sample_motion(
        spk_m_t[sub], spk_w_t[sub], lsn_wavlm=lsn_w_t[sub], persona_ocean=ocean_t[sub], reaction_vec=rx_t[sub],
        w_audio=1.5, w_persona=1.5, w_reaction=1.0, seed=42,
    )
    m_no_audio = model.sample_motion(
        spk_m_t[sub], spk_w_t[sub], lsn_wavlm=None, persona_ocean=ocean_t[sub], reaction_vec=rx_t[sub],
        w_audio=0.0, w_persona=1.5, w_reaction=1.0, seed=42,
    )
    m_no_persona = model.sample_motion(
        spk_m_t[sub], spk_w_t[sub], lsn_wavlm=lsn_w_t[sub], persona_ocean=None, reaction_vec=rx_t[sub],
        w_audio=1.5, w_persona=0.0, w_reaction=1.0, seed=42,
    )
    m_high_persona = model.sample_motion(
        spk_m_t[sub], spk_w_t[sub], lsn_wavlm=lsn_w_t[sub], persona_ocean=ocean_t[sub], reaction_vec=rx_t[sub],
        w_audio=1.5, w_persona=3.0, w_reaction=1.0, seed=42,
    )

    audio_null_shift = float(F.mse_loss(m_full, m_no_audio).item())
    persona_null_shift = float(F.mse_loss(m_full, m_no_persona).item())
    persona_cfg_dial_shift = float(F.mse_loss(m_no_persona, m_high_persona).item())

    return {
        "num_clips": num_clips,
        "overfit_steps": steps,
        "null_dropout_prob": 0.15,
        "base_backbone_frozen": bool(base_ckpt),
        "trainable_param_count": sum(p.numel() for p in trainable_params),
        "frozen_backbone_param_count": sum(p.numel() for p in frozen_params),
        "initial_masked_mse": round(initial_loss, 5),
        "final_masked_mse": round(final_loss, 5),
        "loss_reduction_ratio": round(final_loss / max(initial_loss, 1e-8), 4),
        "loss_actually_decreased": bool(final_loss < 0.7 * initial_loss),
        "stream_sensitivity_checks": {
            "null_listener_audio_motion_shift_mse": round(audio_null_shift, 6),
            "null_persona_motion_shift_mse": round(persona_null_shift, 6),
            "w_persona_dial_0_vs_3_shift_mse": round(persona_cfg_dial_shift, 6),
            "all_streams_active_and_sensitive": (
                audio_null_shift > 1e-4 and persona_null_shift > 1e-4 and persona_cfg_dial_shift > 1e-4
                and final_loss < 0.7 * initial_loss
            ),
        },
        "checkpoint_path": str(ckpt_out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--version",
        type=Path,
        default=Path("/scratch/scratch26/24na10055/gesture_project/storage/cache/VERSION.txt"),
    )
    ap.add_argument("--overfit_clips", type=int, default=32)
    ap.add_argument("--overfit_steps", type=int, default=120)
    ap.add_argument("--base_ckpt", type=str, default="")
    args = ap.parse_args()

    train_ds = TrackA.open(args.version, split="train")
    print(f"Opened TrackA train split ({len(train_ds)} windows) for Stage 4 audit & sanity overfit.", flush=True)

    tts_clips = getattr(args, "tts_clips", 0)
    if tts_clips > 0:
        tts_report = run_tts_and_wavlm_gap_audit(train_ds, num_samples=tts_clips)
        tts_out = REPO_DIR / "evaluation" / "stage4_tts_wavlm_gap.json"
        tts_out.write_text(json.dumps(tts_report, indent=2) + "\n", encoding="utf-8")
        print("Saved Stage 4 TTS & WavLM gap report to", tts_out, flush=True)

    overfit_report = run_convofusion_sanity_overfit(
        train_ds, num_clips=args.overfit_clips, steps=args.overfit_steps, base_ckpt=args.base_ckpt
    )
    overfit_out = REPO_DIR / "evaluation" / "stage4_sanity_overfit_results.json"
    overfit_out.write_text(json.dumps(overfit_report, indent=2) + "\n", encoding="utf-8")
    print("Saved Stage 4 ConvoFusion sanity overfit report to", overfit_out, flush=True)


if __name__ == "__main__":
    main()