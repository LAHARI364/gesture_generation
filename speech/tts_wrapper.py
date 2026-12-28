import os
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan
from utils.timing import log_latency

_XTTS_MODEL = None
_WAVLM_BUNDLE = None

CATEGORY_SPEED_SCALE = {
    "neutral": 1.00,
    "happy": 1.06,
    "sad": 0.90,
    "surprised": 1.08,
    "angry": 1.07,
    "fearful": 1.05,
    "disgusted": 0.95,
    "concern": 0.94,
    "amusement": 1.06,
    "empathy": 0.93,
}


def _get_xtts():
    global _XTTS_MODEL
    if _XTTS_MODEL is None:
        import torch
        from TTS.api import TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _XTTS_MODEL = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _XTTS_MODEL


def _find_wavlm_snapshot(model_id: str = "microsoft/wavlm-base-plus") -> str:
    slug = "models--" + model_id.replace("/", "--")
    roots = [
        Path("/scratch/scratch26/24ec10047/gesture_project/models/hf/hub"),
        Path("/scratch/scratch26/24ec10047/gesture_project/models/hf"),
        Path("/scratch/scratch26/24na10055/gesture_project/models/hf/hub"),
        Path("/scratch/scratch26/24na10055/gesture_project/models/hf"),
        Path("/scratch/scratch26/24na10055/.cache/huggingface/hub"),
        Path.home() / ".cache/huggingface/hub",
    ]
    for r in roots:
        snap_root = r / slug / "snapshots"
        if snap_root.exists():
            snaps = sorted(snap_root.iterdir())
            if snaps:
                return str(snaps[-1])
    return model_id


def _get_wavlm(model_id: str = "microsoft/wavlm-base-plus"):
    global _WAVLM_BUNDLE
    if _WAVLM_BUNDLE is None:
        import torch
        from transformers import AutoFeatureExtractor, WavLMModel

        src_path = _find_wavlm_snapshot(model_id)
        try:
            mod = WavLMModel.from_pretrained(src_path, local_files_only=True).eval()
            if torch.cuda.is_available():
                mod = mod.cuda()
            try:
                fe = AutoFeatureExtractor.from_pretrained(src_path, local_files_only=True)
            except Exception:
                fe = None
            _WAVLM_BUNDLE = (fe, mod)
        except Exception as exc:
            print(f"Warning: WavLM weights unavailable offline ({exc}); using spectral fallback.", flush=True)
            _WAVLM_BUNDLE = ("fallback", None)
    return _WAVLM_BUNDLE


def _synthesize_surrogate_speech(text: str, sr: int = 16000, max_dur_s: float = 2.5) -> np.ndarray:
    """Deterministic formant-modulated harmonic surrogate for offline CPU contract tests."""
    words = [w for w in text.strip().split() if w]
    if not words:
        return np.zeros(0, dtype=np.float32)
    dur_s = min(max_dur_s, max(0.28, 0.24 * len(words)))
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    f0 = 155.0 + 18.0 * np.sin(2.0 * np.pi * 1.8 * t)
    carrier = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )
    syllable_env = 0.5 * (1.0 - np.cos(2.0 * np.pi * min(len(words) / dur_s, 5.0) * t))
    fade = np.minimum(1.0, np.minimum(t / 0.03, (dur_s - t) / 0.03))
    wav = (0.22 * carrier * syllable_env * np.maximum(fade, 0.0)).astype(np.float32)
    return wav


def align_speech_to_window(
    speech_wav: np.ndarray,
    mode: ReplyMode,
    sr: int = 16000,
    window_s: float = 4.0,
    onset_delay_s: float = 0.35,
) -> Tuple[np.ndarray, float]:
    """Place spoken waveform into a fixed [0, window_s] 16kHz mono buffer with realistic onset delay."""
    total_samples = int(round(window_s * sr))
    out = np.zeros(total_samples, dtype=np.float32)

    if mode == ReplyMode.SILENT or speech_wav.size == 0:
        return out, 0.0

    # Trim leading/trailing near-silence so onset timing is exact
    peak = float(np.max(np.abs(speech_wav)))
    if peak < 1e-6:
        return out, 0.0
    active_idx = np.where(np.abs(speech_wav) > 0.02 * peak)[0]
    if active_idx.size > 0:
        speech_wav = speech_wav[active_idx[0] : active_idx[-1] + 1]

    # Backchannels must remain strictly under 1.0s
    max_speech_s = 0.92 if mode == ReplyMode.BACKCHANNEL else max(0.5, window_s - onset_delay_s - 0.10)
    max_speech_samples = int(round(max_speech_s * sr))
    if speech_wav.shape[0] > max_speech_samples:
        speech_wav = speech_wav[:max_speech_samples]
        fade_n = min(int(0.02 * sr), speech_wav.shape[0])
        if fade_n > 0:
            speech_wav[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # Peak-normalize to -1 dBFS (~0.89) to match Seamless Interaction vocal levels
    speech_wav = (speech_wav / max(float(np.max(np.abs(speech_wav))), 1e-6) * 0.89).astype(np.float32)

    onset_samples = min(int(round(max(0.0, onset_delay_s) * sr)), max(0, total_samples - speech_wav.shape[0]))
    end_samples = min(total_samples, onset_samples + speech_wav.shape[0])
    placed = speech_wav[: end_samples - onset_samples]
    out[onset_samples:end_samples] = placed
    active_dur_s = round(float(placed.shape[0]) / float(sr), 4)
    return out, active_dur_s


@log_latency("Step 4: Speech Synthesis")
def synthesize_reply(
    plan: ReplyPlan,
    card: ReactionCard,
    persona: Persona,
    use_tts: bool = False,
    window_s: float = 4.0,
    onset_delay_s: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Synthesize persona-consistent listener speech aligned inside a 16kHz mono window."""
    sr = 16000
    if plan.mode == ReplyMode.SILENT or not plan.text.strip():
        return np.zeros(int(round(window_s * sr)), dtype=np.float32), 0.0

    # Extraverted listeners respond slightly faster; backchannels trigger faster than full replies
    E = float(persona.big_five[2]) if len(persona.big_five) >= 3 else 0.5
    if onset_delay_s is None:
        base_delay = 0.22 if plan.mode == ReplyMode.BACKCHANNEL else 0.38
        onset_delay_s = max(0.12, base_delay - 0.08 * (E - 0.5))

    if not use_tts:
        max_dur = 0.85 if plan.mode == ReplyMode.BACKCHANNEL else 2.6
        raw_wav = _synthesize_surrogate_speech(plan.text, sr=sr, max_dur_s=max_dur)
        return align_speech_to_window(raw_wav, plan.mode, sr=sr, window_s=window_s, onset_delay_s=onset_delay_s)

    import librosa
    import soundfile as sf

    tts = _get_xtts()
    speed = CATEGORY_SPEED_SCALE.get(card.category, 1.0) * (0.96 + 0.08 * card.intensity)
    speaker_wav = persona.voice_ref if (persona.voice_ref and os.path.exists(persona.voice_ref)) else None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        if speaker_wav is not None:
            tts.tts_to_file(
                text=plan.text.strip(),
                speaker_wav=speaker_wav,
                language="en",
                speed=float(np.clip(speed, 0.82, 1.22)),
                file_path=tmp_path,
            )
        else:
            tts.tts_to_file(
                text=plan.text.strip(),
                speaker="Claribel Dervla",
                language="en",
                speed=float(np.clip(speed, 0.82, 1.22)),
                file_path=tmp_path,
            )
        raw_wav, _ = librosa.load(tmp_path, sr=sr, mono=True)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return align_speech_to_window(
        raw_wav.astype(np.float32),
        plan.mode,
        sr=sr,
        window_s=window_s,
        onset_delay_s=onset_delay_s,
    )


def extract_wavlm_16k(wav_16k: np.ndarray) -> np.ndarray:
    """Extract [199, 768] WavLM-base-plus features matching the Track A M3 feature contract."""
    import torch

    fe, mod = _get_wavlm()
    target_len = 64000
    wav = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if wav.shape[0] < target_len:
        wav = np.pad(wav, (0, target_len - wav.shape[0]))
    else:
        wav = wav[:target_len]

    if fe == "fallback":
        import librosa
        mel = librosa.feature.melspectrogram(y=wav, sr=16000, n_mels=64, hop_length=320, win_length=640).T[:199]
        if mel.shape[0] < 199:
            mel = np.pad(mel, ((0, 199 - mel.shape[0]), (0, 0)))
        log_mel = np.log1p(mel).astype(np.float32)
        rng = np.random.default_rng(0)
        proj = rng.standard_normal((64, 768), dtype=np.float32) / np.sqrt(64.0)
        return (log_mel @ proj).astype(np.float32)

    if fe is not None:
        inputs = fe(wav, sampling_rate=16000, return_tensors="pt")
    else:
        norm_wav = (wav - float(np.mean(wav))) / float(np.sqrt(np.var(wav) + 1e-7))
        inputs = {"input_values": torch.from_numpy(norm_wav[None]).float()}
    device = next(mod.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        feats = mod(**inputs).last_hidden_state[0].detach().cpu().numpy().astype(np.float32)
    return feats


def compare_wavlm_real_vs_synth(real_wavlm: np.ndarray, synth_wavlm: np.ndarray) -> Dict[str, float]:
    """Measure embedding alignment between cached Seamless listener WavLM and TTS WavLM."""
    r = np.asarray(real_wavlm, dtype=np.float32)
    s = np.asarray(synth_wavlm, dtype=np.float32)
    t = min(r.shape[0], s.shape[0])
    r, s = r[:t], s[:t]

    r_norm = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-8)
    s_norm = s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-8)
    frame_cos = float(np.mean(np.sum(r_norm * s_norm, axis=-1)))

    r_pool = r.mean(axis=0)
    s_pool = s.mean(axis=0)
    pooled_cos = float(
        np.dot(r_pool, s_pool) / max(float(np.linalg.norm(r_pool) * np.linalg.norm(s_pool)), 1e-8)
    )
    l2_dist = float(np.mean(np.linalg.norm(r - s, axis=-1)))
    return {
        "frame_cosine_sim": round(frame_cos, 4),
        "pooled_cosine_sim": round(pooled_cos, 4),
        "mean_frame_l2": round(l2_dist, 4),
    }