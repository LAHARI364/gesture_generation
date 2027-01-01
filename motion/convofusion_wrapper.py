import os
from typing import Optional
import numpy as np

from motion.persona_convofusion import PersonaAudioConditionedConvoFusion, encode_reaction_vector
from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan, SpeakerAnalysis
from utils.timing import log_latency

_STAGE4_MODEL_CACHE = {}


def load_persona_convofusion(ckpt_path: Optional[str] = None, device: str = "cpu") -> PersonaAudioConditionedConvoFusion:
    key = (ckpt_path or "untrained", device)
    if key not in _STAGE4_MODEL_CACHE:
        import torch

        model = PersonaAudioConditionedConvoFusion().to(device).eval()
        if ckpt_path:
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            state = torch.load(ckpt_path, map_location=device)
            if "model_state" in state:
                state = state["model_state"]
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"[load_persona_convofusion] {ckpt_path} | missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        _STAGE4_MODEL_CACHE[key] = model
    return _STAGE4_MODEL_CACHE[key]


@log_latency("Step 5: Motion Generation")
def generate_motion(
    analysis: SpeakerAnalysis,
    card: Optional[ReactionCard],
    plan: ReplyPlan,
    persona: Persona,
    listener_audio_wav: Optional[np.ndarray] = None,
    listener_wavlm: Optional[np.ndarray] = None,
    speaker_motion: Optional[np.ndarray] = None,
    ckpt_path: Optional[str] = None,
    w_audio: float = 1.5,
    w_persona: float = 1.5,
    w_reaction: float = 1.0,
    use_model: bool = False,
) -> np.ndarray:
    """
    Generate [100, 189] 3D SMPL-H listener motion (25 FPS) conditioned on speaker cues,
    16 kHz listener TTS/real WavLM features, Big Five OCEAN persona, and ReactionCard.
    """
    if not use_model and ckpt_path is None:
        return np.zeros((100, 189), dtype=np.float32)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_persona_convofusion(ckpt_path=ckpt_path, device=device)

    spk_m = (
        np.zeros((100, 189), dtype=np.float32)
        if speaker_motion is None
        else np.asarray(speaker_motion, dtype=np.float32)[:100]
    )
    if spk_m.shape[0] < 100:
        spk_m = np.pad(spk_m, ((0, 100 - spk_m.shape[0]), (0, 0)))
    if spk_m.shape != (100, 189):
        raise ValueError(f"Expected speaker_motion shape (100, 189), got {spk_m.shape}")

    if analysis.wavlm_features is not None:
        spk_w = np.asarray(analysis.wavlm_features, dtype=np.float32)
    else:
        spk_w = np.zeros((199, 768), dtype=np.float32)
    if spk_w.ndim != 2 or spk_w.shape[1] != 768:
        raise ValueError(f"Expected speaker wavlm shape (T, 768), got {spk_w.shape}")

    # SILENT mode enforces the null listener-audio stream so the mouth stays closed
    lsn_w_tensor = None
    effective_w_audio = w_audio
    if plan.mode == ReplyMode.SILENT:
        effective_w_audio = 0.0
    elif listener_wavlm is not None:
        lsn_w_np = np.asarray(listener_wavlm, dtype=np.float32)
        if lsn_w_np.ndim != 2 or lsn_w_np.shape[1] != 768:
            raise ValueError(f"Expected listener_wavlm shape (T, 768), got {lsn_w_np.shape}")
        lsn_w_tensor = torch.from_numpy(lsn_w_np[None]).to(device)
    elif listener_audio_wav is not None:
        wav_np = np.asarray(listener_audio_wav, dtype=np.float32).reshape(-1)
        if wav_np.shape[0] != 64000:
            raise ValueError(f"Expected 16 kHz 4.0s listener_audio_wav (64000,), got {wav_np.shape}")
        if np.any(wav_np):
            from speech.tts_wrapper import extract_wavlm_16k

            lsn_w_np = extract_wavlm_16k(wav_np)
            lsn_w_tensor = torch.from_numpy(lsn_w_np[None]).to(device)
        else:
            effective_w_audio = 0.0
    else:
        effective_w_audio = 0.0

    p_tensor = torch.tensor([persona.big_five], dtype=torch.float32, device=device)
    r_tensor = (
        encode_reaction_vector(card.category, card.intensity, device=device).unsqueeze(0)
        if card is not None
        else None
    )
    pred = model.sample_motion(
        spk_motion=torch.from_numpy(spk_m[None]).to(device),
        spk_wavlm=torch.from_numpy(spk_w[None]).to(device),
        lsn_wavlm=lsn_w_tensor,
        persona_ocean=p_tensor,
        reaction_vec=r_tensor,
        w_audio=effective_w_audio,
        w_persona=w_persona,
        w_reaction=w_reaction,
    )
    out = pred[0].detach().cpu().numpy().astype(np.float32)
    if out.shape != (100, 189):
        raise ValueError(f"Expected output motion shape (100, 189), got {out.shape}")
    return out