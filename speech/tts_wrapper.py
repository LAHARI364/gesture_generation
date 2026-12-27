import os
from typing import Tuple
import numpy as np
from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan
from utils.timing import log_latency

_XTTS = None


def _get_xtts():
    global _XTTS
    if _XTTS is None:
        from TTS.api import TTS

        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        _XTTS = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    return _XTTS


@log_latency("Step 4: Speech Synthesis")
def synthesize_reply(
    plan: ReplyPlan,
    card: ReactionCard,
    persona: Persona,
    use_tts: bool = False,
) -> Tuple[np.ndarray, float]:
    if plan.mode == ReplyMode.SILENT:
        return np.zeros((16000 * 4,), dtype=np.float32), 4.0
    if not use_tts or not persona.voice_ref or not os.path.exists(persona.voice_ref):
        duration_s = 1.8
        return np.zeros((int(16000 * duration_s),), dtype=np.float32), duration_s

    import librosa

    tts = _get_xtts()
    wav_list = tts.tts(text=plan.text, speaker_wav=persona.voice_ref, language="en")
    wav_24k = np.asarray(wav_list, dtype=np.float32)
    sr_in = getattr(tts.synthesizer, "output_sample_rate", 24000)
    wav_16k = librosa.resample(wav_24k, orig_sr=sr_in, target_sr=16000).astype(np.float32)
    return wav_16k, float(len(wav_16k) / 16000.0)