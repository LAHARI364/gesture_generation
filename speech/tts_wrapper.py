from typing import Tuple
import numpy as np
from schemas.models import Persona, ReactionCard, ReplyPlan
from utils.timing import log_latency

@log_latency("Step 4: Speech Synthesis")
def synthesize_reply(plan: ReplyPlan, card: ReactionCard, persona: Persona) -> Tuple[np.ndarray, float]:
    duration_s = 1.8
    dummy_audio = np.zeros((int(16000 * duration_s),), dtype=np.float32)
    return dummy_audio, duration_s