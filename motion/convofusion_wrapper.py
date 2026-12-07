from typing import Optional
import numpy as np
from schemas.models import Persona, ReactionCard, SpeakerAnalysis
from utils.timing import log_latency

@log_latency("Step 5: ConvoFusion Motion")
def generate_motion(
    analysis: SpeakerAnalysis,
    card: ReactionCard,
    persona: Persona,
    listener_audio: Optional[np.ndarray] = None,
) -> np.ndarray:
    return np.zeros((75, 56), dtype=np.float32)