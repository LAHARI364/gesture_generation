import numpy as np
from schemas.models import SpeakerAnalysis
from utils.timing import log_latency

@log_latency("Step 1: Understand Speaker")
def analyze_speaker(audio_path: str) -> SpeakerAnalysis:
    return SpeakerAnalysis(
        transcript="I finally got the job offer today!",
        wavlm_features=np.zeros((150, 768), dtype=np.float32),
        text_emotion={"happy": 0.9, "neutral": 0.1},
        audio_emotion={"happy": 0.85, "neutral": 0.15},
    )