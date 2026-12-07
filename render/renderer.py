from typing import Optional
import numpy as np
from utils.timing import log_latency

@log_latency("Step 6: Render Video")
def render_video(
    face_image_path: str,
    motion_tensor: np.ndarray,
    listener_audio: Optional[np.ndarray] = None,
) -> str:
    return "outputs/dummy_reaction.mp4"