import yaml
from schemas.constants import ReplyMode
from schemas.models import Persona
from understand.engine import analyze_speaker
from agent.reaction_agent import generate_reaction_card
from planner.reply_planner import plan_reply
from speech.tts_wrapper import synthesize_reply
from motion.convofusion_wrapper import generate_motion
from render.renderer import render_video


def run_pipeline(speaker_clip_path: str, face_image_path: str, persona: Persona) -> str:
    with open("configs/config.yaml", "r") as f:
        _config = yaml.safe_load(f)

    analysis = analyze_speaker(speaker_clip_path)
    card = generate_reaction_card(analysis, persona)
    plan = plan_reply(analysis, card, persona)

    if plan.mode != ReplyMode.SILENT:
        listener_audio, _duration_s = synthesize_reply(plan, card, persona)
    else:
        listener_audio = None

    motion_tensor = generate_motion(analysis, card, plan, persona, listener_audio_wav=listener_audio)
    output_video = render_video(face_image_path, motion_tensor, listener_audio)
    return output_video


if __name__ == "__main__":
    demo_persona = Persona(
        id="p_demo_01",
        big_five=[0.6, 0.7, 0.2, 0.5, 0.3],
        card="reserved, dry humor, warm with friends",
    )
    out = run_pipeline("data/dummy_speaker.wav", "data/dummy_face.png", demo_persona)
    print(f"Dry run succeeded! Output: {out}")