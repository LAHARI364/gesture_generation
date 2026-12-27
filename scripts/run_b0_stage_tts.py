import json
import os
import sys
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from agent.reaction_agent import generate_reaction_card
from planner.reply_planner import plan_reply
from schemas.constants import ReplyMode
from schemas.models import Persona, SpeakerAnalysis
from speech.tts_wrapper import synthesize_reply
from utils.transcript import parse, window as transcript_window

M3_LABELS = {
    "text_emotion": ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
    "audio_emotion": ["neu", "hap", "ang", "sad"],
}


def read_m3_scores(m3_root: Path, stem: str, t0: float, kind: str) -> dict:
    p = m3_root / kind / f"{stem}.npz"
    if not p.exists():
        return {}
    key = f"{t0:.2f}"
    with np.load(p, allow_pickle=False) as z:
        if key not in z:
            return {}
        arr = z[key].astype(float)
    if not np.any(arr):
        return {}
    return {k: round(float(v), 4) for k, v in zip(M3_LABELS[kind], arr)}


def safe_speaker_text(json_path: str, t0: float, t1: float) -> str:
    if not os.path.exists(json_path):
        return "okay"
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    try:
        txt = transcript_window(parse(meta), t0, t1)["text"].strip()
        if txt:
            return txt
    except Exception:
        pass
    return "okay"


def main():
    version_path = Path("/scratch/scratch26/24na10055/gesture_project/storage/cache/VERSION.txt")
    paths = json.loads(version_path.read_text())["paths"]
    m3_root = Path(paths["features"])
    persona_dir = Path(paths["source"]) / "persona"

    clips = json.loads((REPO_DIR / "evaluation" / "phase0_eval_clips.json").read_text(encoding="utf-8"))
    out_base = Path("/scratch/scratch26/24ec10047/gesture_project/storage/outputs/baseline_b0")
    ref_dir = out_base / "tts_refs"
    wav_dir = out_base / "tts_audio"
    plan_dir = out_base / "plans"
    for d in (ref_dir, wav_dir, plan_dir):
        d.mkdir(parents=True, exist_ok=True)

    for idx, c in enumerate(clips):
        sp_npz, li_npz = c["speaker_file"], c["listener_file"]
        t0, t1 = float(c["t0"]), float(c["t1"])
        sp_stem = Path(sp_npz).stem
        clip_tag = f"clip_{idx:02d}_{c['interaction']}_{c.get('listener_mode', 'UNK')}"

        # Build 6-second voice reference slice for XTTS-v2
        ref_wav_path = ref_dir / f"{c['listener_pkey']}.wav"
        if not ref_wav_path.exists():
            ref_src = li_npz.replace(".npz", ".wav")
            y_ref, _ = librosa.load(ref_src, sr=16000, offset=t0, duration=6.0)
            if np.max(np.abs(y_ref)) < 1e-4:
                y_ref, _ = librosa.load(ref_src, sr=16000, duration=6.0)
            sf.write(ref_wav_path, y_ref, 16000)

        p_json = json.loads((persona_dir / f"{c['listener_pkey']}.json").read_text(encoding="utf-8"))
        persona = Persona(
            id=c["listener_pkey"],
            big_five=p_json.get("big_five", [0.5] * 5),
            card=p_json.get("card", ""),
            voice_ref=str(ref_wav_path),
        )
        analysis = SpeakerAnalysis(
            transcript=safe_speaker_text(sp_npz.replace(".npz", ".json"), t0, t1),
            text_emotion=read_m3_scores(m3_root, sp_stem, t0, "text_emotion"),
            audio_emotion=read_m3_scores(m3_root, sp_stem, t0, "audio_emotion"),
        )

        card = generate_reaction_card(analysis, persona, use_llm=True)
        plan = plan_reply(analysis, card, persona, use_llm=True)
        wav, dur_s = synthesize_reply(plan, card, persona, use_tts=True)

        # Ensure >= 1.6s audio so SyncNet vshift=15 has enough frames on spoken turns
        if plan.mode != ReplyMode.SILENT and len(wav) < int(1.6 * 16000):
            wav = np.pad(wav, (0, int(1.6 * 16000) - len(wav)))

        wav_out = wav_dir / f"{clip_tag}.wav"
        sf.write(wav_out, wav, 16000)
        plan_record = {
            "clip_tag": clip_tag,
            "speaker_text": analysis.transcript,
            "reaction_card": card.model_dump(),
            "reply_plan": {"mode": plan.mode.value, "text": plan.text},
            "tts_audio_path": str(wav_out),
            "duration_s": round(float(len(wav) / 16000.0), 3),
        }
        (plan_dir / f"{clip_tag}.json").write_text(json.dumps(plan_record, indent=2), encoding="utf-8")
        print(f"[{idx + 1}/{len(clips)}] {clip_tag} -> {plan.mode.value}: {plan.text!r} ({dur_s:.2f}s)", flush=True)


if __name__ == "__main__":
    main()