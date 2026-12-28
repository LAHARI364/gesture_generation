import csv
import json
import math
from pathlib import Path
from typing import Dict, List

from schemas.constants import BIG_FIVE_ORDER
from schemas.models import Persona

PERSONAS_DIR = Path(__file__).resolve().parent

EVAL_PERSONA_SPECS = [
    {
        "id": "p01_warm_extravert",
        "archetype": "Warm Extravert",
        "order": "OCEAN",
        "big_five": [0.75, 0.65, 0.90, 0.90, 0.25],
        "card": "Enthusiastic, socially expressive, and warm listener who mirrors joy readily and asks engaged follow-up questions.",
        "voice_ref": None,
    },
    {
        "id": "p02_anxious_empath",
        "archetype": "Anxious Empath",
        "order": "OCEAN",
        "big_five": [0.60, 0.70, 0.35, 0.85, 0.90],
        "card": "Highly sensitive, caring, and worry-prone listener who reacts intensely to distress or tension with brief supportive check-ins.",
        "voice_ref": None,
    },
    {
        "id": "p03_calm_skeptic",
        "archetype": "Calm Skeptic",
        "order": "OCEAN",
        "big_five": [0.70, 0.85, 0.40, 0.25, 0.15],
        "card": "Emotionally steady, analytical, and skeptical listener who avoids gushing and responds with measured, probing remarks or silence.",
        "voice_ref": None,
    },
    {
        "id": "p04_stoic_introvert",
        "archetype": "Stoic Introvert",
        "order": "OCEAN",
        "big_five": [0.35, 0.80, 0.15, 0.55, 0.20],
        "card": "Reserved, quiet, and self-contained listener who prefers attentive silence or minimal one-word acknowledgments.",
        "voice_ref": None,
    },
    {
        "id": "p05_blunt_pragmatist",
        "archetype": "Blunt Pragmatist",
        "order": "OCEAN",
        "big_five": [0.30, 0.75, 0.65, 0.15, 0.45],
        "card": "Direct, unsentimental, and low-agreeableness listener who calls out nonsense or sarcasm with terse, blunt replies.",
        "voice_ref": None,
    },
    {
        "id": "p06_curious_explorer",
        "archetype": "Curious Explorer",
        "order": "OCEAN",
        "big_five": [0.95, 0.50, 0.80, 0.70, 0.30],
        "card": "Imaginative, playful, and highly open-minded listener drawn to novelty, humor, and unexpected angles.",
        "voice_ref": None,
    },
    {
        "id": "p07_melancholic_overthinker",
        "archetype": "Melancholic Overthinker",
        "order": "OCEAN",
        "big_five": [0.80, 0.55, 0.25, 0.65, 0.85],
        "card": "Introverted, pensive, and emotionally vulnerable listener who absorbs somber undertones and speaks softly or stays quiet.",
        "voice_ref": None,
    },
    {
        "id": "p08_cheerful_diplomat",
        "archetype": "Cheerful Diplomat",
        "order": "OCEAN",
        "big_five": [0.65, 0.85, 0.85, 0.95, 0.20],
        "card": "Upbeat, conscientious, and harmony-seeking listener who smooths awkward moments with reassuring, polite replies.",
        "voice_ref": None,
    },
]

EVAL_PERSONA_IDS = [p["id"] for p in EVAL_PERSONA_SPECS]


def write_default_persona_files(target_dir: Path = PERSONAS_DIR) -> List[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for spec in EVAL_PERSONA_SPECS:
        out = target_dir / f"{spec['id']}.json"
        if not out.exists():
            out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        written.append(out)
    return written


def load_eval_persona(persona_id: str, target_dir: Path = PERSONAS_DIR) -> Persona:
    write_default_persona_files(target_dir)
    path = target_dir / f"{persona_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Unknown evaluation persona '{persona_id}' in {target_dir}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("order") != "".join(BIG_FIVE_ORDER):
        raise ValueError(f"Persona {persona_id} must use OCEAN order")
    return Persona(
        id=raw["id"],
        big_five=raw["big_five"],
        card=raw.get("card", ""),
        voice_ref=raw.get("voice_ref"),
    )


def load_all_eval_personas(target_dir: Path = PERSONAS_DIR) -> List[Persona]:
    write_default_persona_files(target_dir)
    return [load_eval_persona(pid, target_dir) for pid in EVAL_PERSONA_IDS]


def bind_nearest_seamless_voices(
    version_path: Path,
    out_wav_dir: Path,
    target_dir: Path = PERSONAS_DIR,
) -> Dict[str, str]:
    """Match each of the 8 evaluation personas to the nearest real Seamless participant's OCEAN vector."""
    import librosa
    import numpy as np
    import soundfile as sf

    write_default_persona_files(target_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    paths = json.loads(version_path.read_text(encoding="utf-8"))["paths"]
    source_dir = Path(paths["source"])
    persona_cache = source_dir / "persona"

    real_profiles = []
    for p_file in sorted(persona_cache.glob("V*.json")):
        d = json.loads(p_file.read_text(encoding="utf-8"))
        if d.get("order") == "OCEAN" and isinstance(d.get("vector"), list) and len(d["vector"]) == 5:
            real_profiles.append((p_file.stem, d["vector"]))

    pkey_to_wav: Dict[str, str] = {}
    with (source_dir / "manifest_subset.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            lp = row["listener_pkey"]
            wav_p = row["listener_file"].replace(".npz", ".wav")
            if lp not in pkey_to_wav and Path(wav_p).exists():
                pkey_to_wav[lp] = wav_p

    used_pkeys = set()
    bound: Dict[str, str] = {}
    for spec in EVAL_PERSONA_SPECS:
        target_vec = spec["big_five"]
        candidates = [
            (math.dist(target_vec, vec), pid)
            for pid, vec in real_profiles
            if pid in pkey_to_wav and pid not in used_pkeys
        ]
        candidates.sort(key=lambda x: x[0])
        if not candidates:
            continue
        _, best_pid = candidates[0]
        used_pkeys.add(best_pid)

        ref_wav = out_wav_dir / f"{spec['id']}_{best_pid}.wav"
        if not ref_wav.exists():
            y, _ = librosa.load(pkey_to_wav[best_pid], sr=16000, duration=6.0)
            if np.max(np.abs(y)) < 1e-4:
                y, _ = librosa.load(pkey_to_wav[best_pid], sr=16000, offset=10.0, duration=6.0)
            sf.write(ref_wav, y, 16000)

        p_json_path = target_dir / f"{spec['id']}.json"
        raw = json.loads(p_json_path.read_text(encoding="utf-8"))
        raw["voice_ref"] = str(ref_wav)
        raw["matched_seamless_pkey"] = best_pid
        p_json_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        bound[spec["id"]] = str(ref_wav)
    return bound


if __name__ == "__main__":
    files = write_default_persona_files()
    print(f"Wrote {len(files)} evaluation personas to {PERSONAS_DIR}")