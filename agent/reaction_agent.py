import json
import re
from schemas.constants import REACTION_CATEGORIES
from schemas.models import Persona, ReactionCard, SpeakerAnalysis
from utils.timing import log_latency

_LLM_CACHE = {}


def _load_qwen(model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    if model_id not in _LLM_CACHE:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        mod = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto").eval()
        _LLM_CACHE[model_id] = (tok, mod)
    return _LLM_CACHE[model_id]


@log_latency("Step 2: Reaction Agent")
def generate_reaction_card(
    analysis: SpeakerAnalysis,
    persona: Persona,
    use_llm: bool = False,
) -> ReactionCard:
    if not use_llm:
        return ReactionCard(category="happy", intensity=0.8, secondary="amusement")

    import torch

    tok, mod = _load_qwen()
    prompt = (
        f"You are simulating a listener's internal emotional reaction.\n"
        f"Listener Big Five [O,C,E,A,N]: {persona.big_five}. Persona: {persona.card}\n"
        f"Speaker transcript: {analysis.transcript!r}\n"
        f"Text emotion: {analysis.text_emotion}\n"
        f"Audio emotion: {analysis.audio_emotion}\n"
        f"Allowed categories: {list(REACTION_CATEGORIES)}.\n"
        f'Return ONLY valid JSON: {{"category": "<one allowed>", "intensity": <0.0 to 1.0>, "secondary": <allowed or null>}}'
    )
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(mod.device)
    with torch.no_grad():
        out = mod.generate(**inputs, max_new_tokens=80, do_sample=False)
    reply = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    m = re.search(r"\{.*?\}", reply, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            cat = data.get("category", "neutral")
            if cat not in REACTION_CATEGORIES:
                cat = "neutral"
            sec = data.get("secondary")
            if sec not in REACTION_CATEGORIES:
                sec = None
            intensity = max(0.0, min(1.0, float(data.get("intensity", 0.5))))
            return ReactionCard(category=cat, intensity=intensity, secondary=sec)
        except Exception:
            pass
    return ReactionCard(category="neutral", intensity=0.4, secondary=None)