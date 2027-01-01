import json
import re
from typing import Any, Callable, Dict, Optional, Tuple

from schemas.constants import REACTION_CATEGORIES
from schemas.models import Persona, ReactionCard, SpeakerAnalysis
from utils.timing import log_latency

_LLM_CACHE: Dict[str, Tuple[Any, Any]] = {}
MAX_TOOL_CALLS = 5

POSITIVE_WORDS = {
    "great", "amazing", "awesome", "excited", "congrats", "wonderful", "love",
    "happy", "promoted", "won", "fantastic", "brilliant", "hilarious", "funny",
}
NEGATIVE_WORDS = {
    "sad", "awful", "terrible", "fired", "sick", "died", "lost", "failed",
    "worried", "anxious", "hurt", "broken", "hate", "angry", "stressed", "scared",
}
SARCASM_MARKERS = {
    "yeah right", "oh great", "just great", "sure thing", "totally fine",
    "what a surprise", "love that for me", "so thrilled",
}


def _load_qwen(model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    if model_id not in _LLM_CACHE:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        if torch.cuda.is_available():
            mod = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
        else:
            torch.set_num_threads(8)
            mod = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
            try:
                mod = torch.ao.quantization.quantize_dynamic(mod, {torch.nn.Linear}, dtype=torch.qint8)
            except Exception:
                pass
        _LLM_CACHE[model_id] = (tok, mod)
    return _LLM_CACHE[model_id]


def _top_emotion(scores: Dict[str, float]) -> Tuple[str, float]:
    if not scores:
        return ("unknown", 0.0)
    k = max(scores, key=lambda x: scores[x])
    return (k, float(scores[k]))


def tool_get_transcript_cues(analysis: SpeakerAnalysis, _persona: Persona) -> Dict[str, Any]:
    text = (analysis.transcript or "").strip()
    lower = text.lower()
    words = re.findall(r"[a-z']+", lower)
    return {
        "word_count": len(words),
        "is_question": "?" in text,
        "has_exclamation": "!" in text,
        "positive_hits": sorted(w for w in words if w in POSITIVE_WORDS),
        "negative_hits": sorted(w for w in words if w in NEGATIVE_WORDS),
    }


def tool_get_text_emotion_summary(analysis: SpeakerAnalysis, _persona: Persona) -> Dict[str, Any]:
    top_lbl, top_val = _top_emotion(analysis.text_emotion)
    return {"available": bool(analysis.text_emotion), "top_label": top_lbl, "top_score": round(top_val, 3)}


def tool_get_audio_emotion_summary(analysis: SpeakerAnalysis, _persona: Persona) -> Dict[str, Any]:
    top_lbl, top_val = _top_emotion(analysis.audio_emotion)
    return {"available": bool(analysis.audio_emotion), "top_label": top_lbl, "top_score": round(top_val, 3)}


def tool_check_affective_incongruence(analysis: SpeakerAnalysis, _persona: Persona) -> Dict[str, Any]:
    lower = (analysis.transcript or "").lower()
    t_lbl, _ = _top_emotion(analysis.text_emotion)
    a_lbl, a_val = _top_emotion(analysis.audio_emotion)
    phrase_sarcasm = any(m in lower for m in SARCASM_MARKERS)
    tokens = set(re.findall(r"[a-z']+", lower))
    pos_text = t_lbl in {"joy", "surprise"} or bool(tokens & POSITIVE_WORDS)
    neg_text = t_lbl in {"sadness", "anger", "fear", "disgust"} or bool(tokens & NEGATIVE_WORDS)
    neg_or_flat_audio = a_lbl in {"ang", "sad", "neu"} and a_val >= 0.45
    incongruent = phrase_sarcasm or (pos_text and neg_or_flat_audio) or (neg_text and a_lbl == "neu" and a_val >= 0.65)
    reason = "none"
    if phrase_sarcasm or (pos_text and neg_or_flat_audio):
        reason = "possible_sarcasm_or_bitter_irony"
    elif neg_text and a_lbl == "neu":
        reason = "flat_delivery_of_bad_news"
    return {"incongruent": incongruent, "reason": reason, "text_top": t_lbl, "audio_top": a_lbl}


def tool_get_persona_trait_guidance(_analysis: SpeakerAnalysis, persona: Persona) -> Dict[str, Any]:
    O, C, E, A, N = persona.big_five
    rules = []
    if N >= 0.70:
        rules.append("High Neuroticism (N>=0.70): amplify intensity (+0.15 to +0.25); prefer 'concern', 'fearful', or 'sad' on negative/ambiguous cues.")
    elif N <= 0.30:
        rules.append("Low Neuroticism (N<=0.30): keep intensity calm and bounded (<=0.60); avoid alarmist categories.")
    if A >= 0.75:
        rules.append("High Agreeableness (A>=0.75): prefer 'empathy', 'happy', or 'amusement'; avoid 'angry' or 'disgusted'.")
    elif A <= 0.30:
        rules.append("Low Agreeableness (A<=0.30): skeptical/blunt stance; prefer 'neutral', 'disgusted', or 'angry' on incongruence/complaints.")
    if E >= 0.75:
        rules.append("High Extraversion (E>=0.75): higher expressive intensity (+0.10).")
    elif E <= 0.30:
        rules.append("Low Extraversion (E<=0.30): restrained expressive intensity (-0.15); lean toward 'neutral' on mundane topics.")
    if O >= 0.80:
        rules.append("High Openness (O>=0.80): receptive to 'surprised' and 'amusement' on novel ideas.")
    return {"OCEAN": persona.big_five, "rules": rules}


AGENT_TOOLS: Dict[str, Callable[[SpeakerAnalysis, Persona], Dict[str, Any]]] = {
    "get_transcript_cues": tool_get_transcript_cues,
    "get_text_emotion_summary": tool_get_text_emotion_summary,
    "get_audio_emotion_summary": tool_get_audio_emotion_summary,
    "check_affective_incongruence": tool_check_affective_incongruence,
    "get_persona_trait_guidance": tool_get_persona_trait_guidance,
}


def run_bounded_tool_bundle(
    analysis: SpeakerAnalysis,
    persona: Persona,
    max_calls: int = MAX_TOOL_CALLS,
) -> Dict[str, Any]:
    """Execute up to `max_calls` (capped at 5) deterministic diagnostic tools before LLM synthesis."""
    cap = min(max_calls, MAX_TOOL_CALLS)
    results: Dict[str, Any] = {}
    for idx, (name, fn) in enumerate(AGENT_TOOLS.items()):
        if idx >= cap:
            break
        results[name] = fn(analysis, persona)
    return results


def _calibrate_card_with_traits(
    raw_cat: str,
    raw_intensity: float,
    raw_sec: Optional[str],
    persona: Persona,
    tool_ctx: Dict[str, Any],
) -> ReactionCard:
    """Enforce frozen category set, [0, 1] bounds, and Big Five trait consistency."""
    O, C, E, A, N = persona.big_five
    cat = raw_cat if raw_cat in REACTION_CATEGORIES else "neutral"
    sec = raw_sec if (raw_sec in REACTION_CATEGORIES and raw_sec != cat) else None
    intensity = max(0.0, min(1.0, float(raw_intensity)))

    incong = tool_ctx["check_affective_incongruence"]
    cues = tool_ctx["get_transcript_cues"]

    if incong["incongruent"]:
        if A <= 0.30:
            cat = "disgusted" if incong["reason"] == "possible_sarcasm_or_bitter_irony" else "neutral"
            sec = "neutral" if cat != "neutral" else None
        elif N >= 0.70:
            cat = "concern"
            sec = "sad"
        elif A >= 0.75:
            cat = "empathy"
            sec = "concern"
        else:
            cat = "neutral"
    elif cues["negative_hits"] and not cues["positive_hits"]:
        if N >= 0.70 and cat in {"neutral", "happy", "amusement"}:
            cat = "concern"
        elif A >= 0.75 and cat in {"neutral", "angry", "disgusted"}:
            cat = "empathy"
        elif A <= 0.30 and E <= 0.45 and cat in {"empathy", "concern"}:
            cat = "neutral"
    elif cues["positive_hits"] and not cues["negative_hits"]:
        if E >= 0.75 and A >= 0.70 and cat == "neutral":
            cat = "happy"
        elif O >= 0.85 and cues["has_exclamation"] and cat == "neutral":
            cat = "surprised"
        elif E <= 0.25 and A <= 0.60 and cat == "happy":
            cat = "neutral"

    intensity += 0.18 * (N - 0.5) + 0.14 * (E - 0.5)
    if cat == "neutral" and E < 0.75:
        intensity = min(intensity, 0.45)
    intensity = round(max(0.05, min(0.98, intensity)), 3)
    return ReactionCard(category=cat, intensity=intensity, secondary=sec)


@log_latency("Step 2: Reaction Agent")
def generate_reaction_card(
    analysis: SpeakerAnalysis,
    persona: Persona,
    use_llm: bool = False,
) -> ReactionCard:
    tool_ctx = run_bounded_tool_bundle(analysis, persona, max_calls=MAX_TOOL_CALLS)
    if not use_llm:
        return _calibrate_card_with_traits("happy", 0.75, "amusement", persona, tool_ctx)

    import torch

    tok, mod = _load_qwen()
    O, C, E, A, N = persona.big_five
    system_prompt = (
        "You are a persona-conditioned conversational listener reaction engine.\n"
        f"Listener Big Five [O, C, E, A, N]: [{O:.2f}, {C:.2f}, {E:.2f}, {A:.2f}, {N:.2f}].\n"
        f"Persona description: {persona.card}\n"
        "Trait rules:\n"
        "- High Neuroticism (N>=0.7) increases intensity and favors 'concern', 'sad', or 'fearful' on distress/sarcasm.\n"
        "- High Agreeableness (A>=0.75) favors 'empathy', 'happy', or 'amusement'.\n"
        "- Low Agreeableness (A<=0.3) favors skeptical 'neutral', 'disgusted', or 'angry'.\n"
        "- Low Extraversion (E<=0.3) lowers intensity and favors 'neutral'.\n"
        f"Allowed categories ONLY: {list(REACTION_CATEGORIES)}.\n"
        'Output ONLY strict JSON: {"category": "<allowed>", "intensity": <0.0-1.0>, "secondary": <allowed or null>}'
    )
    user_prompt = (
        f"Speaker transcript: {analysis.transcript!r}\n"
        f"Tool diagnostics (5/{MAX_TOOL_CALLS} calls): {json.dumps(tool_ctx)}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(mod.device)
    with torch.no_grad():
        out = mod.generate(**inputs, max_new_tokens=72, do_sample=False)
    reply = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    raw_cat, raw_int, raw_sec = "neutral", 0.45, None
    m = re.search(r"\{.*?\}", reply, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            raw_cat = str(data.get("category", "neutral")).lower().strip()
            raw_int = float(data.get("intensity", 0.45))
            sec_val = data.get("secondary")
            raw_sec = str(sec_val).lower().strip() if sec_val not in (None, "null", "None", "") else None
        except Exception:
            pass

    return _calibrate_card_with_traits(raw_cat, raw_int, raw_sec, persona, tool_ctx)