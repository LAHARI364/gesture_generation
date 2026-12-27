import json
import re
from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan, SpeakerAnalysis
from utils.timing import log_latency
from agent.reaction_agent import _load_qwen


@log_latency("Step 3: Reply Planner")
def plan_reply(
    analysis: SpeakerAnalysis,
    card: ReactionCard,
    persona: Persona,
    use_llm: bool = False,
) -> ReplyPlan:
    if not use_llm:
        return ReplyPlan(mode=ReplyMode.REPLY, text="That is amazing news, congrats!")

    import torch

    tok, mod = _load_qwen()
    prompt = (
        f"Decide the listener's short verbal turn.\n"
        f"Listener Big Five [O,C,E,A,N]: {persona.big_five}. Persona: {persona.card}\n"
        f"Speaker said: {analysis.transcript!r}\n"
        f"Listener reaction: {card.category} (intensity={card.intensity:.2f})\n"
        f"Rules: mode must be REPLY, BACKCHANNEL (1-2 words like 'Oh wow' or 'Mm-hmm'), or SILENT (text must be empty ''). "
        f"For REPLY or BACKCHANNEL, text must be <= 8 words.\n"
        f'Return ONLY JSON: {{"mode": "REPLY|BACKCHANNEL|SILENT", "text": "..."}}'
    )
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(mod.device)
    with torch.no_grad():
        out = mod.generate(**inputs, max_new_tokens=60, do_sample=False)
    reply = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    m = re.search(r"\{.*?\}", reply, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            mode = ReplyMode(str(data.get("mode", "SILENT")).upper())
            txt = "" if mode == ReplyMode.SILENT else " ".join(str(data.get("text", "")).split()[:8])
            if mode != ReplyMode.SILENT and not txt:
                txt = "Mmm." if mode == ReplyMode.BACKCHANNEL else "Yeah, I hear you."
            return ReplyPlan(mode=mode, text=txt)
        except Exception:
            pass
    return ReplyPlan(mode=ReplyMode.BACKCHANNEL, text="Mm-hmm.")