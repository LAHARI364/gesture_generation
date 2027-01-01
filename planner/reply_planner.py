import json
import re

from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan, SpeakerAnalysis
from utils.timing import log_latency
from agent.reaction_agent import _load_qwen

BACKCHANNEL_LEXICON = {
    "neutral": "Mm-hmm.",
    "happy": "Oh nice!",
    "sad": "Oh no.",
    "surprised": "Really?",
    "angry": "Seriously?",
    "fearful": "Oh dear.",
    "disgusted": "Ugh, really.",
    "concern": "Oh no.",
    "amusement": "Haha, yeah.",
    "empathy": "Feel you.",
}


def _build_mode_constrained_logits_processor(tokenizer):
    """Token-level prefix constraint forcing the JSON 'mode' value into {SILENT, BACKCHANNEL, REPLY}."""
    from transformers import LogitsProcessor

    allowed_modes = ['"SILENT"', '"BACKCHANNEL"', '"REPLY"']
    mode_token_seqs = [tokenizer.encode(m, add_special_tokens=False) for m in allowed_modes]
    prefix_marker = tokenizer.encode('{"mode": ', add_special_tokens=False)

    class ModeJsonConstraintProcessor(LogitsProcessor):
        def __call__(self, input_ids, scores):
            seq = input_ids[0].tolist()
            start_idx = None
            plen = len(prefix_marker)
            for i in range(len(seq) - plen, -1, -1):
                if seq[i : i + plen] == prefix_marker:
                    start_idx = i + plen
                    break
            if start_idx is None:
                return scores

            generated_after = seq[start_idx:]
            valid_next = set()
            for target in mode_token_seqs:
                if len(generated_after) < len(target) and target[: len(generated_after)] == generated_after:
                    valid_next.add(target[len(generated_after)])

            if valid_next:
                mask = scores.new_full(scores.shape, float("-inf"))
                for tid in valid_next:
                    mask[:, tid] = 0.0
                return scores + mask
            return scores

    return ModeJsonConstraintProcessor()


def _enforce_turn_policy(
    raw_mode: str,
    raw_text: str,
    analysis: SpeakerAnalysis,
    card: ReactionCard,
    persona: Persona,
) -> ReplyPlan:
    """Enforce persona-conditioned turn-taking priors and strict word limits (0 / <=2 / <=8)."""
    O, C, E, A, N = persona.big_five
    mode_str = raw_mode.upper().strip()
    if mode_str not in {"SILENT", "BACKCHANNEL", "REPLY"}:
        mode_str = "BACKCHANNEL"

    is_question = "?" in (analysis.transcript or "")
    word_len = len((analysis.transcript or "").split())

    if E <= 0.25 and not is_question:
        if card.intensity < 0.45 and N < 0.60:
            mode_str = "SILENT"
        elif mode_str == "REPLY":
            mode_str = "BACKCHANNEL"
    elif E <= 0.40 and A <= 0.35 and not is_question and card.category == "neutral":
        mode_str = "SILENT"
    elif N >= 0.80 and E <= 0.40 and card.category in {"concern", "sad", "fearful"} and not is_question:
        mode_str = "BACKCHANNEL"
    elif E >= 0.75 and (is_question or card.intensity >= 0.50):
        mode_str = "REPLY"
    elif word_len <= 3 and not is_question and E < 0.70 and mode_str == "REPLY":
        mode_str = "BACKCHANNEL"

    mode = ReplyMode(mode_str)
    if mode == ReplyMode.SILENT:
        return ReplyPlan(mode=ReplyMode.SILENT, text="")

    cleaned = re.sub(r"\s+", " ", (raw_text or "").strip()).strip('"').strip("'")
    words = cleaned.split()

    if mode == ReplyMode.BACKCHANNEL:
        if not words or len(words) > 2:
            txt = BACKCHANNEL_LEXICON.get(card.category, "Mm-hmm.")
        else:
            txt = " ".join(words[:2])
            if txt[-1] not in ".!?":
                txt += "."
        return ReplyPlan(mode=ReplyMode.BACKCHANNEL, text=txt)

    if not words:
        words = ["I", "see", "what", "you", "mean."]
    txt = " ".join(words[:8])
    if txt[-1] not in ".!?":
        txt += "."
    return ReplyPlan(mode=ReplyMode.REPLY, text=txt)


@log_latency("Step 3: Reply Planner")
def plan_reply(
    analysis: SpeakerAnalysis,
    card: ReactionCard,
    persona: Persona,
    use_llm: bool = False,
) -> ReplyPlan:
    if not use_llm:
        return _enforce_turn_policy("REPLY", "That is amazing news, congrats!", analysis, card, persona)

    import torch
    from transformers import LogitsProcessorList

    tok, mod = _load_qwen()
    O, C, E, A, N = persona.big_five
    system_prompt = (
        "You are a constrained-decoding conversational listener reply planner.\n"
        f"Listener Big Five [O, C, E, A, N]: [{O:.2f}, {C:.2f}, {E:.2f}, {A:.2f}, {N:.2f}].\n"
        f"Persona: {persona.card}\n"
        "Turn-taking rules:\n"
        "- SILENT: reserved/low-E or skeptical listener staying quiet; text MUST be \"\".\n"
        "- BACKCHANNEL: brief 1-2 word acknowledgment ('Mm-hmm.', 'Oh no.', 'Really?', 'I see.').\n"
        "- REPLY: spoken turn <= 8 words matching persona tone.\n"
        'Output ONLY strict JSON starting with {"mode": "SILENT|BACKCHANNEL|REPLY", "text": "..."}'
    )
    user_prompt = (
        f"Speaker said: {analysis.transcript!r}\n"
        f"ReactionCard: category={card.category}, intensity={card.intensity:.2f}, secondary={card.secondary}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + '{"mode": '
    inputs = tok([prompt_text], return_tensors="pt").to(mod.device)
    processors = LogitsProcessorList([_build_mode_constrained_logits_processor(tok)])

    with torch.no_grad():
        out = mod.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            logits_processor=processors,
        )
    tail = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    full_json_str = '{"mode": ' + tail

    raw_mode, raw_text = "BACKCHANNEL", ""
    m = re.search(r"\{.*?\}", full_json_str, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            raw_mode = str(data.get("mode", "BACKCHANNEL"))
            raw_text = str(data.get("text", ""))
        except Exception:
            pass

    return _enforce_turn_policy(raw_mode, raw_text, analysis, card, persona)