import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from agent.reaction_agent import generate_reaction_card
from personas.registry import load_all_eval_personas
from planner.reply_planner import plan_reply
from schemas.constants import REACTION_CATEGORIES, ReplyMode
from schemas.models import SpeakerAnalysis


def build_120_stimuli() -> List[Dict]:
    base_groups = {
        "clear_positive": [
            ("I just got accepted into my dream graduate program!", {"joy": 0.90, "surprise": 0.08}, {"hap": 0.85, "neu": 0.15}),
            ("We finally closed on our first house this morning!", {"joy": 0.88, "neutral": 0.12}, {"hap": 0.82, "neu": 0.18}),
            ("My paper got accepted with zero major revisions!", {"joy": 0.92, "surprise": 0.05}, {"hap": 0.88, "neu": 0.12}),
            ("I ran my first half marathon and beat my target time!", {"joy": 0.86, "neutral": 0.14}, {"hap": 0.80, "neu": 0.20}),
            ("They offered me the senior engineering role on the spot!", {"joy": 0.91, "surprise": 0.07}, {"hap": 0.86, "neu": 0.14}),
        ],
        "clear_sad_distress": [
            ("My dog passed away last night after fourteen years.", {"sadness": 0.92, "neutral": 0.08}, {"sad": 0.86, "neu": 0.14}),
            ("I found out I am being laid off at the end of the month.", {"sadness": 0.80, "fear": 0.15}, {"sad": 0.78, "neu": 0.22}),
            ("I failed the licensing exam by literally two points.", {"sadness": 0.85, "anger": 0.10}, {"sad": 0.80, "ang": 0.12}),
            ("My mom is going into surgery tomorrow and I am terrified.", {"fear": 0.78, "sadness": 0.18}, {"fear": 0.74, "neu": 0.26}),
            ("We had to cancel the entire trip after saving for two years.", {"sadness": 0.84, "anger": 0.12}, {"sad": 0.79, "ang": 0.15}),
        ],
        "sarcasm_incongruent": [
            ("Oh great, my flight got delayed another five hours.", {"joy": 0.62, "anger": 0.28}, {"ang": 0.76, "neu": 0.24}),
            ("Yeah right, because working all weekend is totally fine.", {"joy": 0.55, "neutral": 0.35}, {"ang": 0.80, "sad": 0.15}),
            ("What a surprise, the server crashed right before the demo.", {"surprise": 0.60, "joy": 0.25}, {"ang": 0.74, "neu": 0.26}),
            ("I just love when people take credit for my work.", {"joy": 0.70, "anger": 0.20}, {"ang": 0.82, "neu": 0.18}),
            ("Sure thing, I am so thrilled to redo the entire report.", {"joy": 0.66, "neutral": 0.24}, {"sad": 0.68, "ang": 0.25}),
            ("My car broke down on the highway again, whatever.", {"sadness": 0.65, "neutral": 0.30}, {"neu": 0.84, "sad": 0.16}),
        ],
        "mundane_ambiguous": [
            ("I grabbed coffee on the way in and checked my inbox.", {"neutral": 0.92, "joy": 0.08}, {"neu": 0.90, "hap": 0.10}),
            ("It looks like it might rain later this afternoon.", {"neutral": 0.94, "sadness": 0.06}, {"neu": 0.92, "sad": 0.08}),
            ("I spent most of yesterday organizing old spreadsheets.", {"neutral": 0.90, "sadness": 0.10}, {"neu": 0.91, "sad": 0.09}),
            ("What do you think I should make for dinner tonight?", {"neutral": 0.85, "joy": 0.15}, {"neu": 0.82, "hap": 0.18}),
            ("Have you ever tried learning a second language from scratch?", {"neutral": 0.80, "surprise": 0.15}, {"neu": 0.78, "hap": 0.22}),
        ],
        "conflict_frustration": [
            ("Honestly, I think you completely misunderstood my point.", {"anger": 0.75, "neutral": 0.20}, {"ang": 0.78, "neu": 0.22}),
            ("Nobody on the team is pulling their weight right now.", {"anger": 0.82, "disgust": 0.14}, {"ang": 0.84, "neu": 0.16}),
            ("I told them twice not to deploy without running tests.", {"anger": 0.80, "sadness": 0.12}, {"ang": 0.81, "neu": 0.19}),
        ],
    }

    stimuli: List[Dict] = []
    idx = 0
    while len(stimuli) < 120:
        for group_name, items in base_groups.items():
            for text, t_emo, a_emo in items:
                if len(stimuli) >= 120:
                    break
                variant_suffix = "" if idx < 24 else f" (context #{idx // 24})"
                stimuli.append({
                    "stimulus_id": f"stim_{idx:03d}",
                    "group": group_name,
                    "transcript": text + variant_suffix,
                    "text_emotion": t_emo,
                    "audio_emotion": a_emo,
                })
                idx += 1
    return stimuli


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)
    kl_pm = sum(float(pi * math.log2(pi / mi)) for pi, mi in zip(p, m) if pi > 0)
    kl_qm = sum(float(qi * math.log2(qi / mi)) for qi, mi in zip(q, m) if qi > 0)
    return 0.5 * (kl_pm + kl_qm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_stimuli", type=int, default=120)
    ap.add_argument("--use_llm", action="store_true", default=True)
    ap.add_argument("--no_llm", dest="use_llm", action="store_false")
    args = ap.parse_args()

    personas = load_all_eval_personas()
    stimuli = build_120_stimuli()[: args.num_stimuli]

    per_persona_modes = {p.id: Counter() for p in personas}
    per_persona_cats = {p.id: Counter() for p in personas}
    per_persona_intensities = {p.id: [] for p in personas}
    sarcasm_summary = {p.id: {"cats": Counter(), "modes": Counter()} for p in personas}

    stim_distinct_modes = []
    stim_distinct_cats = []

    for s_idx, stim in enumerate(stimuli):
        analysis = SpeakerAnalysis(
            transcript=stim["transcript"],
            text_emotion=stim["text_emotion"],
            audio_emotion=stim["audio_emotion"],
        )
        modes_here = set()
        cats_here = set()
        for p in personas:
            card = generate_reaction_card(analysis, p, use_llm=args.use_llm)
            plan = plan_reply(analysis, card, p, use_llm=args.use_llm)

            assert plan.mode in {ReplyMode.SILENT, ReplyMode.BACKCHANNEL, ReplyMode.REPLY}
            if plan.mode == ReplyMode.SILENT:
                assert plan.text == ""
            elif plan.mode == ReplyMode.BACKCHANNEL:
                assert 1 <= len(plan.text.split()) <= 2
            else:
                assert 1 <= len(plan.text.split()) <= 8

            per_persona_modes[p.id][plan.mode.value] += 1
            per_persona_cats[p.id][card.category] += 1
            per_persona_intensities[p.id].append(card.intensity)
            modes_here.add(plan.mode.value)
            cats_here.add(card.category)

            if stim["group"] == "sarcasm_incongruent":
                sarcasm_summary[p.id]["cats"][card.category] += 1
                sarcasm_summary[p.id]["modes"][plan.mode.value] += 1

        stim_distinct_modes.append(len(modes_here))
        stim_distinct_cats.append(len(cats_here))
        if (s_idx + 1) % 20 == 0:
            print(f"Processed {s_idx + 1}/{len(stimuli)} stimuli across {len(personas)} personas", flush=True)

    mode_order = ["SILENT", "BACKCHANNEL", "REPLY"]
    cat_order = list(REACTION_CATEGORIES)
    mode_vecs = [np.array([per_persona_modes[p.id][m] for m in mode_order], dtype=float) for p in personas]
    cat_vecs = [np.array([per_persona_cats[p.id][c] for c in cat_order], dtype=float) for p in personas]

    mode_jsds, cat_jsds = [], []
    for i in range(len(personas)):
        for j in range(i + 1, len(personas)):
            mode_jsds.append(js_divergence(mode_vecs[i], mode_vecs[j]))
            cat_jsds.append(js_divergence(cat_vecs[i], cat_vecs[j]))

    report = {
        "num_stimuli": len(stimuli),
        "num_personas": len(personas),
        "total_evaluations": len(stimuli) * len(personas),
        "use_llm": args.use_llm,
        "multi_mode_stimulus_rate": round(float(np.mean([x >= 2 for x in stim_distinct_modes])), 4),
        "multi_category_stimulus_rate": round(float(np.mean([x >= 2 for x in stim_distinct_cats])), 4),
        "mean_pairwise_mode_jsd": round(float(np.mean(mode_jsds)), 4),
        "mean_pairwise_category_jsd": round(float(np.mean(cat_jsds)), 4),
        "per_persona": {
            p.id: {
                "big_five": p.big_five,
                "modes": dict(per_persona_modes[p.id]),
                "top_categories": dict(per_persona_cats[p.id].most_common(4)),
                "mean_intensity": round(float(np.mean(per_persona_intensities[p.id])), 4),
                "sarcasm_handling": {
                    "modes": dict(sarcasm_summary[p.id]["modes"]),
                    "categories": dict(sarcasm_summary[p.id]["cats"]),
                },
            }
            for p in personas
        },
    }

    out_path = REPO_DIR / "evaluation" / "persona_divergence_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved persona divergence report to", out_path, flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "per_persona"}, indent=2), flush=True)


if __name__ == "__main__":
    main()