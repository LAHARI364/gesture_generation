import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from agent.reaction_agent import generate_reaction_card
from personas.registry import bind_nearest_seamless_voices
from planner.reply_planner import plan_reply
from schemas.constants import BIG_FIVE_ORDER, REACTION_CATEGORIES, ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan
from utils.track_a import TrackA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--version",
        type=Path,
        default=Path("/scratch/scratch26/24na10055/gesture_project/storage/cache/VERSION.txt"),
    )
    ap.add_argument("--num_clips", type=int, default=20)
    ap.add_argument("--use_llm", action="store_true", default=True)
    ap.add_argument("--no_llm", dest="use_llm", action="store_false")
    args = ap.parse_args()

    voice_out_dir = Path("/scratch/scratch26/24ec10047/gesture_project/storage/outputs/eval_personas/voices")
    bound_voices = bind_nearest_seamless_voices(args.version, voice_out_dir)
    print(f"Bound {len(bound_voices)} evaluation persona voice references.", flush=True)

    train_ds = TrackA.open(args.version, split="train")
    print(f"Opened TrackA train split: {len(train_ds)} windows", flush=True)

    buckets = {"REPLY": [], "BACKCHANNEL": [], "SILENT": []}
    for i in range(len(train_ds)):
        _, y_pair = train_ds[i]
        targets, rx_target = y_pair
        m = targets.window.reply_mode.value
        if m in buckets and len(buckets[m]) < 7:
            if rx_target.card is not None or len(buckets[m]) >= 4:
                buckets[m].append(i)
        if sum(len(v) for v in buckets.values()) >= args.num_clips:
            break

    selected_indices = (buckets["REPLY"][:7] + buckets["BACKCHANNEL"][:7] + buckets["SILENT"][:6])[: args.num_clips]

    gt_modes, pred_modes = Counter(), Counter()
    gt_cats, pred_cats = Counter(), Counter()
    gt_intensities, pred_intensities = [], []
    records = []
    validation_errors = 0

    for step, idx in enumerate(selected_indices):
        cond = train_ds.inputs(idx)
        _, (targets, rx_target) = train_ds[idx]

        persona = Persona.model_validate(cond.persona.model_dump())
        assert len(persona.big_five) == 5 and all(0.0 <= v <= 1.0 for v in persona.big_five)
        assert tuple(BIG_FIVE_ORDER) == ("O", "C", "E", "A", "N")

        card = generate_reaction_card(cond.speaker, persona, use_llm=args.use_llm)
        plan = plan_reply(cond.speaker, card, persona, use_llm=args.use_llm)

        try:
            card_v = ReactionCard.model_validate(card.model_dump())
            plan_v = ReplyPlan.model_validate(plan.model_dump())
            assert card_v.category in REACTION_CATEGORIES
            assert 0.0 <= card_v.intensity <= 1.0
            assert plan_v.mode.value in {"SILENT", "BACKCHANNEL", "REPLY"}
            if plan_v.mode == ReplyMode.SILENT:
                assert plan_v.text == ""
            elif plan_v.mode == ReplyMode.BACKCHANNEL:
                assert 1 <= len(plan_v.text.split()) <= 2
            else:
                assert 1 <= len(plan_v.text.split()) <= 8
        except Exception as exc:
            validation_errors += 1
            raise RuntimeError(f"Contract validation failed on row {idx}: {exc}") from exc

        gt_mode = targets.window.reply_mode.value
        gt_modes[gt_mode] += 1
        pred_modes[plan_v.mode.value] += 1
        pred_cats[card_v.category] += 1
        pred_intensities.append(card_v.intensity)

        gt_cat = rx_target.card.category if rx_target.card is not None else "masked"
        gt_int = rx_target.card.intensity if rx_target.card is not None else None
        gt_cats[gt_cat] += 1
        if gt_int is not None:
            gt_intensities.append(gt_int)

        records.append({
            "track_a_idx": idx,
            "clip_id": targets.window.clip_id,
            "listener_id": persona.id,
            "big_five_OCEAN": persona.big_five,
            "speaker_text": cond.speaker.transcript,
            "gt_mode": gt_mode,
            "pred_mode": plan_v.mode.value,
            "pred_text": plan_v.text,
            "gt_reaction_category": gt_cat,
            "pred_reaction_category": card_v.category,
            "pred_intensity": card_v.intensity,
        })
        print(
            f"[{step + 1}/{len(selected_indices)}] {persona.id} OCEAN={persona.big_five} | "
            f"GT={gt_mode}/{gt_cat} -> PRED={plan_v.mode.value} ({plan_v.text!r}) / {card_v.category}({card_v.intensity})",
            flush=True,
        )

    summary = {
        "stage": "stage3_contract_integration_sync",
        "num_clips": len(selected_indices),
        "use_llm": args.use_llm,
        "pydantic_validation_errors": validation_errors,
        "all_contracts_passed": validation_errors == 0,
        "bound_eval_persona_voices": bound_voices,
        "distribution_comparison": {
            "gt_reply_modes": dict(gt_modes),
            "pred_reply_modes": dict(pred_modes),
            "gt_reaction_categories": dict(gt_cats),
            "pred_reaction_categories": dict(pred_cats),
            "gt_mean_intensity": round(float(np.mean(gt_intensities)), 4) if gt_intensities else None,
            "pred_mean_intensity": round(float(np.mean(pred_intensities)), 4),
        },
        "samples": records,
    }

    out_path = REPO_DIR / "evaluation" / "stage3_contract_sync_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved Stage 3 contract sync report to", out_path, flush=True)


if __name__ == "__main__":
    main()