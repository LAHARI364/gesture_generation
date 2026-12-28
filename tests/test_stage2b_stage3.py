import unittest

from agent.reaction_agent import MAX_TOOL_CALLS, generate_reaction_card, run_bounded_tool_bundle
from personas.registry import EVAL_PERSONA_IDS, load_all_eval_personas
from planner.reply_planner import plan_reply
from schemas.constants import REACTION_CATEGORIES, ReplyMode
from schemas.models import SpeakerAnalysis


class Stage2BAnd3Tests(unittest.TestCase):
    def test_eight_personas_loaded_and_contrasting(self):
        personas = load_all_eval_personas()
        self.assertEqual(len(personas), 8)
        self.assertEqual([p.id for p in personas], EVAL_PERSONA_IDS)
        unique_vecs = {tuple(p.big_five) for p in personas}
        self.assertEqual(len(unique_vecs), 8)

    def test_tool_cap_and_trait_divergence_on_sarcasm(self):
        personas = {p.id: p for p in load_all_eval_personas()}
        sarcasm = SpeakerAnalysis(
            transcript="Oh great, my flight got delayed another five hours.",
            text_emotion={"joy": 0.65, "anger": 0.25},
            audio_emotion={"ang": 0.80, "neu": 0.20},
        )
        tools_out = run_bounded_tool_bundle(sarcasm, personas["p02_anxious_empath"], max_calls=10)
        self.assertLessEqual(len(tools_out), MAX_TOOL_CALLS)
        self.assertTrue(tools_out["check_affective_incongruence"]["incongruent"])

        c_anx = generate_reaction_card(sarcasm, personas["p02_anxious_empath"], use_llm=False)
        c_skp = generate_reaction_card(sarcasm, personas["p03_calm_skeptic"], use_llm=False)
        c_sto = generate_reaction_card(sarcasm, personas["p04_stoic_introvert"], use_llm=False)

        self.assertIn(c_anx.category, REACTION_CATEGORIES)
        self.assertIn(c_skp.category, REACTION_CATEGORIES)
        self.assertNotEqual(c_anx.category, c_skp.category)
        self.assertGreater(c_anx.intensity, c_sto.intensity)

        p_sto = plan_reply(sarcasm, c_sto, personas["p04_stoic_introvert"], use_llm=False)
        p_ext = plan_reply(sarcasm, c_anx, personas["p01_warm_extravert"], use_llm=False)
        self.assertIn(p_sto.mode, {ReplyMode.SILENT, ReplyMode.BACKCHANNEL})
        self.assertEqual(p_ext.mode, ReplyMode.REPLY)
        self.assertLessEqual(len(p_ext.text.split()), 8)


if __name__ == "__main__":
    unittest.main()