import unittest
import numpy as np
import torch

from motion.convofusion_wrapper import generate_motion
from motion.persona_convofusion import PersonaAudioConditionedConvoFusion, encode_reaction_vector
from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan, SpeakerAnalysis
from speech.tts_wrapper import synthesize_reply


class Stage4Tests(unittest.TestCase):
    def test_tts_timeline_alignment_and_modes(self):
        persona = Persona(id="p01", big_five=[0.7, 0.6, 0.9, 0.8, 0.2], card="warm")
        card = ReactionCard(category="happy", intensity=0.8)

        wav_silent, dur_silent = synthesize_reply(ReplyPlan(mode=ReplyMode.SILENT, text=""), card, persona, use_tts=False)
        self.assertEqual(wav_silent.shape, (64000,))
        self.assertEqual(dur_silent, 0.0)
        self.assertEqual(float(np.max(np.abs(wav_silent))), 0.0)

        wav_bc, dur_bc = synthesize_reply(
            ReplyPlan(mode=ReplyMode.BACKCHANNEL, text="Oh nice!"), card, persona, use_tts=False
        )
        self.assertEqual(wav_bc.shape, (64000,))
        self.assertGreater(dur_bc, 0.0)
        self.assertLess(dur_bc, 1.0)

        wav_rep, dur_rep = synthesize_reply(
            ReplyPlan(mode=ReplyMode.REPLY, text="That sounds like a fantastic opportunity!"),
            card,
            persona,
            use_tts=False,
        )
        self.assertEqual(wav_rep.shape, (64000,))
        self.assertGreater(dur_rep, 0.3)

    def test_convofusion_streams_and_nulling_sensitivity(self):
        torch.manual_seed(42)
        model = PersonaAudioConditionedConvoFusion(null_dropout_prob=0.15).eval()
        spk_m = torch.randn(2, 100, 189)
        spk_w = torch.randn(2, 199, 768)
        lsn_w = torch.randn(2, 199, 768)
        ocean = torch.tensor([[0.9, 0.7, 0.9, 0.8, 0.2], [0.2, 0.8, 0.1, 0.3, 0.8]])
        rx = torch.stack([
            encode_reaction_vector("happy", 0.9, torch.device("cpu")),
            encode_reaction_vector("concern", 0.8, torch.device("cpu")),
        ])

        m_full = model.sample_motion(spk_m, spk_w, lsn_wavlm=lsn_w, persona_ocean=ocean, reaction_vec=rx, seed=42)
        m_no_persona = model.sample_motion(spk_m, spk_w, lsn_wavlm=lsn_w, persona_ocean=None, reaction_vec=rx, seed=42)
        m_no_audio = model.sample_motion(spk_m, spk_w, lsn_wavlm=None, persona_ocean=ocean, reaction_vec=rx, seed=42)

        self.assertEqual(m_full.shape, (2, 100, 189))
        self.assertFalse(torch.allclose(m_full, m_no_persona))
        self.assertFalse(torch.allclose(m_full, m_no_audio))

        out_np = generate_motion(
            SpeakerAnalysis(transcript="Hi"),
            ReactionCard(category="happy", intensity=0.8),
            ReplyPlan(mode=ReplyMode.REPLY, text="Hello there!"),
            Persona(id="p01", big_five=[0.8, 0.6, 0.9, 0.8, 0.2]),
            listener_wavlm=np.zeros((199, 768), dtype=np.float32),
            use_model=True,
        )
        self.assertEqual(out_np.shape, (100, 189))


if __name__ == "__main__":
    unittest.main()
    