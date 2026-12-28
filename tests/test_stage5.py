import unittest
import numpy as np

from motion.convofusion_wrapper import generate_motion
from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan, SpeakerAnalysis
from speech.tts_wrapper import synthesize_reply


class Stage5IntegrationTests(unittest.TestCase):
    def test_tts_to_convofusion_zero_shape_or_sr_mismatch(self):
        persona = Persona(id="p01", big_five=[0.75, 0.65, 0.90, 0.90, 0.25], card="warm extravert")
        card = ReactionCard(category="happy", intensity=0.85)
        analysis = SpeakerAnalysis(transcript="We got the grant!", wavlm_features=np.zeros((199, 768), dtype=np.float32))

        for mode, text in [
            (ReplyMode.SILENT, ""),
            (ReplyMode.BACKCHANNEL, "Oh wow!"),
            (ReplyMode.REPLY, "That is amazing news, congrats!"),
        ]:
            plan = ReplyPlan(mode=mode, text=text)
            wav_16k, dur_s = synthesize_reply(plan, card, persona, use_tts=False, window_s=4.0)
            self.assertEqual(wav_16k.shape, (64000,))
            if mode == ReplyMode.SILENT:
                self.assertEqual(dur_s, 0.0)
            elif mode == ReplyMode.BACKCHANNEL:
                self.assertLess(dur_s, 1.0)

            motion = generate_motion(
                analysis,
                card,
                plan,
                persona,
                listener_audio_wav=wav_16k,
                use_model=True,
            )
            self.assertEqual(motion.shape, (100, 189))
            self.assertEqual(motion.dtype, np.float32)
            self.assertTrue(np.isfinite(motion).all())


if __name__ == "__main__":
    unittest.main()