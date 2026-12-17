import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.persona_loader import load_persona


class PersonaTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "V00_0799.json"
        self.raw = dict(participant_id=self.path.stem, vector=[0, .2, .4, .6, 1],
                        order="OCEAN", card="Example")

    def read(self, **changes):
        self.path.write_text(json.dumps({**self.raw, **changes}))
        return load_persona(self.path)

    def test_adapter(self):
        person = self.read()
        self.assertEqual(person.id, self.path.stem)
        self.assertEqual(person.big_five, self.raw["vector"])
        self.assertEqual(person.card, "Example")

    def test_order(self):
        with self.assertRaises(ValueError):
            self.read(order="CANOE")

    def test_wrong_id(self):
        with self.assertRaises(ValueError):
            self.read(participant_id="V00_0123")

    def test_vector(self):
        for v in ([0], [2]*5, [False]*5, [float("nan")]*5, ["0"]*5):
            with self.subTest(v=v), self.assertRaises(ValueError):
                self.read(vector=v)

    def test_suffix_preserved(self):
        self.path = self.path.with_name("V00_0027A.json")
        self.assertEqual(self.read(participant_id="V00_0027A").id, "V00_0027A")
        with self.assertRaises(ValueError):
            self.read(participant_id="V00_0027")
