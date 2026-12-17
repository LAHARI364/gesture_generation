import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.validate_manifest import FIELDS, expected_group, validate


class ManifestTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "persona").mkdir()
        self.persona = self.root / "persona/V00_0002.json"
        self.persona.write_text(json.dumps(dict(participant_id="V00_0002",
                                                vector=[.5]*5, order="OCEAN")))
        self.row = dict(interaction="V00_01_02", t0=0, t1=4, fps=30,
                        listener_mode="BACKCHANNEL", n_listener_words=1,
                        n_speaker_words=3, group="train")
        for i, role in enumerate(("speaker", "listener"), 1):
            base = self.root / f"V00_S01_I02_P{i:04d}"
            for ext in (".wav", ".json", ".npz"):
                base.with_suffix(ext).write_bytes(b"x")
            self.row[role + "_file"] = str(base.with_suffix(".npz"))
            self.row[role + "_pkey"] = f"V00_{i:04d}"
        self.write("pairs", self.row)
        self.write("subset", self.row)

    def write(self, tag, *rows):
        with (self.root / f"manifest_{tag}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def test_valid_listener_only(self):
        self.assertTrue(validate(self.root, True)["passed"])

    def test_split(self):
        self.assertEqual(expected_group("V00_0010", "V00_0001"), "val")
        self.assertEqual(expected_group("V00_0001", "V00_0010"), "val")
        self.assertEqual(expected_group("V00_0001", "V00_0002"), "train")

    def test_bad_pair(self):
        for change in [dict(t1=5), dict(fps=0), dict(group="val"),
                       dict(listener_mode="WRONG"), dict(n_listener_words=3),
                       dict(listener_pkey="V00_0001"), dict(t0="nan")]:
            with self.subTest(change=change):
                self.write("pairs", {**self.row, **change})
                self.assertIn("pairs", validate(self.root)["errors"])

    def test_duplicate(self):
        self.write("subset", self.row, self.row)
        self.assertIn("duplicate", validate(self.root)["examples"][0])

    def test_changed_subset(self):
        self.write("subset", dict(self.row, fps=25))
        self.assertIn("changed", validate(self.root)["examples"][0])

    def test_no_persona(self):
        self.persona.unlink()
        self.assertFalse(validate(self.root)["passed"])

    def test_empty(self):
        self.write("subset")
        self.assertFalse(validate(self.root)["passed"])

    def test_missing_audio(self):
        Path(self.row["speaker_file"]).with_suffix(".wav").unlink()
        self.assertEqual(validate(self.root, True)["errors"]["file"], 1)

    def test_suffix_never_truncated(self):
        row = dict(self.row, speaker_file=self.row["speaker_file"].replace("P0001", "P0001A"))
        self.write("pairs", row)
        self.assertIn("pairs", validate(self.root)["errors"])
        row.update(speaker_pkey="V00_0001A", group=expected_group("V00_0001A", "V00_0002"))
        for tag in ("pairs", "subset"):
            self.write(tag, row)
        self.assertTrue(validate(self.root)["passed"])
