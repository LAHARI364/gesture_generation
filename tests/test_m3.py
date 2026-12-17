import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts import m3_features as m


class FeatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root/"example.npz"
        self.expected = {"0.00": [0, "yes", True]}

    def test_shape(self):
        np.savez(self.file, **{"0.00": np.zeros((199, 768), np.float16)})
        self.assertTrue(m.valid(self.file, "wavlm", self.expected))
        self.assertFalse(m.valid(self.file, "text_emotion", self.expected))

    def test_bad_zip(self):
        self.file.write_bytes(b"corrupt")
        self.assertFalse(m.valid(self.file, "wavlm", self.expected))

    def test_probability(self):
        for x in ([.2]*4, [1., 1., -1., 0.], [float("nan")]*4):
            np.savez(self.file, **{"0.00": np.array(x, np.float32)})
            self.assertFalse(m.valid(self.file, "audio_emotion", self.expected))

    def test_empty_text(self):
        np.savez(self.file, **{"0.00": np.zeros(7, np.float32)})
        self.assertFalse(m.valid(self.file, "text_emotion", self.expected))
        self.expected["0.00"][1] = ""
        self.assertTrue(m.valid(self.file, "text_emotion", self.expected))

    def test_atomic(self):
        self.file.write_bytes(b"old")
        with self.assertRaises(ValueError):
            m.write_npz(self.file, "wavlm", self.expected, {})
        self.assertEqual(self.file.read_bytes(), b"old")

    def test_short(self):
        self.assertEqual(len(m.segment(np.zeros(128000), 4)), 64000)
        with self.assertRaises(ValueError):
            m.segment(np.zeros(63999), 0)

    def fixture(self, conflict=False):
        self.manifest = self.root/"manifest.csv"
        self.manifest.write_text("example")
        row = dict(t0=0, t1=4, speaker_file="/a.npz", listener_file="/b.npz",
                   speaker={"text":"speaker"}, listener={"text":""})
        other = dict(row, speaker_file="/b.npz", listener_file="/a.npz",
                     speaker={"text":""}, listener={"text":"bad" if conflict else "speaker"})
        data = self.root/"windows.jsonl"
        data.write_text(json.dumps(row)+"\n"+json.dumps(other)+"\n")
        m.save(self.root/"report.json", dict(passed=True,limit=None,manifest_sha256=m.sha(self.manifest),
                                            counts=dict(rows=2,written=2)))
        (self.root/"VERSION.txt").write_text(f"manifest_sha256={m.sha(self.manifest)}\ncache_sha256={m.sha(data)}")

    def test_conflict(self):
        self.fixture(True)
        with self.assertRaises(ValueError):
            m.index(self.root, self.manifest)

    def test_hash(self):
        self.fixture()
        self.manifest.write_text("changed")
        with self.assertRaises(ValueError):
            m.index(self.root, self.manifest)

    def test_roles(self):
        obj = {"0.00": [0, "yes", False]}
        self.assertEqual(m.select(obj,"wavlm"), obj)
        self.assertEqual(m.select(obj,"audio_emotion"), {})

    def test_restart(self):
        self.fixture()
        (self.root/"models").mkdir()
        m.save(self.root/"models/m3_lock.json", m.MODELS)
        class Fake:
            def __init__(self, models):
                pass

            def predict(self, kind, entries, wav, batch):
                if kind == "wavlm":
                    return {"0.00": np.ones((199,768), np.float16)}
                x = np.zeros(len(m.LABELS[kind]), np.float32)
                x[0] = int(kind == "audio_emotion" or bool(entries["0.00"][1]))
                return {"0.00": x}
        from types import SimpleNamespace
        audio = SimpleNamespace(load=lambda *a, **k: (np.ones(64000),16000))
        def go(verify=False):
            m.run(self.root, self.root, self.manifest, 2, verify=verify)
        with patch.object(m, "Runner", Fake), patch.dict("sys.modules", librosa=audio):
            go()
            folder = next(self.root.glob("storage/cache/m3/*/COMPLETE.json")).parent
            report = json.loads((folder/"COMPLETE.json").read_text())
            self.assertEqual(report["counts"]["wavlm"]["windows"], 2)
            self.assertEqual(report["missing_text_windows"], 1)
            good = folder/"wavlm/b.npz"
            stamp = good.stat().st_mtime_ns
            bad = folder/"wavlm/a.npz"
            bad.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                go(True)
            go()
            go(True)
            self.assertEqual(good.stat().st_mtime_ns,stamp)
