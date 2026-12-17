import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import m3_features as m
from scripts.cache_transcripts import build
from utils.feature_dataset import FeatureDataset, audit, scores


class PairedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = r = Path(tmp.name)
        (r/"persona").mkdir()
        (r/"models").mkdir()
        m.save(r/"models/m3_lock.json", {k: dict(model=v, revision="fixture") for k,v in m.MODELS.items()})
        row = dict(interaction="V00_01_02", speaker_pkey="V00_0001",listener_pkey="V00_0002",
                   n_speaker_words=1, n_listener_words=1, group="train", fps=30,
                   t0=0, t1=4, listener_mode="BACKCHANNEL")
        for num, role in enumerate(("speaker","listener"),1):
            stem = f"V00_S01_I02_P{num:04d}"
            row[role+"_file"] = str(r/(stem+".npz"))
            m.save(r/(stem+".json"), {"metadata:transcript":[dict(words=[
                dict(start=0,end=.3,word=role)])]})
        self.persona = r/"persona/V00_0002.json"
        m.save(self.persona, dict(participant_id="V00_0002", vector=[.5]*5,
                                  order="OCEAN", persona_source="real"))
        self.manifest = manifest = r/"manifest_subset.csv"
        with manifest.open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)
        build(manifest,r)
        self.m2 = next(r.glob("full-*"))
        class Fake:
            def __init__(self, models):
                pass

            def predict(self, kind, entries, wav, batch):
                if kind == "wavlm":
                    return {"0.00":np.full((199,768),wav[0],np.float16)}
                x = np.zeros(len(m.LABELS[kind]),np.float32)
                x[0] = 1
                return {"0.00":x}

        def load(path, **kwargs):
            return np.full(64000, 1 if "P0001" in path else 2), 16000

        with patch.object(m, "Runner", Fake), patch.dict("sys.modules", librosa=SimpleNamespace(load=load)):
            m.run(r,self.m2,manifest,8)
        self.base = next(r.glob("storage/cache/m3/*/COMPLETE.json")).parent

    def data(self, split=None):
        return FeatureDataset(self.root, self.m2, self.base, split)

    def test_roles(self):
        x, y = self.data()[0]
        self.assertEqual(x.speaker.transcript,"speaker")
        self.assertEqual(y.listener_text,"listener")
        self.assertEqual(x.speaker.wavlm_features[0,0],1)
        self.assertEqual(y.listener_wavlm[0,0],2)
        self.assertEqual(x.persona.id,"V00_0002")
        self.assertEqual(x.speaker.audio_emotion["neu"],1)
        self.assertEqual(x.speaker.text_emotion["anger"],1)

    def test_splits(self):
        self.assertEqual(len(self.data("val")),0)
        self.assertEqual(len(self.data("train")),1)

    def test_missing_target(self):
        ds = self.data()
        (self.base/"wavlm/V00_S01_I02_P0002.npz").unlink()
        self.assertFalse(hasattr(ds.inputs(0),"listener_text"))
        with self.assertRaises(FileNotFoundError):
            audit(ds)

    def test_complete(self):
        (self.base/"COMPLETE.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.data()

    def test_time(self):
        np.savez(self.base/"wavlm/V00_S01_I02_P0002.npz", bad=np.zeros(5))
        with self.assertRaises(ValueError):
            audit(self.data())

    def test_shapes(self):
        np.savez(self.base/"wavlm/V00_S01_I02_P0002.npz", **{"0.00":np.ones((2,3))})
        with self.assertRaises(ValueError):
            audit(self.data())

    def test_version(self):
        m.save(self.base/"text_emotion/VERSION.txt",{})
        with self.assertRaises(ValueError):
            self.data()

    def test_manifest(self):
        self.manifest.write_text("changed")
        with self.assertRaises(ValueError):
            self.data()

    def test_persona(self):
        self.persona.unlink()
        with self.assertRaises(FileNotFoundError):
            self.data()

    def test_audit(self):
        summary = audit(self.data())
        self.assertEqual(summary["modes"],{"BACKCHANNEL":1})
        self.assertTrue(summary["passed"])

    def test_mask(self):
        zeros = np.zeros(7,np.float32)
        self.assertEqual(scores("text_emotion",zeros,True),{})
        with self.assertRaises(ValueError):
            scores("text_emotion",zeros)
