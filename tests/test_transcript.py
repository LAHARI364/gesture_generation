import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.cache_transcripts import build
from utils.transcript import baseline_text, parse, window


def meta(*words):
    return {"metadata:transcript": [{"words": [
        dict(start=a, end=b, word=t) for a, b, t in words]}]}


def extract(*args):
    return window(parse(meta(*args)), 0, 4)


class TextTests(unittest.TestCase):
    def test_silent(self):
        self.assertEqual(extract()["mode"], "SILENT")
        self.assertEqual(baseline_text(meta()), "")

    def test_two(self):
        w = extract((0, .2, "Oh"), (.3, .99, "yes"))
        self.assertEqual((w["text"], w["mode"]), ("Oh yes", "BACKCHANNEL"))

    def test_exact_second(self):
        self.assertEqual(extract((0, 1, "yes"))["mode"], "REPLY")

    def test_three(self):
        self.assertEqual(extract((0, .1, "a"), (.2, .3, "b"), (.4, .5, "c"))["mode"], "REPLY")

    def test_edges(self):
        r = parse(meta((0, 4, "left"), (4, 5, "middle"), (8, 9, "right")))
        self.assertEqual(window(r, 4, 8)["text"], "middle")

    def test_crossing(self):
        r = parse(meta((3.5, 4.5, "yes")))
        for start in (0, 4):
            self.assertEqual(window(r, start, start+4)["mode"], "REPLY")

    def test_untimed(self):
        w = extract((None, .5, "lost"), (.6, .9, "kept"))
        self.assertTrue(w["incomplete_recording"])
        self.assertEqual(w["text"], "kept")

    def test_missing(self):
        with self.assertRaises(ValueError):
            parse({})

    def test_bad_time(self):
        with self.assertRaises(ValueError):
            extract((2, 1, "invalid"))

    def test_b0(self):
        self.assertEqual(baseline_text(meta((4.1, 5, "here"), (5.12, 6, "later"))), "here")

    def test_segment(self):
        data = {"metadata:transcript": [dict(start=0, end=2, transcript="hello", text="wrong")]}
        self.assertEqual(baseline_text(data), "hello")
        self.assertEqual(parse(data).transcript_only, 1)
        with self.assertRaises(ValueError):
            baseline_text(data, 1)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "input.csv"
            row = dict(interaction="A", speaker_pkey="a", listener_pkey="b", group="train",
                       t0=0, t1=4, speaker_file=str(root/"a.npz"), listener_file=str(root/"b.npz"),
                       n_speaker_words=1, n_listener_words=0, listener_mode="SILENT")
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            (root/"a.json").write_text(json.dumps(meta((0, 1, "hi"))))
            (root/"b.json").write_text(json.dumps(meta()))
            self.assertTrue(build(manifest, root)["passed"])
            final = next(root.glob("full-*/windows.jsonl"))
            item = json.loads(final.read_text())
            self.assertEqual(item["speaker"]["text"], "hi")
            self.assertEqual(item["listener"]["text"], "")
            (root/"b.json").write_text(json.dumps(meta((0, .5, "yes"))))
            self.assertFalse(build(manifest, root)["passed"])
            self.assertEqual(list(root.glob("full-*/windows.jsonl")), [final])
