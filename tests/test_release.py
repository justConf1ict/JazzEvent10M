"""Regression checks for the single-file public piano release."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from blue import archive, midi
from blue.cli import create
from blue.format import Plan
from blue.generate import generate
from blue.network import ROOT
from blue.sampling import inspect


def read(path):
    return json.loads(path.read_bytes())


class PianoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.plan = Plan(**archive.RELEASE["plan"])
        cls.take = cls.base / "reference"
        cls.result = create(cls.take, cls.plan)
        cls.raw = read(cls.take / "Piano.raw.json")
        cls.piano = read(cls.take / "Piano.json")

    def test_single_checkpoint(self):
        self.assertEqual(list(ROOT.glob("*.pt")), [archive.CHECKPOINT])
        self.assertEqual(self.result["weights"], archive.RELEASE["ids"])
        self.assertEqual(archive.RELEASE["counts"], dict(core=10_018_392, head=603, region=603))

    def test_corrupt_file_rejected_before_loading(self):
        bad = self.base / "corrupt.pt"
        bad.write_bytes(b"invalid checkpoint")
        with patch("torch.load", side_effect=AssertionError("Deserialization attempted")):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                archive.load_core(bad)

    def test_canonical_reference_midi(self):
        reference = archive.RELEASE["reference"]
        for name, doc in [("Raw", self.raw), ("Piano", self.piano)]:
            data = (self.take / (name + ".mid")).read_bytes()
            self.assertEqual(data, midi.encode(doc))
            self.assertEqual(midi.verify(data, doc), self.result["versions"][name])
            self.assertEqual(hashlib.sha256(data).hexdigest(), reference[name.lower() + "_midi_sha256"])
        self.assertEqual(self.result["versions"]["Raw"]["notes"], 300)
        self.assertEqual(self.result["versions"]["Piano"]["notes"], 324)

    def test_inspectable_tensor_and_draws(self):
        matrix = np.load(self.take / "Transformer.npy", allow_pickle=False)
        self.assertEqual(list(matrix.shape), archive.RELEASE["reference"]["shape"])
        self.assertTrue(np.isfinite(matrix).all())
        checks = list(inspect(self.raw, matrix))
        self.assertEqual(len(checks), len(self.raw["events"]))
        self.assertEqual(checks[-1]["action"], "EOS")
        html = (self.take / "Sequence.html").read_text(encoding="utf8")
        self.assertNotIn("@@DATA@@", html)
        self.assertIn(archive.RELEASE["ids"]["core"], html)

    def test_raw_only_skips_performance_and_replays(self):
        take = self.base / "direct"
        with patch.object(archive.hd, "Refrain", side_effect=AssertionError("Performance constructed")):
            with patch("blue.pocket.perform", side_effect=AssertionError("Unexpected second pass")):
                result = create(take, self.plan, raw_only=True, trace=False)
        self.assertEqual(set(result["versions"]), {"Raw"})
        self.assertEqual((take / "Raw.mid").read_bytes(), (self.take / "Raw.mid").read_bytes())
        self.assertFalse((take / "Piano.mid").exists())
        self.assertFalse((take / "Transformer.npy").exists())

    def test_second_pass_keeps_conductor(self):
        for kind in ("CHORD", "TEMPO", "EXPR"):

            def project(doc):
                return [
                    (e["tick"], e.get("code"), e.get("value")) for e in doc["events"] if e["kind"] == kind
                ]

            self.assertEqual(project(self.raw), project(self.piano))
        self.assertNotEqual(self.raw["events"], self.piano["events"])

    def test_seed_controls_sampling(self):
        core = archive.load_core()
        plans = [replace(self.plan, seed=n, span=8) for n in (11, 23)]
        scores = [generate(core, p, record=True) for p in plans]
        self.assertTrue(np.array_equal(scores[0][1][0]["logits"], scores[1][1][0]["logits"]))
        self.assertNotEqual(scores[0][0], scores[1][0])
        for plan, (events, _, _) in zip(plans, scores, strict=True):
            doc = midi.sequence(plan, events)
            midi.verify(midi.encode(doc), doc)

    def test_invalid_controls_and_overwrite(self):
        with self.assertRaises(ValueError):
            replace(self.plan, bpm=float("nan"))
        with self.assertRaises(ValueError):
            replace(self.plan, seed=-1)
        with self.assertRaises(FileExistsError):
            create(self.take, self.plan)

    @unittest.skipUnless(
        importlib.util.find_spec("scipy"), "Install requirements-author.txt for manual edits"
    )
    def test_bias_edit_is_local_to_copy(self):
        from blue.patch import apply

        bank = archive.load_bank()
        edited, log = apply(bank, self.plan, {"core": [["shift", "vel_line", -5]]})
        self.assertEqual(log["changed"], 1)
        self.assertEqual(bank.ids(), archive.RELEASE["ids"])
        self.assertEqual(edited.ids()["head_tensor"], bank.ids()["head_tensor"])
        self.assertNotEqual(edited.ids()["core"], bank.ids()["core"])
        self.assertAlmostEqual(float(edited.core.readout.bias[29] - bank.core.readout.bias[29]), -5.0)


if __name__ == "__main__":
    unittest.main()
