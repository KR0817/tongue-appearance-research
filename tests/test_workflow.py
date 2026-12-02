# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic boundary checks; no historical data or weights are accessed."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tongue_research.__main__ import default_config, synthetic_manifest
from tongue_research.losses import masked_bce, weighted_masked_asl
from tongue_research.workflow import LABELS, assign_folds, fit, load_manifest, make_model, metrics, read_checkpoint, score, set_mode, validate_folds


class WorkflowTests(unittest.TestCase):
    def test_unknown_loss_has_zero_gradient(self):
        for loss in (masked_bce, weighted_masked_asl):
            logits = torch.tensor([[.3, -.2]], requires_grad=True)
            value = loss(logits, torch.tensor([[1., float("nan")]]), torch.tensor([[1, 0]]), torch.ones(2))
            value.backward()
            self.assertEqual(float(logits.grad[0, 1]), 0.)
            self.assertNotEqual(float(logits.grad[0, 0]), 0.)

    def test_all_unknown_and_invalid_observation(self):
        for loss in (masked_bce, weighted_masked_asl):
            logits = torch.randn(2, 18, requires_grad=True)
            value = loss(logits, torch.full_like(logits, float("nan")), torch.zeros_like(logits), torch.ones(18))
            value.backward()
            self.assertEqual(float(logits.grad.abs().sum()), 0.)
            with self.assertRaises(ValueError):
                loss(logits, torch.full_like(logits, 2), torch.ones_like(logits), torch.ones(18))

    def test_group_leakage_and_transitive_split(self):
        rows = [dict(id=str(i), group_id=str(i), participant_id="person" if i < 2 else str(i), duplicate_group="dup" if i in (1, 2) else str(i), fold=i + 1) for i in range(5)]
        with self.assertRaises(ValueError):
            validate_folds(rows)
        grouped = assign_folds(rows, count=2)
        self.assertEqual(len({row["fold"] for row in grouped[:3]}), 1)
        validate_folds(grouped)

    def test_metrics_ignore_unknown_and_undefined_ap(self):
        rows = [dict(targets=[1, 0] + [None] * 16), dict(targets=[0, 0] + [None] * 16)]
        scores = np.zeros((2, 18)); scores[0, 0] = .8
        first = metrics(rows, scores)
        scores[:, 2:] = 1
        self.assertEqual(first, metrics(rows, scores))
        self.assertEqual(first["observed_cells"], 4)
        self.assertEqual(first["macro_f1"], .5)
        self.assertEqual(first["macro_ap_labels"], 1)
        self.assertIsNone(first["per_label"][1]["average_precision"])

    def test_manifest_rejects_blanks_and_changed_ontology(self):
        with tempfile.TemporaryDirectory() as directory:
            path = synthetic_manifest(directory)
            payload = json.loads(path.read_text())
            payload["samples"][0]["targets"][0] = ""
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_manifest(path)
            payload["samples"][0]["targets"][0] = None
            payload["labels"][-1] = "red_tip"
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_real_feature_fit_reload_mask_and_leakage(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            path = synthetic_manifest(directory)
            config = default_config(); config.update(epochs=2, batch_size=4, loss="asl")
            output = Path(directory) / "run"
            torch.manual_seed(config["seed"])
            initial = make_model("features", 8)
            report = fit(path, output, config, heldout_fold=1)
            saved = read_checkpoint(output / "model.pt")
            self.assertTrue(torch.equal(saved["state_dict"]["weight"][-1], initial.weight[-1]))
            self.assertFalse(torch.equal(saved["state_dict"]["weight"][:-1], initial.weight[:-1]))
            measured = score(path, output / "model.pt", fold=1, evaluate=True)
            self.assertEqual(measured["macro_f1"], report["metrics"]["macro_f1"])
            self.assertIsNone(score(path, output / "model.pt", fold=1)["samples"][0]["scores"][-1])
            with self.assertRaises(ValueError):
                score(path, output / "model.pt", fold=2, evaluate=True)
            with self.assertRaises(FileExistsError):
                fit(path, output, config, heldout_fold=1)
            with self.assertRaises(ValueError):
                fit(path, Path(directory) / "leaked", config, heldout_fold=2, initial_checkpoint=output / "model.pt")
            raw = json.loads(path.read_text())
            x = np.array([row["features"] for row in raw["samples"] if row["fold"] != 1], dtype=np.float32)
            np.testing.assert_allclose(saved["config"]["mean"], x.mean(0))
            corrupt = copy.deepcopy(saved)
            corrupt["observed_per_label"] = [1]
            torch.save(corrupt, Path(directory) / "bad-counts.pt")
            with self.assertRaisesRegex(ValueError, "eighteen"):
                read_checkpoint(Path(directory) / "bad-counts.pt")
            corrupt = copy.deepcopy(saved)
            corrupt["config"]["scale"] = [0.] * 8
            torch.save(corrupt, Path(directory) / "bad-scale.pt")
            with self.assertRaisesRegex(ValueError, "scaling"):
                read_checkpoint(Path(directory) / "bad-scale.pt")
            for row in raw["samples"]:
                row["features"] = [1.]
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "Feature dimension"):
                score(path, output / "model.pt", fold=1)

    def test_convnext_freeze_boundary(self):
        torch.set_num_threads(2)
        net = make_model("roi_images", 0)
        set_mode(net, "roi_images", False)
        self.assertFalse(net.features.training)
        self.assertTrue(all(p.requires_grad == n.startswith("classifier.") for n, p in net.named_parameters()))
        set_mode(net, "roi_images", True)
        self.assertTrue(net.features[7].training)
        self.assertTrue(all(p.requires_grad == n.startswith(("classifier.", "features.6.", "features.7.")) for n, p in net.named_parameters()))

    def test_feature_initializer_rejected(self):
        with self.assertRaisesRegex(ValueError, "only valid for ROI"):
            make_model("features", 8, initializer="unused-imagenet.pt")

    def test_roi_hash_linkage_and_path_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = synthetic_manifest(directory, image_mode=True)
            payload = load_manifest(path)
            self.assertEqual(len(payload["samples"][0]["content_sha256"]), 64)
            (Path(directory) / "noise-4.png").write_bytes((Path(directory) / "noise-0.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "crosses folds"):
                load_manifest(path)
            loaded = load_manifest(path, require_folds=False)
            grouped = assign_folds(loaded["samples"], count=3)
            self.assertEqual(grouped[0]["fold"], grouped[4]["fold"])
            raw = json.loads(path.read_text())
            raw["samples"][0]["image"] = "../escape.png"
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "relative file"):
                load_manifest(path)

    def test_actual_convnext_frozen_and_adapted_updates(self):
        torch.set_num_threads(2)
        for adapt in (False, True):
            torch.manual_seed(9)
            net = make_model("roi_images", 0)
            set_mode(net, "roi_images", adapt)
            before = {key: value.clone() for key, value in net.state_dict().items()}
            optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.001)
            loss = masked_bce(net(torch.randn(2, 3, 32, 32)), torch.zeros(2, 18), torch.ones(2, 18), torch.ones(18))
            loss.backward(); optimizer.step()
            changed = [key for key, value in net.state_dict().items() if not torch.equal(value, before[key])]
            allowed = ("classifier.", "features.6.", "features.7.") if adapt else ("classifier.",)
            self.assertTrue(changed)
            self.assertTrue(all(key.startswith(allowed) for key in changed))
            self.assertTrue(any(key.startswith("classifier.") for key in changed))
            if adapt:
                self.assertTrue(any(key.startswith("features.6.") for key in changed))
                self.assertTrue(any(key.startswith("features.7.") for key in changed))


if __name__ == "__main__":
    unittest.main()
