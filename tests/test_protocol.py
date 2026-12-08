from __future__ import annotations

import tempfile
import unittest
import io
from pathlib import Path

import numpy as np
import torch

from wm_surprise.common import CONDITIONS, Protocol, ROOT, file_hash, grouped_split, write_json
from wm_surprise.analysis import (analyze, fit_decoder, grouped_bootstrap_indices, select_units,
                                  threshold_for_fpr, validate_groups)
from wm_surprise.stimuli import generate_pair

torch.set_num_threads(1)


def fixture():
    rng = np.random.default_rng(1)
    ids = np.array([f"trajectory_{i}" for i in range(20)])
    split = np.repeat(grouped_split(ids, Protocol(trajectories=20)), 4)
    y = np.tile([0, 1, 0, 1], len(ids))
    return {"trajectory_id": np.repeat(ids, 4), "condition": np.tile(CONDITIONS, len(ids)),
            "split": split, "label": y, "color": np.tile([0, 0, 1, 1], len(ids)),
            "error": rng.normal(size=(len(y), 12)) + y[:, None]}


class ProtocolTests(unittest.TestCase):
    def test_archive_prefix_reads_actions_without_reading_pixels(self):
        import h5py
        from scripts.stream_action_stats import LazyArchiveFile
        contents = io.BytesIO()
        actions = np.arange(40, dtype=np.float32).reshape(20, 2)
        with h5py.File(contents, "w") as f:
            f.create_dataset("action", data=actions)
            f.create_dataset("pixels", data=np.zeros((2000, 1000), dtype=np.uint8))
        blob = contents.getvalue()
        with LazyArchiveFile(io.BytesIO(blob), len(blob), 128 * 1024) as virtual:
            with h5py.File(virtual, "r") as f:
                np.testing.assert_array_equal(f["action"][:], actions)
            self.assertLess(virtual.available, 128 * 1024)

    def test_group_split_and_leakage_guard(self):
        d = fixture()
        validate_groups(d)
        for split, n in [("train", 12), ("validation", 4), ("test", 4)]:
            self.assertEqual(len(np.unique(d["trajectory_id"][d["split"] == split])), n)
        d["split"][0] = "test" if d["split"][0] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_groups(d)

    def test_bootstrap_preserves_quartets_and_multiplicity(self):
        groups = np.repeat(["a", "b", "c"], 4)
        saw_duplicate = False
        for indices in grouped_bootstrap_indices(groups, 30, 7):
            self.assertEqual(len(indices), 12)
            for tid in np.unique(groups[indices]):
                selected = indices[groups[indices] == tid]
                original_rows = np.flatnonzero(groups == tid)
                counts = [int((selected == row).sum()) for row in original_rows]
                self.assertEqual(len(set(counts)), 1)
                saw_duplicate |= counts[0] > 1
        self.assertTrue(saw_duplicate)

    def test_validation_threshold_with_ties_and_small_samples(self):
        for values in [np.ones(20), np.arange(20), np.array([0, 0, 1, 1, 1])]:
            threshold = threshold_for_fpr(values, 0.1)
            self.assertLessEqual(np.mean(values > threshold), 0.1)

    def test_decoder_fit_and_selection_ignore_test_features_and_labels(self):
        data = fixture()
        protocol = Protocol(trajectories=20, pca_components=(None, 4), logistic_c=(0.1, 1.0))
        first, first_selection = fit_decoder(data, protocol)
        train = data["split"] == "train"
        np.testing.assert_allclose(first.named_steps["scale"].mean_, data["error"][train].mean(0))
        corrupted = {k: v.copy() for k, v in data.items()}
        corrupted["error"][data["split"] == "test"] = 1e9
        corrupted["label"][data["split"] == "test"] = 1 - corrupted["label"][data["split"] == "test"]
        second, second_selection = fit_decoder(corrupted, protocol)
        self.assertEqual(first_selection, second_selection)
        np.testing.assert_allclose(first.named_steps["logistic"].coef_, second.named_steps["logistic"].coef_)

    def test_invalid_protocol(self):
        with self.assertRaises(ValueError):
            Protocol(history=1)
        with self.assertRaises(ValueError):
            Protocol(jump_pixels=2)

    def test_example_unit_selection_ignores_test_activity(self):
        data = fixture()
        data["actual"] = np.zeros((80, 6, 12))
        data["event_activity"] = data["error"].copy()
        first = select_units(data, 4)
        data["event_activity"][data["split"] == "test"] = 1e10
        np.testing.assert_array_equal(first, select_units(data, 4))

    def test_statistical_pipeline_outputs_are_complete(self):
        # Synthetic numerical fixture tests the analysis machinery; no scientific result is saved.
        data = fixture()
        protocol = Protocol(trajectories=20, bootstrap_samples=10, pca_components=(None,), logistic_c=(1.0,))
        data["raw_mse"] = np.mean(data["error"]**2, axis=1)
        data["pixel_difference"] = np.linspace(0, 1, 80)
        data["actual"] = np.repeat(data["error"][:, None], 6, axis=1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "features.npz"
            np.savez_compressed(path, **data)
            write_json(path.with_suffix(".json"), {"phase": "smoke", "protocol": protocol.to_dict(), "feature_sha256": file_hash(path)})
            result = analyze(path, Path(temp) / "analysis")
            self.assertEqual(result["interpretation"], "integration check only")
            self.assertEqual(set(result["readouts"]), {"raw_mse", "vector_logistic", "pixel_difference"})
            for method in result["readouts"].values():
                for group in method["groups"].values():
                    self.assertEqual(len(group["auc_ci95"]), 2)
                    self.assertEqual(len(group["auc_difference_vs_raw_ci95"]), 2)
            self.assertTrue((Path(temp) / "analysis/roc_curves.pdf").exists())


class StimulusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = Protocol(trajectories=10)
        cls.pair = generate_pair(cls.protocol, 123456)

    def test_counterfactual_pairing_and_legal_jump(self):
        p = self.pair
        event = self.protocol.event_frame
        self.assertEqual(p["pixels"].shape, (4, 6, 224, 224, 3))
        np.testing.assert_array_equal(p["pixels"][0, :event], p["pixels"][1, :event])
        np.testing.assert_array_equal(p["states"][0], p["states"][2])
        np.testing.assert_array_equal(p["states"][1], p["states"][3])
        np.testing.assert_array_equal(p["raw_actions"].reshape(5, 10), p["actions"])
        self.assertGreater(p["jump_micro_displacement"], p["micro_bound"])
        self.assertGreater(p["jump_block_displacement"], p["block_bound"])
        self.assertLessEqual(np.linalg.norm(np.diff(p["states"][0], axis=0), axis=1).max(), p["micro_bound"] + 1e-4)

    def test_color_transform_is_identical_for_entire_clip(self):
        p = self.pair["pixels"]
        perm = list(self.protocol.color_permutation)
        np.testing.assert_array_equal(p[2], p[0][..., perm])
        np.testing.assert_array_equal(p[3], p[1][..., perm])

    def test_seed_reproducibility(self):
        other = generate_pair(self.protocol, 123456)
        for key in ("pixels", "states", "actions"):
            np.testing.assert_array_equal(self.pair[key], other[key])


@unittest.skipUnless((ROOT / "assets/action_stats.json").exists() and (ROOT / "assets/lewm-tworooms/weights.pt").exists(),
                     "Official weights/action statistics must be downloaded first")
class FrozenModelTests(unittest.TestCase):
    def test_target_pixels_cannot_leak_into_own_prediction(self):
        from wm_surprise.model import FrozenLeWM
        model = FrozenLeWM()
        self.assertTrue(all(not p.requires_grad for p in model.model.parameters()))
        self.assertFalse(model.model.training)
        pair = generate_pair(Protocol(trajectories=10), 123456)
        result = model.extract(pair["pixels"], pair["actions"], 3)
        changed = pair["pixels"].copy()
        changed[:, 3] = 0
        result_changed = model.extract(changed, pair["actions"], 3)
        np.testing.assert_allclose(result["predicted"][:, 0], result_changed["predicted"][:, 0], atol=1e-6)
        self.assertFalse(np.allclose(result["actual"][:, 3], result_changed["actual"][:, 3]))
        np.testing.assert_allclose(result["raw_mse"], np.mean(result["error"]**2, axis=1), rtol=1e-6)
        np.testing.assert_allclose(result["predicted"][0, 0], result["predicted"][1, 0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
