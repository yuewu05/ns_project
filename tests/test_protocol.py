from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wm_surprise.common import Protocol, ROOT, file_hash, grouped_split, write_json
from wm_surprise.analysis import analyze, benjamini_hochberg, build_index, fit_decoder, signflip_pvalues
from wm_surprise.detection import (auc, fit_weibull, grouped_bootstrap, threshold_for_fpr, weibull)
from wm_surprise.information import (binary_information, binned_information, fisher_independent,
                                     fisher_population, fisher_scalar)
from wm_surprise.stimuli import generate_trajectory

torch.set_num_threads(1)
SMALL = dict(trajectories=20, bootstrap_samples=10, pca_components=(None,), logistic_c=(1.0,),
             fisher_pca_components=(2, 3), mi_shuffles=10, unit_permutations=500)


def fixture(seed=1, n_trajectories=20):
    """Synthetic features with the real layout: trajectories x 2 colors x 5 magnitudes, 12 error units."""
    protocol = Protocol(**{**SMALL, "trajectories": n_trajectories})
    rng = np.random.default_rng(seed)
    ids = np.array([f"trajectory_{i:02d}" for i in range(n_trajectories)])
    split = grouped_split(ids, protocol)
    rows = [(t, s, c, m) for t, s in zip(ids, split) for c, m in protocol.versions()]
    tid, spl, color, mag = (np.array(v) for v in zip(*rows))
    n, d, tp = len(rows), 12, protocol.frames - protocol.history
    error = rng.normal(size=(n, d))
    error[:, :3] += (mag[:, None] / 16.0)            # anomaly units
    error[:, 3:5] += 1.5 * color[:, None]             # color units
    timecourse = rng.normal(size=(n, tp, d))
    timecourse[:, protocol.event_frame - protocol.history] = error
    return protocol, {"trajectory_id": tid, "split": spl, "color": color.astype(np.int8),
                      "magnitude": mag.astype(np.float32), "label": (mag > 0).astype(np.int8), "error": error,
                      "error_timecourse": timecourse, "raw_mse": np.mean(error**2, 1),
                      "raw_mse_timecourse": np.mean(timecourse**2, -1),
                      "pixel_difference": 0.01 * mag + rng.normal(scale=0.05, size=n)}


def write_fixture(directory, protocol, data):
    path = Path(directory) / "features.npz"
    np.savez_compressed(path, **data)
    write_json(path.with_suffix(".json"), {"phase": "smoke", "protocol": protocol.to_dict(), "feature_sha256": file_hash(path)})
    return path


class InformationTests(unittest.TestCase):
    def test_binary_information_matches_entropy_difference(self):
        # Counts from a 2x2 stimulus/response table: rows S = 0, 1; columns R = 0, 1.
        counts = np.array([[49010, 990], [48067, 2033]])
        s = np.repeat([0, 0, 1, 1], counts.ravel())
        r = np.repeat([0, 1, 0, 1], counts.ravel())
        result = binary_information(s, r)
        self.assertAlmostEqual(result["I"], result["I_check"], places=12)
        self.assertAlmostEqual(result["I"], 0.0027126, places=6)
        self.assertAlmostEqual(binary_information([0, 0, 1, 1], [0, 0, 1, 1])["I"], 1.0)

    def test_binned_information_shuffle_correction(self):
        rng = np.random.default_rng(0)
        s = np.repeat([0, 1], 200)
        noise = binned_information(rng.normal(size=400), s, 8, 100, rng)
        self.assertLess(abs(noise["corrected"]), 0.03)
        self.assertGreater(noise["plug_in"], noise["corrected"])
        separated = binned_information(s + 0.01 * rng.normal(size=400), s, 8, 100, rng)
        self.assertGreater(separated["corrected"], 0.95)
        columns = binned_information(np.c_[s, rng.normal(size=400)], s, 8, 20, rng)
        self.assertEqual(columns["corrected"].shape, (2,))

    def test_fisher_information_bias_correction(self):
        rng = np.random.default_rng(3)
        sigma = np.array([[1.0, 0.5, 0], [0.5, 1.0, 0.2], [0, 0.2, 2.0]])
        shift, delta = np.array([0.3, -0.1, 0.4]), 2.0
        truth = shift @ np.linalg.solve(sigma, shift) / delta**2
        x0 = rng.multivariate_normal(np.zeros(3), sigma, size=4000)
        x1 = rng.multivariate_normal(shift, sigma, size=4000)
        self.assertAlmostEqual(fisher_population(x0, x1, delta)["corrected"], truth, delta=0.1 * truth)
        independent = sum(shift**2 / np.diag(sigma)) / delta**2
        self.assertAlmostEqual(fisher_independent(x0, x1, delta), independent, delta=0.1 * independent)
        small = [fisher_population(rng.multivariate_normal(np.zeros(3), sigma, 20),
                                   rng.multivariate_normal(shift, sigma, 20), delta) for _ in range(300)]
        self.assertGreater(np.mean([v["naive"] for v in small]), np.mean([v["corrected"] for v in small]))
        self.assertTrue(np.isnan(fisher_scalar([1.0], [2.0], 1.0)["corrected"]))


class DetectionTests(unittest.TestCase):
    def test_validation_threshold_with_ties_and_small_samples(self):
        for values in [np.ones(20), np.arange(20), np.array([0, 0, 1, 1, 1])]:
            self.assertLessEqual(np.mean(values > threshold_for_fpr(values, 0.1)), 0.1)

    def test_weibull_fit_recovers_parameters(self):
        mags = np.array([8.0, 16.0, 32.0, 64.0])
        fit = fit_weibull(mags, weibull(mags, 20.0, 1.7))
        self.assertAlmostEqual(fit["alpha"], 20.0, places=2)
        self.assertAlmostEqual(fit["beta"], 1.7, places=2)
        self.assertAlmostEqual(auc([0, 1], [2, 3]), 1.0)

    def test_grouped_bootstrap_resamples_whole_trajectories(self):
        draws = list(grouped_bootstrap(5, 50, 7))
        self.assertTrue(all(len(d) == 5 and d.min() >= 0 and d.max() < 5 for d in draws))
        self.assertTrue(any(len(np.unique(d)) < 5 for d in draws))

    def test_multiple_comparison_helpers(self):
        rng = np.random.default_rng(0)
        p = signflip_pvalues(np.c_[rng.normal(size=40), rng.normal(3, 1, size=40)], 500, rng)
        self.assertGreater(p[0], 0.01)
        self.assertLess(p[1], 0.01)
        np.testing.assert_allclose(benjamini_hochberg([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])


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

    def test_invalid_protocol(self):
        for bad in (dict(history=1), dict(jump_magnitudes=(8, 16, 32)), dict(jump_magnitudes=(0, 16, 8)),
                    dict(jump_magnitudes=(0, 8)), dict(event_frame=9)):
            with self.assertRaises(ValueError):
                Protocol(**bad)

    def test_index_split_and_leakage_guard(self):
        protocol, data = fixture()
        ids, index, splits = build_index(data, protocol)
        self.assertEqual(index.shape, (20, 2, 5))
        self.assertEqual([int((splits == s).sum()) for s in ("train", "validation", "test")], [12, 4, 4])
        data["split"][index[0, 1, 2]] = "test" if splits[0] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "leakage"):
            build_index(data, protocol)
        _, data = fixture()
        data["label"][index[0, 0, 0]] = 1
        with self.assertRaisesRegex(ValueError, "label"):
            build_index(data, protocol)

    def test_decoder_fit_and_selection_ignore_test_features_and_labels(self):
        protocol, data = fixture()
        ids, index, splits = build_index(data, protocol)
        first, first_selection = fit_decoder(data, index, splits, protocol)
        test_rows = index[splits == "test"].ravel()
        data["error"][test_rows] = 1e9
        second, second_selection = fit_decoder(data, index, splits, protocol)
        self.assertEqual(first_selection, second_selection)
        np.testing.assert_allclose(first.named_steps["logistic"].coef_, second.named_steps["logistic"].coef_)

    def test_analysis_pipeline_outputs_and_train_only_choices(self):
        # Synthetic numerical fixture tests the analysis machinery; no scientific result is saved.
        # 60 trajectories leave 12 for test, enough for the sign-flip test to reach FDR significance.
        protocol, data = fixture(n_trajectories=60)
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "a").mkdir()
            result = analyze(write_fixture(Path(temp) / "a", protocol, data), Path(temp) / "a/analysis")
            self.assertEqual(result["interpretation"], "integration check only")
            estimates = result["estimates"]
            for key in ("detection/auc/population/original/m=64", "information/binary_I/total/recolored/m=8",
                        "information/color_binned_I/total", "fisher/population/original/32-64",
                        "fisher/efficiency/original/32-64", "neurometric/alpha/total/original"):
                self.assertIn(key, estimates)
                self.assertEqual(len(estimates[key]["ci95"]), 2)
            self.assertGreater(estimates["detection/auc/population/original/m=64"]["value"], 0.9)
            self.assertGreater(result["units"]["category_counts"].get("anomaly_selective", 0), 0)
            for name in ("response_timecourse", "tuning_selectivity", "information", "fisher_information", "detection"):
                self.assertTrue((Path(temp) / f"a/analysis/{name}.pdf").exists(), name)
            # Corrupting test data must not change anything chosen on train or validation.
            _, ids_index, splits = build_index(data, protocol)
            changed = {k: v.copy() for k, v in data.items()}
            changed["error"][ids_index[splits == "test"].ravel()] *= -3
            (Path(temp) / "b").mkdir()
            other = analyze(write_fixture(Path(temp) / "b", protocol, changed), Path(temp) / "b/analysis")
            for key in ("decoder_selection", "thresholds", "fisher_information"):
                self.assertEqual(result[key], other[key])
            self.assertEqual(result["units"]["example_units"], other["units"]["example_units"])
            self.assertEqual(result["units"]["best_unit"], other["units"]["best_unit"])


class StimulusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = Protocol(trajectories=10)
        cls.clip = generate_trajectory(cls.protocol, 123456)

    def test_versions_are_paired_until_the_event(self):
        p, event = self.clip, self.protocol.event_frame
        self.assertEqual(p["pixels"].shape, (10, 9, 224, 224, 3))
        np.testing.assert_array_equal(p["color"], [0] * 5 + [1] * 5)
        np.testing.assert_array_equal(p["magnitude"], list(self.protocol.magnitudes) * 2)
        for v in range(1, 5):
            np.testing.assert_array_equal(p["pixels"][0, :event], p["pixels"][v, :event])
        np.testing.assert_array_equal(p["raw_actions"].reshape(8, 10), p["actions"])
        normal = p["micro_states"][0]
        self.assertLessEqual(np.linalg.norm(np.diff(normal, axis=0), axis=1).max(), p["micro_bound"] + 1e-4)

    def test_jump_moves_the_object_by_the_requested_magnitude(self):
        step = self.protocol.event_frame * self.protocol.frame_skip
        offsets = np.linalg.norm(self.clip["micro_states"][:5, step] - self.clip["expected_event_position"], axis=1)
        np.testing.assert_allclose(offsets, self.protocol.magnitudes, atol=1e-3)
        self.assertTrue(np.all(np.diff(offsets) > 0))

    def test_color_transform_is_identical_for_entire_clip(self):
        p, perm = self.clip["pixels"], list(self.protocol.color_permutation)
        np.testing.assert_array_equal(p[5:], p[:5][..., perm])
        np.testing.assert_array_equal(self.clip["micro_states"][5:], self.clip["micro_states"][:5])

    def test_seed_reproducibility(self):
        other = generate_trajectory(self.protocol, 123456)
        for key in ("pixels", "micro_states", "actions", "jump_angle"):
            np.testing.assert_array_equal(self.clip[key], other[key])


@unittest.skipUnless((ROOT / "assets/action_stats.json").exists() and (ROOT / "assets/lewm-tworooms/weights.pt").exists(),
                     "Official weights/action statistics must be downloaded first")
class FrozenModelTests(unittest.TestCase):
    def test_target_pixels_cannot_leak_into_own_prediction(self):
        from wm_surprise.model import FrozenLeWM
        model = FrozenLeWM()
        self.assertTrue(all(not p.requires_grad for p in model.model.parameters()))
        self.assertFalse(model.model.training)
        protocol = Protocol(trajectories=10)
        clip = generate_trajectory(protocol, 123456)
        event = protocol.event_frame
        result = model.extract(clip["pixels"], clip["actions"], event)
        changed = clip["pixels"].copy()
        changed[:, event] = 0
        result_changed = model.extract(changed, clip["actions"], event)
        np.testing.assert_allclose(result["predicted"][:, event - 3], result_changed["predicted"][:, event - 3], atol=1e-6)
        self.assertFalse(np.allclose(result["actual"][:, event], result_changed["actual"][:, event]))
        np.testing.assert_allclose(result["raw_mse"], np.mean(result["error"]**2, axis=1), rtol=1e-6)
        # Versions share context before the event, so their event predictions are identical.
        np.testing.assert_allclose(result["predicted"][0, event - 3], result["predicted"][4, event - 3], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
