from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from wm_surprise.common import ROOT, read_json, write_json
from wm_surprise.runtime import RuntimeConfig, inference_metadata, resolve_device


class RuntimeTests(unittest.TestCase):
    def test_profiles_and_explicit_overrides(self):
        cuda = RuntimeConfig.load(ROOT / "configs/runtime/cuda.json")
        self.assertEqual(cuda.device, "cuda:0")
        self.assertEqual(cuda.batch_size, 16)
        overridden = RuntimeConfig.load(ROOT / "configs/runtime/cuda.json", device="cpu", batch_size=3, threads=1)
        self.assertEqual(overridden, RuntimeConfig("cpu", 3, 1))
        self.assertEqual(RuntimeConfig.load(ROOT / "configs/runtime/cpu.json"), RuntimeConfig())

    def test_invalid_runtime_settings_are_rejected(self):
        for bad in ({"batch_size": 0}, {"threads": -1}, {"device": "mps"}, {"device": "cuda:-1"},
                    {"batch_size": True}, {"device": "cpu:1"}):
            with self.assertRaises(ValueError):
                RuntimeConfig(**bad)
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "bad.json"
            write_json(config, {"jump_magnitudes": [0, 8, 16]})
            with self.assertRaisesRegex(ValueError, "Unknown runtime"):
                RuntimeConfig.load(config)

    def test_explicit_cuda_fails_without_silent_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA was requested"):
                resolve_device("cuda")
            self.assertEqual(str(resolve_device("auto")), "cpu")
        self.assertEqual(resolve_device(torch.device("cpu")), torch.device("cpu"))

    def test_cuda_device_selection_and_visibility(self):
        # Routing only; mocks do not stand in for successful CUDA computation.
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=2):
            self.assertEqual(str(resolve_device("cuda")), "cuda:0")
            self.assertEqual(str(resolve_device("cuda:1")), "cuda:1")
            self.assertEqual(str(resolve_device("auto")), "cuda:0")
            with self.assertRaisesRegex(ValueError, "2 visible"):
                resolve_device("cuda:2")

    def test_run_rejects_unavailable_gpu_before_writing_stimuli(self):
        from wm_surprise.cli import run
        with tempfile.TemporaryDirectory() as temp, patch("torch.cuda.is_available", return_value=False):
            output = Path(temp) / "run"
            with self.assertRaisesRegex(ValueError, "CUDA was requested"):
                run(ROOT / "configs/smoke.json", output, "smoke", "cuda:0", 8)
            self.assertFalse(output.exists())

    def test_cli_passes_profile_and_overrides_to_feature_extraction(self):
        from wm_surprise.cli import main
        command = ["run.py", "--threads", "1", "extract", "--dataset", "dummy-dataset", "--output", "dummy.npz",
                   "--runtime-config", str(ROOT / "configs/runtime/cuda.json"), "--device", "cpu", "--batch-size", "3"]
        with patch("sys.argv", command), patch("wm_surprise.features.extract_features") as extract:
            self.assertEqual(main(), 0)
            self.assertEqual(extract.call_args.args[2:], ("cpu", 3))

    def test_gpu_doctor_reports_missing_device(self):
        from wm_surprise.cli import doctor
        with tempfile.TemporaryDirectory() as temp, patch("torch.cuda.is_available", return_value=False):
            output = Path(temp) / "doctor.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(doctor(output, device="cuda:0"))
            report = read_json(output)
            self.assertFalse(report["ready"])
            self.assertEqual(report["requested_device"], "cuda:0")
            self.assertIn("CUDA was requested", report["checks"]["device_compute"])
            self.assertEqual(report["gpus"], [])

    def test_cpu_provenance_records_actual_settings(self):
        info = inference_metadata("cpu", 3)
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["batch_size"], 3)
        self.assertEqual(info["precision"], "float32")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware is unavailable")
    def test_real_cuda_tensor_computation(self):
        device = resolve_device("cuda:0")
        a = torch.ones((4, 4), device=device)
        self.assertTrue((a @ a).is_cuda)
        self.assertEqual((a @ a)[0, 0].item(), 4.0)


if __name__ == "__main__":
    unittest.main()
