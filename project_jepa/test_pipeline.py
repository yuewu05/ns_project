import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate import GramPCA, align, evaluate, grouped, kinematics, metrics, normalize, ridge_path
from prepare import render, TIME


class PipelineTests(unittest.TestCase):
    def test_split(self):
        seen = []
        for tr, te in grouped(79, 17):
            self.assertFalse(set(tr) & set(te))
            seen.extend(te)
        self.assertEqual(sorted(seen), list(range(79)))

    def test_no_pca_leak(self):
        x = np.random.default_rng(17).normal(size=(13, 5, 8))
        train = np.arange(10)
        a = GramPCA(x).project(train)
        x[10:] *= 100
        b = GramPCA(x).project(train)
        np.testing.assert_allclose(np.abs(a[train]), np.abs(b[train]), atol=1e-7)

    def test_render_and_bounce(self):
        x = np.zeros((1,10,2))
        x[0,:,1] = np.arange(10)
        self.assertEqual(render(x[0]).shape, (10,256,256,3))
        with self.assertRaises(ValueError):
            render(np.zeros((20,2)))
        np.testing.assert_allclose(kinematics(x)[0,:2,2], [9.5, 7.5])

    def test_score(self):
        y = np.arange(40.).reshape(4,5,2)
        self.assertAlmostEqual(metrics(y,y,np.zeros_like(y))[0]["r2_clock"],1.)
        self.assertAlmostEqual(metrics(y,y*0,y*0)[0]["r2_clock"],0.)

    def test_wide_ridge_matches_direct_solution(self):
        rng = np.random.default_rng(7)
        x, y = rng.normal(size=(12,5,64)), rng.normal(size=(12,5,2))
        train, test = np.arange(9), np.arange(9,12)
        pred = next(ridge_path(x, y, train, test, [1.]))
        x = normalize(x, train)
        x -= x[train].mean(0)
        base = y[train].mean(0)
        a = x[train].reshape(-1,64)
        b = (y[train]-base).reshape(-1,2)
        w = np.linalg.solve(a.T @ a + np.eye(64), a.T @ b)
        np.testing.assert_allclose(pred, x[test] @ w + base, atol=1e-10)

    def test_end_to_end(self):
        rng = np.random.default_rng(717)
        n = 30
        z = rng.normal(size=(n,5,6))
        data = dict(ids=np.arange(n), time=TIME, neural=z[:,:,:2],
                    visible=rng.normal(size=(n,10,2)), future=np.repeat(z[:,:,:2],2,axis=1))
        features = dict(ids=data["ids"], time=TIME, encoder=rng.normal(size=z.shape),
                        prediction=z, visible_hash=np.array(hashlib.sha256(data["visible"].tobytes()).hexdigest()))
        with self.assertRaises(ValueError):
            align(data, dict(features, ids=data["ids"][::-1]))
        with self.assertRaises(ValueError):
            align(data, dict(features, visible_hash=np.array("wrong")))
        with tempfile.TemporaryDirectory(dir=".") as tmp, threadpool_limits(limits=1):
            root = Path(tmp)
            np.savez(root/"data.npz", **data)
            caches = [root/"jepa.npz", root/"r3m.npz"]
            for file in caches:
                np.savez(file, **features, model=file.stem)
            out = root/"test"
            evaluate(root/"data.npz", caches, out, seeds=(17,))
            with np.load(out/"oof_17.npz") as saved:
                mse = np.mean((saved["jepa_pred_neural"]-saved["true_neural"])**2)
                self.assertLess(mse, .001)
                np.testing.assert_allclose(saved["r3m_pred_y"], saved["jepa_pred_y"])
            with np.load(out/"paired_errors.npz") as gains:
                self.assertGreater(gains["jepa_pred_vs_jepa_last_neural"].mean(), .5)
                np.testing.assert_allclose(gains["jepa_pred_vs_r3m_pred_neural"],0)


if __name__ == "__main__":
    unittest.main()
