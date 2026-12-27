"""Unit tests for Part 1 theory math and reusable pipeline utilities.

Runs entirely on synthetic arrays with zero external dataset dependencies.
"""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.forest_cover import (
    QUANT_COLS,
    add_terrain_features,
    binary_metrics,
    compute_ece,
    cost_optimal_threshold,
    fit_elevation_band_baseline,
    make_stratified_split,
    pick_best_threshold,
    predict_elevation_band,
    threshold_sweep,
    visit_budget_curve,
)


def _sigmoid(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-s))


class TestTheoryDerivations(unittest.TestCase):
    """Exact verification of Q6-Q9 closed-form solutions on the 4-plot toy dataset."""

    def setUp(self) -> None:
        self.x = np.array([-2.0, -1.0, 1.0, 2.0])
        self.y = np.array([0.0, 1.0, 0.0, 1.0])

    def test_q6_q7_ols_and_ridge_closed_form(self) -> None:
        n = len(self.x)
        prev_w = float("inf")
        for lam in (0.0, 1.0, 10.0, 100.0):
            b = 0.5
            w = 1.0 / (10.0 + 4.0 * lam)
            r = (b + w * self.x) - self.y
            db = np.sum(r) / n
            dw = np.sum(r * self.x) / n + lam * w
            self.assertAlmostEqual(db, 0.0, places=12)
            self.assertAlmostEqual(dw, 0.0, places=12)
            self.assertLess(w, prev_w)
            prev_w = w

    def test_q8_logistic_gradient_and_finite_diff(self) -> None:
        b0, w0, lr = 0.0, 1.0, 0.5
        def loss(b: float, w: float) -> float:
            p = _sigmoid(b + w * self.x)
            return float(np.mean(-self.y * np.log(p) - (1 - self.y) * np.log(1 - p)))

        g = _sigmoid(b0 + w0 * self.x) - self.y
        gb, gw = float(g.mean()), float((g * self.x).mean())
        eps = 1e-6
        num_gw = (loss(b0, w0 + eps) - loss(b0, w0 - eps)) / (2 * eps)
        self.assertAlmostEqual(gb, 0.0, places=12)
        self.assertAlmostEqual(gw, 0.24632637, places=7)
        self.assertAlmostEqual(gw, num_gw, places=9)
        self.assertLess(loss(b0 - lr * gb, w0 - lr * gw), loss(b0, w0))

    def test_q9_xgboost_leaf_weight_gain_and_update(self) -> None:
        p0 = np.full(4, 0.5)
        g0 = p0 - self.y
        h0 = p0 * (1.0 - p0)
        lam, eta = 1.0, 0.5
        left = self.x < -1.5
        GL, HL = float(g0[left].sum()), float(h0[left].sum())
        GR, HR = float(g0[~left].sum()), float(h0[~left].sum())
        G, H = float(g0.sum()), float(h0.sum())

        vL, vR = -GL / (HL + lam), -GR / (HR + lam)
        gain_g0 = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - G**2 / (H + lam))
        self.assertAlmostEqual(vL, -0.4, places=12)
        self.assertAlmostEqual(vR, 2.0 / 7.0, places=12)
        self.assertAlmostEqual(gain_g0, 6.0 / 35.0, places=12)
        self.assertLess(gain_g0 - 0.2, 0.0)  # gamma=0.2 prunes the split

        raw = np.where(left, eta * vL, eta * vR)
        probs = _sigmoid(raw)
        self.assertAlmostEqual(float(probs[0]), 0.450166, places=5)
        self.assertAlmostEqual(float(probs[1]), 0.535654, places=5)


class TestFeatureEngineeringAndSplit(unittest.TestCase):
    def _synthetic_df(self, n: int = 200) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        data = {
            "Elevation": rng.integers(2000, 3600, size=n),
            "Aspect": rng.integers(0, 361, size=n),
            "Slope": rng.integers(0, 45, size=n),
            "Horizontal_Distance_To_Hydrology": rng.integers(0, 800, size=n),
            "Vertical_Distance_To_Hydrology": rng.integers(-100, 200, size=n),
            "Horizontal_Distance_To_Roadways": rng.integers(0, 5000, size=n),
            "Hillshade_9am": rng.integers(100, 255, size=n),
            "Hillshade_Noon": rng.integers(150, 255, size=n),
            "Hillshade_3pm": rng.integers(50, 255, size=n),
            "Horizontal_Distance_To_Fire_Points": rng.integers(0, 5000, size=n),
        }
        return pd.DataFrame(data)

    def test_add_terrain_features_integrity(self) -> None:
        raw = self._synthetic_df(120)
        original_cols = list(raw.columns)
        feat = add_terrain_features(raw)

        self.assertEqual(list(raw.columns), original_cols)  # no mutation
        self.assertEqual(feat.isna().sum().sum(), 0)
        self.assertEqual(len(feat.columns), len(QUANT_COLS) + 16)
        np.testing.assert_allclose(feat["Aspect_Sin"] ** 2 + feat["Aspect_Cos"] ** 2, 1.0, atol=1e-12)
        self.assertTrue((feat["Hydro_Euclid_Dist"] >= feat["Horizontal_Distance_To_Hydrology"]).all())
        self.assertTrue((feat["Hillshade_Range"] >= 0).all())

    def test_stratified_split_no_overlap_and_ratios(self) -> None:
        X = self._synthetic_df(400)
        y = np.array([0] * 200 + [1] * 200)
        X_tr, X_va, X_te, y_tr, y_va, y_te = make_stratified_split(X, y, 0.70, 0.15, random_state=42)
        self.assertEqual((len(X_tr), len(X_va), len(X_te)), (280, 60, 60))
        self.assertEqual(len(set(X_tr.index) & set(X_va.index)), 0)
        self.assertEqual(len(set(X_tr.index) & set(X_te.index)), 0)
        self.assertEqual(len(set(X_va.index) & set(X_te.index)), 0)
        for part in (y_tr, y_va, y_te):
            self.assertAlmostEqual(float(np.mean(part)), 0.5, places=2)


class TestMetricsAndBaselines(unittest.TestCase):
    def test_pick_best_threshold_tie_breaking(self) -> None:
        # Equidistant tie around 0.5 (0.4 and 0.6) -> pick lower threshold (0.4)
        tab_eq = pd.DataFrame({"threshold": [0.3, 0.4, 0.6], "F1": [0.7, 0.8, 0.8]})
        t, best, n_tied = pick_best_threshold(tab_eq)
        self.assertEqual((t, best, n_tied), (0.4, 0.8, 2))

        # Closer to 0.5 wins over lower threshold
        tab_close = pd.DataFrame({"threshold": [0.2, 0.45, 0.7], "F1": [0.85, 0.85, 0.6]})
        t2, _, _ = pick_best_threshold(tab_close)
        self.assertEqual(t2, 0.45)

    def test_binary_metrics_empty_flag_edge_case(self) -> None:
        m = binary_metrics([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4], threshold=0.9)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (0, 0, 2, 2))
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (0.0, 0.0, 0.0))

    def test_threshold_sweep_and_ece(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        tab = threshold_sweep(y, p, [0.3, 0.5, 0.7])
        self.assertTrue((tab["F1"] == 1.0).all())
        ece, bins = compute_ece(y, p, n_bins=5)
        self.assertAlmostEqual(ece, 0.0, places=12)
        self.assertEqual(int(bins["count"].sum()), 4)

    def test_visit_budget_and_cost_threshold(self) -> None:
        y = np.array([1, 1, 1, 0, 0, 0])
        p = np.array([0.95, 0.85, 0.70, 0.40, 0.20, 0.05])
        vc = visit_budget_curve(y, p, [0.5, 1.0])
        self.assertAlmostEqual(float(vc.loc[0, "precision_at_k"]), 1.0)
        self.assertAlmostEqual(float(vc.loc[0, "lift_at_k"]), 2.0)
        self.assertAlmostEqual(float(vc.loc[1, "lift_at_k"]), 1.0)

        y_amb = np.array([0, 0, 1, 0, 1, 1, 0, 1])
        p_amb = np.array([0.1, 0.3, 0.35, 0.45, 0.55, 0.65, 0.72, 0.90])
        t_fp_heavy, _ = cost_optimal_threshold(y_amb, p_amb, fp_cost=5.0, fn_cost=1.0)
        t_fn_heavy, _ = cost_optimal_threshold(y_amb, p_amb, fp_cost=1.0, fn_cost=5.0)
        self.assertGreaterEqual(t_fp_heavy, t_fn_heavy)

    def test_elevation_band_baseline(self) -> None:
        elev = np.array([2100, 2200, 2700, 2800, 2900, 3000, 3400, 3500])
        y = np.array([0, 0, 1, 1, 1, 1, 0, 0])
        band = fit_elevation_band_baseline(elev, y, step=100)
        preds = predict_elevation_band(elev, band)
        np.testing.assert_array_equal(preds, y)
        self.assertAlmostEqual(band["train_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
