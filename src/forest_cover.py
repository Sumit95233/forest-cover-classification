"""Core utilities for Forest Cover Type classification (Lodgepole Pine vs Other).

Designed to be imported both by analysis notebooks and automated tests without
requiring the full Kaggle CSV to be present at import time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COVER_TYPE = 2

COVER_TYPE_NAMES: dict[int, str] = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}

WILDERNESS_AREA_NAMES: dict[int, str] = {
    1: "Rawah",
    2: "Neota",
    3: "Comanche Peak",
    4: "Cache la Poudre",
}

QUANT_COLS: tuple[str, ...] = (
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
)


def resolve_data_path(base_dir: str | Path = ".") -> Path:
    """Locate covtype.csv cross-platform (supports both Data/ and data/)."""
    root = Path(base_dir)
    for rel in ("Data/covtype.csv", "data/covtype.csv"):
        candidate = root / rel
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"covtype.csv not found under {root / 'Data'} or {root / 'data'}. "
        "Download it from Kaggle/UCI and place it at Data/covtype.csv."
    )


def add_terrain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X enriched with ecologically grounded terrain interactions.

    All features are deterministic row-wise transforms, so they introduce zero
    target leakage and can be computed identically on train, validation, and test.
    """
    out = X.copy()
    h_hydro = out["Horizontal_Distance_To_Hydrology"].astype(np.float64)
    v_hydro = out["Vertical_Distance_To_Hydrology"].astype(np.float64)
    elev = out["Elevation"].astype(np.float64)
    road = out["Horizontal_Distance_To_Roadways"].astype(np.float64)
    fire = out["Horizontal_Distance_To_Fire_Points"].astype(np.float64)
    aspect_rad = np.deg2rad(out["Aspect"].astype(np.float64))
    slope = out["Slope"].astype(np.float64)
    hs9 = out["Hillshade_9am"].astype(np.float64)
    hs12 = out["Hillshade_Noon"].astype(np.float64)
    hs3 = out["Hillshade_3pm"].astype(np.float64)

    # Hydrology geometry & drainage gradient
    out["Hydro_Euclid_Dist"] = np.hypot(h_hydro, v_hydro)
    out["Hydro_Elevation"] = elev - v_hydro
    out["Hydro_Slope_Ratio"] = v_hydro / (h_hydro + 1.0)

    # Multi-landmark distance interactions (classic topographic signals)
    out["Hydro_Road_Sum"] = h_hydro + road
    out["Hydro_Road_Diff"] = h_hydro - road
    out["Hydro_Fire_Sum"] = h_hydro + fire
    out["Hydro_Fire_Diff"] = h_hydro - fire
    out["Road_Fire_Sum"] = road + fire
    out["Road_Fire_Diff"] = road - fire

    # Circular aspect encoding & solar/snowpack proxies
    out["Aspect_Sin"] = np.sin(aspect_rad)
    out["Aspect_Cos"] = np.cos(aspect_rad)
    out["Northness"] = slope * out["Aspect_Cos"]
    out["Eastness"] = slope * out["Aspect_Sin"]

    # Daily insolation summary
    out["Hillshade_Mean"] = (hs9 + hs12 + hs3) / 3.0
    out["Hillshade_Range"] = np.maximum.reduce([hs9, hs12, hs3]) - np.minimum.reduce(
        [hs9, hs12, hs3]
    )
    out["Hillshade_AM_PM_Diff"] = hs9 - hs3
    return out


def build_preprocessor(
    quant_cols: Sequence[str],
    binary_cols: Sequence[str],
) -> ColumnTransformer:
    """Standardize quantitative columns (fit on train only) and pass binary indicators."""
    return ColumnTransformer(
        [
            ("quant", StandardScaler(), list(quant_cols)),
            ("bin", "passthrough", list(binary_cols)),
        ]
    )


def make_stratified_split(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Create a reproducible stratified train/validation/test split."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1.")

    n_total = len(X)
    n_train = int(round(n_total * train_frac))
    n_val = int(round(n_total * val_frac))
    n_holdout = n_total - n_train
    n_test = n_holdout - n_val

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=n_holdout, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp,
        y_tmp,
        test_size=n_test,
        stratify=y_tmp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute threshold-based and probability-quality metrics for binary classification."""
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    if yt.shape != p.shape:
        raise ValueError("y_true and y_prob must have identical shapes.")

    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(yt) if len(yt) > 0 else 0.0

    p_clipped = np.clip(p, 1e-15, 1.0 - 1e-15)
    has_both = len(np.unique(yt)) == 2
    return {
        "threshold": float(threshold),
        "log_loss": float(log_loss(yt, p_clipped, labels=[0, 1])),
        "brier": float(brier_score_loss(yt, p)),
        "roc_auc": float(roc_auc_score(yt, p)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(yt, p)) if has_both else float("nan"),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def threshold_sweep(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, and flagged share across candidate thresholds."""
    if thresholds is None:
        thresholds = [round(0.1 * i, 1) for i in range(1, 10)]
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    rows = []
    for t in thresholds:
        m = binary_metrics(yt, p, threshold=float(t))
        rows.append(
            {
                "threshold": float(t),
                "precision": m["precision"],
                "recall": m["recall"],
                "F1": m["f1"],
                "flagged_rate": float((p >= t).mean()),
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
            }
        )
    return pd.DataFrame(rows)


def pick_best_threshold(table: pd.DataFrame, metric_col: str = "F1") -> tuple[float, float, int]:
    """Select the threshold maximizing metric_col.

    Tie-breaking rule: highest metric -> closest to 0.5 -> lower threshold.
    """
    best = float(table[metric_col].max())
    tied = table[np.isclose(table[metric_col], best, rtol=0.0, atol=1e-12)].copy()
    tied["dist"] = (tied["threshold"] - 0.5).abs().round(9)
    tied = tied.sort_values(["dist", "threshold"], ascending=[True, True])
    return float(tied.iloc[0]["threshold"]), best, int(len(tied))


def compute_ece(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability summary."""
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    n_total = len(yt)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(yt[mask].mean())
        gap = abs(acc - conf)
        ece += (cnt / n_total) * gap
        rows.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "mean_prob": conf,
                "observed_rate": acc,
                "abs_gap": gap,
            }
        )
    return float(ece), pd.DataFrame(rows)


def visit_budget_curve(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00),
) -> pd.DataFrame:
    """Measure survey efficiency if the field team visits only the top-ranked plots."""
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    y_sorted = yt[order]
    total_pos = int(yt.sum())
    base_rate = float(yt.mean()) if len(yt) > 0 else 0.0
    n_total = len(yt)

    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * n_total)))
        k = min(k, n_total)
        hits = int(y_sorted[:k].sum())
        prec_k = hits / k
        rec_k = hits / total_pos if total_pos > 0 else 0.0
        lift_k = prec_k / base_rate if base_rate > 0 else 0.0
        rows.append(
            {
                "visit_fraction": float(frac),
                "plots_visited": k,
                "pine_found": hits,
                "precision_at_k": float(prec_k),
                "recall_at_k": float(rec_k),
                "lift_at_k": float(lift_k),
                "min_prob_visited": float(p[order[k - 1]]),
            }
        )
    return pd.DataFrame(rows)


def cost_optimal_threshold(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    fp_cost: float,
    fn_cost: float,
    thresholds: Iterable[float] | None = None,
) -> tuple[float, float]:
    """Return the threshold minimizing average cost (fp_cost * FP + fn_cost * FN) / n."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    best_t, best_cost = 0.5, float("inf")
    for t in thresholds:
        flagged = p >= t
        fp = int(np.sum(flagged & (yt == 0)))
        fn = int(np.sum(~flagged & (yt == 1)))
        cost = (fp_cost * fp + fn_cost * fn) / len(yt)
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t, float(best_cost)


def fit_elevation_band_baseline(
    elevation_train: Sequence[float] | np.ndarray,
    y_train: Sequence[int] | np.ndarray,
    step: int = 50,
) -> dict[str, float]:
    """Fit a simple one-feature forestry rule: flag plots inside [low, high] metres.

    The band bounds are chosen purely on training data to maximize F1.
    """
    elev = np.asarray(elevation_train, dtype=np.float64)
    yt = np.asarray(y_train, dtype=int)
    lo_min = int(np.floor(elev.min() / step) * step)
    hi_max = int(np.ceil(elev.max() / step) * step)
    grid = np.arange(lo_min, hi_max + step, step)
    total_pos = int(yt.sum())

    # Histogram trick makes exact optimal contiguous-band search O(B^2) in milliseconds.
    bin_idx = np.clip(((elev - lo_min) // step).astype(int), 0, len(grid) - 2)
    n_bins = len(grid) - 1
    pos_counts = np.bincount(bin_idx, weights=yt, minlength=n_bins)
    tot_counts = np.bincount(bin_idx, minlength=n_bins)
    pos_pref = np.concatenate(([0.0], np.cumsum(pos_counts)))
    tot_pref = np.concatenate(([0.0], np.cumsum(tot_counts)))

    best_f1, best_lo, best_hi = -1.0, float(grid[0]), float(grid[-1])
    for i in range(n_bins):
        tp = pos_pref[i + 1 :] - pos_pref[i]
        pred_pos = tot_pref[i + 1 :] - tot_pref[i]
        denom = pred_pos + total_pos
        f1 = np.where(denom > 0, 2.0 * tp / denom, 0.0)
        j = int(np.argmax(f1))
        if float(f1[j]) > best_f1:
            best_f1 = float(f1[j])
            best_lo = float(grid[i])
            best_hi = float(grid[i + 1 + j])

    return {"low_m": best_lo, "high_m": best_hi, "train_f1": best_f1}


def predict_elevation_band(
    elevation: Sequence[float] | np.ndarray,
    band: Mapping[str, float],
) -> np.ndarray:
    """Apply a fitted elevation-band rule."""
    elev = np.asarray(elevation, dtype=np.float64)
    return ((elev >= band["low_m"]) & (elev <= band["high_m"])).astype(int)
