"""Unit tests for tejas.calibrate: nonlinear X-class recovery and chronological out-of-sample discipline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tejas.calibrate import apply_classification, fit_peak_calibration
from tejas.config import load_config
from tejas.goes import flux_to_class

REPO = Path(__file__).resolve().parent.parent


def _synthetic_compressed_flares(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """Synthetic flare catalog with realistic SoLEXS SDD2 high-flux dead-time compression."""
    rng = np.random.default_rng(seed)
    # Sample log10(flux) across B, C, M, X with enough X-class peaks to test saturation
    log_flux = np.concatenate([
        rng.uniform(-7.0, -6.0, size=n // 5),        # B
        rng.uniform(-6.0, -5.0, size=n // 2),        # C
        rng.uniform(-5.0, -4.0, size=n // 5),        # M
        rng.uniform(-4.0, -3.1, size=n - (n // 5 + n // 2 + n // 5)),  # X1..X8
    ])
    rng.shuffle(log_flux)
    flux = 10.0 ** log_flux

    # True linear counts proportional to flux^0.75, then dead-time saturation at ~30,000 counts
    true_counts = 10.0 ** (2.5 + 0.72 * (log_flux + 7.0))
    c_sat = 32000.0
    obs_counts = true_counts / (1.0 + true_counts / c_sat)
    obs_counts *= 10.0 ** rng.normal(0.0, 0.03, size=len(flux))

    times = pd.date_range("2024-03-01", periods=len(flux), freq="12h")
    classes = [flux_to_class(f) for f in flux]
    return pd.DataFrame({
        "flare_id": [f"SLX-{i + 1:04d}" for i in range(len(flux))],
        "peak_time": times,
        "peak_counts": obs_counts,
        "flux_goes": flux,
        "class_goes": classes,
    })


def test_nonlinear_calibration_beats_linear_on_compressed_x_flares():
    """Nonlinear calibration recovers dead-time-compressed X-class peaks far better than linear log-log."""
    df = _synthetic_compressed_flares(n=500, seed=123)
    cut = int(len(df) * 0.75)
    tr, te = df.iloc[:cut].copy(), df.iloc[cut:].copy()

    calib = fit_peak_calibration(tr)

    # Check monotonicity across observed count domain
    grid = np.geomspace(tr["peak_counts"].min(), tr["peak_counts"].max(), 200)
    pred_grid = calib.predict_flux(grid)
    assert np.all(np.isfinite(pred_grid))
    assert np.all(np.diff(pred_grid) >= -1e-12), "Calibration flux prediction must be monotone non-decreasing"

    # Compare against naive single linear log-log fit on the exact same train/test split
    x_tr = np.log10(tr["peak_counts"].to_numpy())
    y_tr = np.log10(tr["flux_goes"].to_numpy())
    lin_slope, lin_intercept = np.polyfit(x_tr, y_tr, 1)

    te_x_mask = te["flux_goes"] >= 1e-4
    assert te_x_mask.sum() >= 5

    log_true_x = np.log10(te.loc[te_x_mask, "flux_goes"].to_numpy())
    counts_x = te.loc[te_x_mask, "peak_counts"].to_numpy()

    pred_nl_x = np.log10(calib.predict_flux(counts_x))
    pred_lin_x = lin_intercept + lin_slope * np.log10(counts_x)

    rmse_nl = float(np.sqrt(np.mean((pred_nl_x - log_true_x) ** 2)))
    rmse_lin = float(np.sqrt(np.mean((pred_lin_x - log_true_x) ** 2)))
    assert rmse_nl < rmse_lin * 0.75, (
        f"Nonlinear calibration RMSE on X-flares ({rmse_nl:.4f}) should substantially beat linear ({rmse_lin:.4f})"
    )

    # Letter-class recall on held-out X-flares
    te_cls = apply_classification(te, calib, load_config())
    x_recall_nl = float((te_cls.loc[te_x_mask, "class_solexs"].str[0] == "X").mean())
    lin_x_classes = [flux_to_class(10.0 ** lf)[0] for lf in pred_lin_x]
    x_recall_lin = float(np.mean([c == "X" for c in lin_x_classes]))
    assert x_recall_nl >= 0.80, f"Expected >= 80% X-class recall, got {x_recall_nl:.2%}"
    assert x_recall_nl > x_recall_lin, (
        f"Nonlinear X-class recall ({x_recall_nl:.2%}) should beat linear ({x_recall_lin:.2%})"
    )


def test_out_of_sample_chronological_calibration_no_future_leakage():
    """Train-only calibration must produce identical test predictions regardless of future GOES values."""
    df = _synthetic_compressed_flares(n=300, seed=99)
    cut = int(len(df) * 0.75)
    tr = df.iloc[:cut].copy()
    te_orig = df.iloc[cut:].copy()
    te_pert = te_orig.copy()
    te_pert["flux_goes"] = te_pert["flux_goes"] * 100.0  # wild future truth perturbation

    calib = fit_peak_calibration(tr)
    res_orig = apply_classification(te_orig, calib, load_config())
    res_pert = apply_classification(te_pert, calib, load_config())

    np.testing.assert_allclose(res_orig["flux_pred"].to_numpy(), res_pert["flux_pred"].to_numpy(), rtol=0.0, atol=0.0)
    assert list(res_orig["class_solexs"]) == list(res_pert["class_solexs"])


def test_validation_json_reports_out_of_sample_and_per_class_recall():
    """Regenerated validation.json must include out-of-sample calibration and per-class breakdown."""
    val_path = REPO / "outputs" / "catalogs" / "validation.json"
    if not val_path.exists():
        return
    val = json.loads(val_path.read_text(encoding="utf-8"))
    # Must report out-of-sample metrics and per-class accuracy/recall (not only in-sample aggregate)
    has_oos = (
        "out_of_sample" in val
        or "calibration_out_of_sample" in val
        or "goes_letter_class_agreement_oos" in val
    )
    assert has_oos, "validation.json must report out-of-sample chronological calibration metrics"

    oos = (
        val.get("out_of_sample")
        or val.get("calibration_out_of_sample")
        or {}
    )
    if isinstance(oos, dict) and oos:
        has_per_class = any(
            k in oos for k in ("by_class_accuracy", "by_class_recall", "per_class_recall", "confusion_matrix")
        ) or any(k in val for k in ("by_class_accuracy", "by_class_recall", "confusion_matrix"))
        assert has_per_class, "validation.json must include per-class recall or confusion matrix"
