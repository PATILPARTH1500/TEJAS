"""Tests for long-term space climate forecaster (10/50 yr) and live calibration inversion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tejas import climate, live


def test_solar_climate_quantiles_and_widening_uncertainty():
    path = Path("eval/solar_climate_forecast.json")
    assert path.exists(), "eval/solar_climate_forecast.json missing"
    rep = json.loads(path.read_text(encoding="utf-8"))

    fc = rep["forecast"]
    p05 = np.asarray(fc["ssn_p05"])
    p25 = np.asarray(fc["ssn_p25"])
    p50 = np.asarray(fc["ssn_p50"])
    p75 = np.asarray(fc["ssn_p75"])
    p95 = np.asarray(fc["ssn_p95"])

    # Strict quantile ordering at every forecast step
    assert np.all(p05 <= p25 + 1e-9)
    assert np.all(p25 <= p50 + 1e-9)
    assert np.all(p50 <= p75 + 1e-9)
    assert np.all(p75 <= p95 + 1e-9)

    # 50-year cumulative M+ flare forecast must exceed 10-year forecast
    assert rep["summary_50yr"]["expected_mplus_median"] > rep["summary_10yr"]["expected_mplus_median"]
    assert len(rep["cycles"]) >= 4

    # Uncertainty band should widen from near-term Cycle 25 to later cycles
    early_width = float(np.mean(p95[:8] - p05[:8]))
    late_width = float(np.mean(p95[-40:] - p05[-40:]))
    assert late_width > early_width


def test_hathaway_profile_peaks_at_amplitude():
    t = np.linspace(0, 11.0, 200)
    y = climate._hathaway(t, amp=180.0, period_yr=11.0)
    assert abs(float(np.max(y)) - 180.0) < 1.0
    assert float(y[0]) == 0.0


def test_live_calibration_inversion_is_monotone_and_positive():
    val = {
        "peak_calibration": {
            "slope": 0.7014,
            "intercept": -6.95,
            "hinge_log10_counts": 3.08,
            "high_slope": 0.9771,
        }
    }
    fluxes = np.array([1e-7, 1e-6, 1e-5, 1e-4])
    counts = live._invert_solexs_calibration(fluxes, val)
    assert np.all(counts > 0)
    assert np.all(np.diff(counts) > 0)


def test_cli_registers_live_and_climate():
    import main as tejas_main

    assert "live" in tejas_main.COMMANDS
    assert "climate" in tejas_main.COMMANDS


def test_sharp_horizon_timeline_schema():
    import pandas as pd

    p = Path("outputs/forecasting/sharp_horizon_timeline.parquet")
    if not p.exists():
        return
    df = pd.read_parquet(p)
    assert "time" in df.columns
    assert "p_6h" in df.columns and "p_12h" in df.columns
    for col in ("p_6h", "p_12h"):
        vals = df[col].dropna()
        assert len(vals) > 0
        assert ((vals >= 0.0) & (vals <= 1.0)).all()
