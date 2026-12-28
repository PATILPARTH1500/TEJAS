"""Unit tests for tejas.detection: causality, Poisson S/N scaling, quantile config, and gap handling."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest

from tejas.config import Config, load_config
from tejas.detection import annotate, detect_events


def _make_cfg(**det_overrides) -> Config:
    base = load_config()
    data = copy.deepcopy(base._data)
    data["detection"].update(det_overrides)
    return Config(data)


def test_strict_causality_perturbation():
    """Perturbing counts[t > t0] by +1e6 MUST produce 0.0 change at t <= t0."""
    rng = np.random.default_rng(7)
    n = 3600
    t = pd.date_range("2025-01-01 00:00:00", periods=n, freq="1s")
    counts = rng.poisson(120, size=n).astype("float64")
    # Add a mild early signal so background/smooth are nontrivial
    counts[400:500] += 80.0

    cfg = _make_cfg(smooth_window_s=15, background_window_s=600, background_quantile=0.10)
    df_orig = pd.DataFrame({"time": t, "counts": counts.copy()})
    ann_orig = annotate(df_orig, cfg, cadence_s=1)

    # Check warm-up point, mid-window point, and post-warmup steady-state point
    for t0 in (10, 120, 1800):
        c_pert = counts.copy()
        c_pert[t0 + 1 :] += 1e6
        df_pert = pd.DataFrame({"time": t, "counts": c_pert})
        ann_pert = annotate(df_pert, cfg, cadence_s=1)

        for col in ("smooth", "background", "significance"):
            orig_slice = ann_orig[col].iloc[: t0 + 1].to_numpy()
            pert_slice = ann_pert[col].iloc[: t0 + 1].to_numpy()
            np.testing.assert_allclose(
                pert_slice,
                orig_slice,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
                err_msg=f"Future perturbation leaked into {col} at t <= {t0}",
            )


def test_poisson_sn_scaling_with_smooth_window():
    """Averaging over smooth_n bins reduces Poisson std error by sqrt(smooth_n)."""
    n = 2400
    t = pd.date_range("2025-02-01 00:00:00", periods=n, freq="1s")
    counts = np.full(n, 100.0, dtype="float64")
    # Steady 60-second step excess well after background warm-up
    counts[2000:2060] = 120.0

    df = pd.DataFrame({"time": t, "counts": counts})
    cfg_1 = _make_cfg(
        smooth_window_s=1,
        background_window_s=600,
        background_quantile=0.50,
        background_bias_correct=False,
    )
    cfg_15 = _make_cfg(
        smooth_window_s=15,
        background_window_s=600,
        background_quantile=0.50,
        background_bias_correct=False,
    )

    ann_1 = annotate(df, cfg_1, cadence_s=1)
    ann_15 = annotate(df, cfg_15, cadence_s=1)

    # At index 2030 (well inside the 60s plateau, trailing 15s all = 120, bg = 100)
    idx = 2030
    sig_1 = float(ann_1["significance"].iloc[idx])
    sig_15 = float(ann_15["significance"].iloc[idx])

    # Expected: (120 - 100) / sqrt(100 / 1) = 2.0 vs (120 - 100) / sqrt(100 / 15) = 2.0 * sqrt(15)
    assert sig_1 == pytest.approx(2.0, rel=0.02)
    assert sig_15 == pytest.approx(2.0 * math.sqrt(15.0), rel=0.02)
    assert sig_15 / sig_1 == pytest.approx(math.sqrt(15.0), rel=0.02)

    # Also verify exact ratio with default background_quantile=0.10 & bias_correct=True
    cfg_q1 = _make_cfg(smooth_window_s=1, background_window_s=600, background_quantile=0.10)
    cfg_q15 = _make_cfg(smooth_window_s=15, background_window_s=600, background_quantile=0.10)
    ann_q1 = annotate(df, cfg_q1, cadence_s=1)
    ann_q15 = annotate(df, cfg_q15, cadence_s=1)
    assert float(ann_q15["significance"].iloc[idx]) / float(ann_q1["significance"].iloc[idx]) == pytest.approx(
        math.sqrt(15.0), rel=0.02
    )


def test_config_background_quantile_honored():
    """Changing background_quantile in config must actually change the computed background."""
    n = 2000
    t = pd.date_range("2025-03-01 00:00:00", periods=n, freq="1s")
    # Asymmetric distribution in every window so 10th, 50th, 80th quantiles differ clearly
    counts = np.full(n, 100.0, dtype="float64")
    for k in range(0, n, 100):
        counts[k + 40 : k + 100] = 250.0
        counts[k + 75 : k + 100] = 500.0

    df = pd.DataFrame({"time": t, "counts": counts})
    bg_vals = {}
    for q in (0.10, 0.50, 0.80):
        cfg = _make_cfg(smooth_window_s=5, background_window_s=600, background_quantile=q)
        ann = annotate(df, cfg, cadence_s=1)
        bg_vals[q] = float(np.nanmedian(ann["background"].iloc[1000:]))

    assert bg_vals[0.10] < bg_vals[0.50] < bg_vals[0.80], (
        f"background_quantile not honored: got {bg_vals}"
    )


def test_gap_handling_no_cross_gap_merge_and_real_duration():
    """Two spikes across a 3-hour gap (adjacent rows) MUST NOT merge and duration must be real elapsed time."""
    # Segment 1: 900s at 1s cadence with a 100s flare near the end
    t1 = pd.date_range("2025-04-01 00:00:00", periods=900, freq="1s")
    c1 = np.full(900, 100.0, dtype="float64")
    c1[780:895] = 800.0

    # 3-hour observing gap between segments!
    # Segment 2: 900s starting 3 hours later, with a 100s flare right near the start
    t2 = pd.date_range("2025-04-01 03:15:00", periods=900, freq="1s")
    c2 = np.full(900, 100.0, dtype="float64")
    c2[5:125] = 800.0

    # Build segment 2 with enough baseline before the flare OR check pre-flare baseline
    # Place baseline before flare in segment 2 so segment 2 has a valid low background
    t2 = pd.date_range("2025-04-01 03:15:00", periods=900, freq="1s")
    c2 = np.full(900, 100.0, dtype="float64")
    c2[60:180] = 800.0

    df = pd.DataFrame({
        "time": t1.append(t2),
        "counts": np.concatenate([c1, c2]),
    })
    cfg = _make_cfg(
        smooth_window_s=15,
        background_window_s=600,
        background_quantile=0.10,
        sigma_threshold=5.0,
        end_sigma=2.0,
        min_duration_s=60,
        merge_gap_s=120,
    )
    ann = annotate(df, cfg, cadence_s=1)
    cat = detect_events(ann, cfg, cadence_s=1)

    assert len(cat) == 2, f"Expected 2 separate flares across 3h gap, got {len(cat)}"
    for _, row in cat.iterrows():
        real_dur = (pd.Timestamp(row["end_time"]) - pd.Timestamp(row["start_time"])).total_seconds()
        assert row["duration_s"] == pytest.approx(real_dur, abs=1e-6)
        assert row["duration_s"] < 600.0, f"Flare spanned across the 3-hour gap: {row['duration_s']}s"


def test_real_elapsed_duration_with_internal_short_gap():
    """When two nearby spikes merge across a short <= merge_gap_s gap, duration_s must equal real elapsed time."""
    # Continuous baseline + spike 1 (0..100s), then 30s missing data gap, then spike 2 (130..230s)
    t_pre = pd.date_range("2025-05-01 00:00:00", periods=600, freq="1s")
    c_pre = np.full(600, 100.0)
    t_s1 = pd.date_range("2025-05-01 00:10:00", periods=90, freq="1s")
    c_s1 = np.full(90, 900.0)
    # 30-second gap (< merge_gap_s=120)
    t_s2 = pd.date_range("2025-05-01 00:12:00", periods=90, freq="1s")
    c_s2 = np.full(90, 900.0)
    t_post = pd.date_range("2025-05-01 00:13:30", periods=200, freq="1s")
    c_post = np.full(200, 100.0)

    df = pd.DataFrame({
        "time": t_pre.append(t_s1).append(t_s2).append(t_post),
        "counts": np.concatenate([c_pre, c_s1, c_s2, c_post]),
    })
    cfg = _make_cfg(
        smooth_window_s=15,
        background_window_s=600,
        background_quantile=0.10,
        sigma_threshold=5.0,
        end_sigma=2.0,
        min_duration_s=60,
        merge_gap_s=120,
    )
    ann = annotate(df, cfg, cadence_s=1)
    cat = detect_events(ann, cfg, cadence_s=1)

    assert len(cat) >= 1
    for _, row in cat.iterrows():
        real_dur = (pd.Timestamp(row["end_time"]) - pd.Timestamp(row["start_time"])).total_seconds()
        assert row["duration_s"] == pytest.approx(real_dur, abs=1e-6)
