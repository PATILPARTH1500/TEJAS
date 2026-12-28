"""Unit tests for forecast causality, gap-aware diffs, TCN channels/alignment, purged splits, monotonicity, and BSS."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tejas import ensemble, forecast as F, models, pretrain as P
from tejas.tcn import CausalTCN

REPO = Path(__file__).resolve().parent.parent


def _synthetic_minute_df(n: int = 240, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-06-01 00:00:00", periods=n, freq="1min")
    counts = np.clip(100.0 + rng.normal(0.0, 15.0, size=n), 1.0, None)
    bg = np.full(n, 100.0)
    sig = (counts - bg) / np.sqrt(bg)
    return pd.DataFrame({
        "time": t,
        "counts": counts,
        "background": bg,
        "significance": sig,
    })


def test_feature_causality_perturbation():
    """Perturbing soft counts/significance and flare peaks at t > t0 must cause 0.0 change at t <= t0."""
    df = _synthetic_minute_df(n=240, seed=11)
    t0_idx = 120
    t0 = df["time"].iloc[t0_idx]

    peaks_orig = pd.Series([df["time"].iloc[40], df["time"].iloc[90]])
    peaks_pert = pd.Series([df["time"].iloc[40], df["time"].iloc[90], df["time"].iloc[130]])

    f_orig = F.add_time_since_flare(F.make_features(df), peaks_orig)

    df_pert = df.copy()
    df_pert.loc[t0_idx + 1 :, "counts"] += 1e6
    df_pert.loc[t0_idx + 1 :, "significance"] += 1e4
    f_pert = F.add_time_since_flare(F.make_features(df_pert), peaks_pert)

    feature_cols = [c for c in F.FEATURES if c in f_orig.columns]
    assert len(feature_cols) >= 15

    mask = f_orig["time"] <= t0
    for col in feature_cols:
        np.testing.assert_allclose(
            f_pert.loc[mask, col].to_numpy(),
            f_orig.loc[mask, col].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"Future perturbation leaked into feature '{col}' at t <= t0",
        )


def test_gap_aware_diff_returns_nan_across_multiday_gap():
    """Multi-day observing gap before t0 MUST yield NaN for delta_5/slope_5/slope_15/slope_30."""
    t1 = pd.date_range("2025-07-01 00:00:00", periods=60, freq="1min")
    t2 = pd.date_range("2025-07-05 00:00:00", periods=60, freq="1min")  # 4-day gap!
    df = pd.DataFrame({
        "time": t1.append(t2),
        "counts": np.concatenate([np.full(60, 100.0), np.full(60, 5000.0)]),
        "background": np.full(120, 100.0),
        "significance": np.concatenate([np.zeros(60), np.full(60, 49.0)]),
    })
    feat = F.make_features(df)

    # First row immediately after the 4-day gap (index 60): no real data 5/15/30 min ago!
    post_gap_row = feat.iloc[60]
    for col in ("delta_5", "slope_5", "delta_15", "slope_15", "slope_30"):
        assert pd.isna(post_gap_row[col]), (
            f"Feature '{col}' computed bogus cross-gap value {post_gap_row[col]} after a 4-day gap"
        )

    # 35 minutes into the post-gap segment (index 95): all lag features must be valid and 0.0 (flat 5000)
    steady_row = feat.iloc[95]
    for col in ("delta_5", "slope_5", "delta_15", "slope_15", "slope_30"):
        assert np.isfinite(steady_row[col]), f"Expected finite '{col}' after 35 continuous minutes"
        assert steady_row[col] == pytest.approx(0.0, abs=1e-9)


def test_tcn_no_minus_12_cliff_and_alignment():
    """Missing/zero hard X-rays must NOT create -12 log cliffs; hel1os_available channel & alignment must hold."""
    soft = np.array([100.0, 120.0, 150.0, 200.0, 180.0])
    hard = np.array([0.0, np.nan, 50.0, 0.0, 100.0])
    avail = np.array([0.0, 0.0, 1.0, 1.0, 1.0])

    # Support either to_channels(soft, hard, avail) or to_channels(soft, hard)
    try:
        ch = P.to_channels(soft, hard, avail)
    except TypeError:
        ch = P.to_channels(soft, hard)

    assert np.all(np.isfinite(ch)), "to_channels produced NaN/Inf values"
    assert ch.shape[0] == 4, (
        f"Expected 4 TCN channels (including binary hel1os_available), got shape {ch.shape}"
    )
    # Soft (ch0) and hard (ch1) use log1p(clip(x, 0)) -> strictly >= 0.0 (NO -12 log10 cliff!)
    assert float(ch[0].min()) >= 0.0, f"Soft channel unexpectedly negative: {ch[0]}"
    assert float(ch[1].min()) >= 0.0, f"Hard channel has negative cliff (expected log1p >= 0): {ch[1]}"
    assert float(ch.min()) > -10.0, f"Detected -12 log cliff in to_channels: min value = {ch.min():.2f}"
    # Binary availability mask in channel 3 and zeroed hardness where HEL1OS is unavailable
    np.testing.assert_allclose(ch[3], avail, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(ch[2, avail == 0], 0.0, rtol=0.0, atol=1e-6)

    # Verify CausalTCN accepts 4 channels and is strictly causal
    model = CausalTCN(in_ch=4, hidden=16, dilations=(1, 2, 4), k=3, p=0.0)
    model.eval()
    x1 = torch.randn(1, 4, 32)
    x2 = x1.clone()
    x2[:, :, 20:] += 100.0
    with torch.no_grad():
        h1 = model.body(x1)
        h2 = model.body(x2)
    assert torch.allclose(h1[:, :, :20], h2[:, :, :20], atol=1e-6), (
        "CausalTCN leaked future timesteps into earlier activations"
    )

    # Verify ensemble.stack_windows aligns window end with index i (last element == ch[:, i], not ch[:, i-1])
    w = ensemble.W
    n = w + 10
    ch_seq = np.tile(np.arange(n, dtype="float32"), (ch.shape[0], 1))
    idx = np.array([w + 2])
    stacked = ensemble.stack_windows(ch_seq, idx)
    assert stacked.shape == (1, ch.shape[0], w)
    assert float(stacked[0, 0, -1]) == pytest.approx(float(idx[0]), abs=1e-6), (
        f"Off-by-one window alignment: last timestep in window at i={idx[0]} was {stacked[0, 0, -1]}"
    )


def test_purged_splits_have_14_day_gap():
    """Evaluated splits must enforce >= 14-day purge gap between train/val and val/test."""
    ens_path = REPO / "eval" / "ensemble_metrics.json"
    if not ens_path.exists():
        ens_path = REPO / "outputs" / "forecasting" / "ensemble_metrics.json"
    if not ens_path.exists():
        pytest.skip("ensemble_metrics.json not generated yet")

    rep = json.loads(ens_path.read_text(encoding="utf-8"))
    sp = rep.get("split", {})
    # Require explicit purge_days >= 14 or explicit gap between train_end/val_start and val_end/test_start
    purge_days = sp.get("purge_days", rep.get("purge_days"))
    if "val_start" in sp and "train_end" in sp:
        gap_tv = (pd.Timestamp(sp["val_start"]) - pd.Timestamp(sp["train_end"])).total_seconds() / 86400.0
        assert gap_tv >= 13.9, f"Train/val purge gap too small: {gap_tv:.2f} days"
    if "test_start" in sp and "val_end" in sp:
        gap_vt = (pd.Timestamp(sp["test_start"]) - pd.Timestamp(sp["val_end"])).total_seconds() / 86400.0
        assert gap_vt >= 13.9, f"Val/test purge gap too small: {gap_vt:.2f} days"
    assert (purge_days is not None and float(purge_days) >= 14.0) or (
        "val_start" in sp and "test_start" in sp
    ), f"ensemble_metrics.json split does not record >=14-day purge gap: {sp}"


def test_monotonic_multiclass_predictions():
    """p_C >= p_M >= p_X MUST hold for 100% of rows in eval/test_predictions.parquet."""
    pq = REPO / "eval" / "test_predictions.parquet"
    if not pq.exists():
        pytest.skip("eval/test_predictions.parquet not present")
    df = pd.read_parquet(pq)
    for col in ("p_C", "p_M", "p_X"):
        assert col in df.columns, f"Missing column {col} in eval/test_predictions.parquet"
        assert df[col].notna().all(), f"NaN found in {col}"
        assert ((df[col] >= 0.0) & (df[col] <= 1.0)).all(), f"Probabilities out of [0,1] in {col}"

    v_cm = int((df["p_M"] > df["p_C"] + 1e-12).sum())
    v_mx = int((df["p_X"] > df["p_M"] + 1e-12).sum())
    assert v_cm == 0 and v_mx == 0, (
        f"Multiclass monotonicity violated: {v_cm} rows with p_M > p_C, {v_mx} rows with p_X > p_M"
    )


def test_models_score_bss_brier_climatology_pr_auc():
    """models.score() must accurately return BSS, Brier_climatology, Brier, and PR_AUC."""
    y = np.array([0] * 90 + [1] * 10, dtype=int)
    base_rate = float(y.mean())  # 0.10
    expected_clim = base_rate * (1.0 - base_rate)  # 0.09

    # 1. Climatology constant predictor => BSS == 0.0
    p_clim = np.full(len(y), base_rate)
    s_clim = models.score(y, p_clim, thr=0.5)
    for key in ("Brier", "Brier_climatology", "BSS", "PR_AUC", "ROC_AUC", "TSS"):
        assert key in s_clim, f"Missing '{key}' in models.score() output: {list(s_clim.keys())}"
    assert s_clim["Brier_climatology"] == pytest.approx(expected_clim, abs=1e-4)
    assert s_clim["Brier"] == pytest.approx(expected_clim, abs=1e-4)
    assert s_clim["BSS"] == pytest.approx(0.0, abs=1e-3)

    # 2. Perfect predictor => Brier == 0.0, BSS == 1.0, PR_AUC == 1.0
    p_perf = y.astype(float)
    s_perf = models.score(y, p_perf, thr=0.5)
    assert s_perf["Brier"] == pytest.approx(0.0, abs=1e-4)
    assert s_perf["BSS"] == pytest.approx(1.0, abs=1e-3)
    assert s_perf["PR_AUC"] == pytest.approx(1.0, abs=1e-3)

    # 3. Worse-than-climatology predictor => BSS < 0
    p_bad = 1.0 - p_perf
    s_bad = models.score(y, p_bad, thr=0.5)
    assert s_bad["BSS"] < 0.0


def test_multimodal_causal_tcn_causality_and_aux_fusion():
    """Multimodal CausalTCN(in_ch=4, aux_dim=14) must be strictly causal in x and accept aux."""
    aux_dim = len(ensemble.TCN_AUX_FEATURES)
    assert aux_dim == 14
    model = CausalTCN(in_ch=4, hidden=16, dilations=(1, 2, 4), k=3, p=0.0, aux_dim=aux_dim)
    model.eval()
    x1 = torch.randn(2, 4, 32)
    x2 = x1.clone()
    x2[:, :, 20:] += 50.0
    aux = torch.randn(2, aux_dim)
    with torch.no_grad():
        h1 = model.body(x1)
        h2 = model.body(x2)
        assert torch.allclose(h1[:, :, :20], h2[:, :, :20], atol=1e-6)
        out = model(x1, aux)
    assert out.shape == (2,)
    assert torch.all(torch.isfinite(out))

    # aux=None must raise explicitly when aux_dim > 0
    with pytest.raises(ValueError):
        model(x1)


def test_top_feature_drivers_linear_attribution():
    """top_feature_drivers must return exact top-k signed contributions for L2-Logistic."""
    rng = np.random.default_rng(7)
    feats = ["log_counts", "flares_m_24h", "ratio", "accel_15"]
    X = pd.DataFrame(rng.normal(size=(200, len(feats))), columns=feats)
    logits = 2.0 * X["flares_m_24h"] + 1.5 * X["log_counts"] - 0.5 * X["ratio"]
    y = (logits > 0.3).astype(int).to_numpy()
    pipe = models.make_model("logistic", C=1.0)
    pipe.fit(X, y)

    probe = pd.DataFrame([[3.0, 4.0, -2.0, 0.0]], columns=feats)
    drivers = ensemble.top_feature_drivers(pipe, probe, feats, top_k=3)
    assert len(drivers) == 1
    assert len(drivers[0]) == 3
    names = [d["feature"] for d in drivers[0]]
    assert "flares_m_24h" in names and "log_counts" in names
    for d in drivers[0]:
        assert "label" in d and "impact" in d and np.isfinite(d["impact"])
    # Contributions sorted descending when all positive
    impacts = [d["impact"] for d in drivers[0]]
    assert impacts == sorted(impacts, reverse=True)
