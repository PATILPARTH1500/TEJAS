"""Unit tests for tejas.fusion: 1-to-1 matching, unfiltered Neupert stats, and mutual coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tejas.config import load_config
from tejas.fusion import build_master


def _make_hel_frame(start: str, n_bins: int, bin_s: int = 10) -> pd.DataFrame:
    t = pd.date_range(start, periods=n_bins, freq=f"{bin_s}s")
    return pd.DataFrame({
        "time": t,
        "broad": np.full(n_bins, 10.0),
        "soft": np.full(n_bins, 8.0),
        "hard": np.full(n_bins, 2.0),
        "b_30_40": np.full(n_bins, 1.0),
        "b_40_60": np.full(n_bins, 1.0),
        "hr": np.full(n_bins, 0.25),
    })


def test_one_to_one_exclusive_matching():
    """No single hard X-ray event may be matched to more than one soft X-ray event."""
    cfg = load_config()
    t0 = pd.Timestamp("2025-01-10 12:00:00")
    soft = pd.DataFrame([
        {
            "flare_id": "SLX-0001",
            "peak_time": t0,
            "class_solexs": "M1.2",
            "class_goes": "M1.2",
            "peak_counts": 5000.0,
            "peak_significance": 25.0,
        },
        {
            "flare_id": "SLX-0002",
            "peak_time": t0 + pd.Timedelta(seconds=90),
            "class_solexs": "M1.5",
            "class_goes": "M1.5",
            "peak_counts": 5500.0,
            "peak_significance": 28.0,
        },
    ])
    # Single hard event sitting right between the two soft peaks (30s from SLX-0001, 60s from SLX-0002)
    hard = pd.DataFrame([
        {
            "flare_id": "HLS-0001",
            "peak_time": t0 + pd.Timedelta(seconds=30),
            "peak_counts": 1200.0,
            "peak_significance": 20.0,
        },
    ])
    hel = _make_hel_frame("2025-01-10 11:00:00", n_bins=720, bin_s=10)
    master, report = build_master(soft, hard, hel, cfg)

    matched_hard = master["hard_id"].dropna()
    assert len(matched_hard) == len(matched_hard.unique()), (
        f"Many-to-one matching detected! Hard IDs: {matched_hard.tolist()}"
    )
    assert int(master["coincidence"].sum()) == 1
    # Closer soft event (SLX-0001, 30s away) should win the match over SLX-0002 (60s away)
    winner = master.loc[master["coincidence"], "soft_id"].iloc[0]
    assert winner == "SLX-0001"
    assert report["n_dual_confirmed"] == 1


def test_unfiltered_neupert_preserves_negative_leads():
    """Neupert statistics MUST NOT filter leads > 0; negative leads must be preserved."""
    cfg = load_config()
    # 6 soft flares spaced 2 hours apart so ±20-min windows do not overlap
    base = pd.Timestamp("2025-02-01 01:00:00")
    soft_peaks = [base + pd.Timedelta(hours=2 * i) for i in range(6)]
    # True nonthermal leads: 4 positive (+300, +420, +180, +600 s) and 2 negative (-300, -480 s)
    true_leads_s = [300, 420, 180, 600, -300, -480]

    hel = _make_hel_frame("2025-02-01 00:00:00", n_bins=14 * 360, bin_s=10)
    hel_idx = hel.set_index("time")
    for sp, lead_s in zip(soft_peaks, true_leads_s):
        hp = sp - pd.Timedelta(seconds=lead_s)
        # Inject sharp nonthermal peak at hp
        nearest = hel_idx.index[hel_idx.index.get_indexer([hp], method="nearest")[0]]
        hel_idx.loc[nearest, "b_30_40"] = 500.0
        hel_idx.loc[nearest, "b_40_60"] = 500.0
        hel_idx.loc[nearest, "hard"] = 1000.0
    hel = hel_idx.reset_index()

    soft = pd.DataFrame([
        {
            "flare_id": f"SLX-{i + 1:04d}",
            "peak_time": sp,
            "class_solexs": "M2.0",
            "class_goes": "M2.0",
            "peak_counts": 6000.0,
            "peak_significance": 30.0,
        }
        for i, sp in enumerate(soft_peaks)
    ])
    hard = pd.DataFrame([
        {
            "flare_id": f"HLS-{i + 1:04d}",
            "peak_time": sp - pd.Timedelta(seconds=lead_s),
            "peak_counts": 1500.0,
            "peak_significance": 25.0,
        }
        for i, (sp, lead_s) in enumerate(zip(soft_peaks, true_leads_s))
    ])

    master, report = build_master(soft, hard, hel, cfg)
    leads = master["neupert_lead_s"].dropna().to_numpy()
    assert len(leads) == 6, f"Expected all 6 leads (including negatives), got {leads}"
    assert (leads < 0).sum() == 2, f"Symmetric window must preserve negative leads, got {leads}"
    assert (leads > 0).sum() == 4

    np_rep = report["neupert"]
    # Check unfiltered count and median (median of [-480, -300, 180, 300, 420, 600] is 240.0, NOT positive-only 360.0!)
    n_total = np_rep.get("n_total", np_rep.get("n_with_lead"))
    assert n_total == 6, f"Expected unfiltered n_total=6, got {np_rep}"
    assert np_rep["median_lead_s"] == pytest.approx(240.0, abs=15.0), (
        f"median_lead_s appears biased/filtered (expected ~240s unfiltered, got {np_rep['median_lead_s']})"
    )
    assert np_rep.get("n_positive") == 4
    assert np_rep.get("frac_positive") == pytest.approx(4 / 6, abs=0.02)
    # Must report a statistical test p-value
    assert any(k in np_rep for k in ("p_value", "wilcoxon_p", "sign_test_p")), (
        f"Expected statistical test p-value in neupert report, got keys {list(np_rep.keys())}"
    )


def test_mutual_coverage_dual_confirmation_excludes_pre_hel1os_dates():
    """Mutual-coverage dual confirmation must exclude soft flares outside HEL1OS coverage."""
    cfg = load_config()
    # 2 M-flares in March 2024 (NO HEL1OS data) and 2 M-flares in August 2024 (WITH HEL1OS data + matches)
    soft = pd.DataFrame([
        {
            "flare_id": "SLX-0001",
            "peak_time": pd.Timestamp("2024-03-10 06:00:00"),
            "class_solexs": "M1.0",
            "class_goes": "M1.0",
            "peak_counts": 4000.0,
            "peak_significance": 20.0,
        },
        {
            "flare_id": "SLX-0002",
            "peak_time": pd.Timestamp("2024-03-11 06:00:00"),
            "class_solexs": "M2.0",
            "class_goes": "M2.0",
            "peak_counts": 5000.0,
            "peak_significance": 22.0,
        },
        {
            "flare_id": "SLX-0003",
            "peak_time": pd.Timestamp("2024-08-10 06:00:00"),
            "class_solexs": "M1.5",
            "class_goes": "M1.5",
            "peak_counts": 4500.0,
            "peak_significance": 24.0,
        },
        {
            "flare_id": "SLX-0004",
            "peak_time": pd.Timestamp("2024-08-10 08:00:00"),
            "class_solexs": "M2.5",
            "class_goes": "M2.5",
            "peak_counts": 6500.0,
            "peak_significance": 28.0,
        },
    ])
    hard = pd.DataFrame([
        {
            "flare_id": "HLS-0001",
            "peak_time": pd.Timestamp("2024-08-10 05:58:00"),
            "peak_counts": 1200.0,
            "peak_significance": 18.0,
        },
        {
            "flare_id": "HLS-0002",
            "peak_time": pd.Timestamp("2024-08-10 07:57:00"),
            "peak_counts": 1800.0,
            "peak_significance": 24.0,
        },
    ])
    # HEL1OS covers ONLY 2024-08-10 05:00..09:00
    hel = _make_hel_frame("2024-08-10 05:00:00", n_bins=4 * 360, bin_s=10)
    _, report = build_master(soft, hard, hel, cfg)

    # Mutual-coverage by-class M should be [2, 2], NOT [2, 4]!
    mutual = report.get("dual_confirm_by_class") or report.get("dual_confirm_mutual_coverage")
    assert mutual is not None
    assert mutual["M"] == [2, 2], (
        f"Expected mutual-coverage M dual confirmation [2, 2], got {mutual['M']}"
    )
