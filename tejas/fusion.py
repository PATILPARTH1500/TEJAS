"""Soft + hard X-ray fusion — the combined SoLEXS x HEL1OS master catalogue.

Three things happen here:

1. **Independent hard X-ray detection** — the same causal sliding-background +
   Poisson detector, run on the HEL1OS 1.8-90 keV broadband (counts per bin).
2. **Unbiased Neupert-effect coupling** — searches a *symmetric* ``[-20, +20]``
   minute window around each soft X-ray peak for the nonthermal hard X-ray peak
   (30-60 keV when available, else >20 keV from processed light curves), and
   reports *unfiltered* lead statistics (both positive and negative leads) with
   Wilcoxon signed-rank and exact binomial sign tests.
3. **1-to-1 mutual-coverage master catalogue** — soft and hard events are
   matched exclusively (1-to-1 greedy closest-pair) with a class-adaptive window
   (600 s for A/B/C, 1200 s for M, 1800 s for X).  Dual confirmation rates are
   reported strictly over soft flares that had actual HEL1OS coverage within
   +/-15 minutes (excluding dates before HEL1OS began or during gaps).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from .config import Config, load_config
from .detection import annotate, detect_events
from .hel1os import _discover_chunks, load_hel1os, load_hel1os_processed


def _match_window_s(cls_str: str | None, default_s: int = 600) -> int:
    """Class-adaptive soft-to-hard matching half-window (seconds).

    Large M/X flares have prolonged gradual phases where the soft peak can lag
    the impulsive hard X-ray peak by 10-30 minutes.
    """
    if not cls_str:
        return int(default_s)
    letter = str(cls_str)[0].upper()
    if letter == "X":
        return max(int(default_s), 1800)
    if letter == "M":
        return max(int(default_s), 1200)
    return int(default_s)


def _has_raw_hel1os(cfg: Config) -> bool:
    root = cfg.paths["raw_hel1os"]
    if not root.exists():
        return False
    try:
        return len(_discover_chunks(cfg)) > 0
    except Exception:
        return False


def detect_hard(hel: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Detect hard X-ray flares on the HEL1OS 1.8-90 keV broadband."""
    cfg = cfg or load_config()
    bin_s = cfg.hel1os["bin_s"]
    # HEL1OS broadband is counts per ``bin_s`` bin (is_rate=False).
    ann = annotate(hel, cfg, count_col="broad", cadence_s=bin_s, is_rate=False)
    cat = detect_events(
        ann,
        cfg,
        count_col="broad",
        cadence_s=bin_s,
        id_prefix="HLS",
        payload="HEL1OS",
        is_rate=False,
    )
    return cat


def _nonthermal_channel(hel: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Return nonthermal count array and label (30-60 keV raw, else >20 keV)."""
    if "b_30_40" in hel.columns and "b_40_60" in hel.columns:
        arr = (
            hel["b_30_40"].fillna(0.0).to_numpy(dtype="float64")
            + hel["b_40_60"].fillna(0.0).to_numpy(dtype="float64")
        )
        return arr, "30-60 keV"
    if "hard" in hel.columns:
        return hel["hard"].fillna(0.0).to_numpy(dtype="float64"), "20-60 keV"
    return np.zeros(len(hel), dtype="float64"), "unavailable"


def _nonthermal_lead_fast(
    hel_times_ns: np.ndarray,
    nonth: np.ndarray,
    soft_peak: pd.Timestamp,
    pre_min: int = 20,
    post_min: int = 20,
    min_counts: float = 20.0,
) -> tuple[float, float]:
    """Lead (s) of the nonthermal peak over ``soft_peak`` in a symmetric window.

    Positive lead means the nonthermal hard X-ray peak occurred *before* the
    soft X-ray peak (Neupert effect).  Negative lead means it occurred *after*.
    """
    sp_ns = np.datetime64(soft_peak, "ns")
    lo_ns = sp_ns - np.timedelta64(int(pre_min), "m")
    hi_ns = sp_ns + np.timedelta64(int(post_min), "m")
    i0 = int(np.searchsorted(hel_times_ns, lo_ns, side="left"))
    i1 = int(np.searchsorted(hel_times_ns, hi_ns, side="right"))
    if i1 <= i0:
        return np.nan, np.nan
    seg = nonth[i0:i1]
    pk_off = int(np.argmax(seg))
    pk_val = float(seg[pk_off])
    if pk_val < min_counts:
        return np.nan, pk_val
    lead_s = (sp_ns - hel_times_ns[i0 + pk_off]) / np.timedelta64(1, "s")
    return float(lead_s), pk_val


def _nonthermal_lead(
    hel_idx: pd.DataFrame,
    soft_peak: pd.Timestamp,
    pre_min: int = 20,
    post_min: int = 20,
    min_counts: float = 20.0,
) -> tuple[float, float]:
    """Backward-compatible wrapper with symmetric default window [-20, +20] min."""
    w = hel_idx.loc[
        soft_peak - pd.Timedelta(minutes=pre_min):
        soft_peak + pd.Timedelta(minutes=post_min)
    ]
    if len(w) == 0:
        return np.nan, np.nan
    if "b_30_40" in w.columns and "b_40_60" in w.columns:
        nonth = w["b_30_40"].fillna(0.0) + w["b_40_60"].fillna(0.0)
    elif "hard" in w.columns:
        nonth = w["hard"].fillna(0.0)
    else:
        return np.nan, np.nan
    pk_val = float(nonth.max())
    if pk_val < min_counts:
        return np.nan, pk_val
    npk = nonth.idxmax()
    return float((soft_peak - npk).total_seconds()), pk_val


def _match_one_to_one(
    soft_peaks_ns: np.ndarray,
    hard_peaks_ns: np.ndarray,
    windows_s: np.ndarray,
) -> dict[int, int]:
    """Greedy 1-to-1 exclusive closest-pair matching between soft and hard peaks.

    Returns ``{soft_idx: hard_idx}`` where every hard event is matched to at
    most one soft event and every soft event to at most one hard event.
    """
    n_soft = len(soft_peaks_ns)
    n_hard = len(hard_peaks_ns)
    if n_soft == 0 or n_hard == 0:
        return {}

    order = np.argsort(hard_peaks_ns)
    h_sorted = hard_peaks_ns[order]

    candidates: list[tuple[float, int, int]] = []
    for si in range(n_soft):
        sp = soft_peaks_ns[si]
        win_ns = np.timedelta64(int(windows_s[si]), "s")
        i0 = int(np.searchsorted(h_sorted, sp - win_ns, side="left"))
        i1 = int(np.searchsorted(h_sorted, sp + win_ns, side="right"))
        for k in range(i0, i1):
            dt_s = float(abs(h_sorted[k] - sp) / np.timedelta64(1, "s"))
            candidates.append((dt_s, si, int(order[k])))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    assigned_soft: dict[int, int] = {}
    used_hard: set[int] = set()
    for _, si, hi in candidates:
        if si in assigned_soft or hi in used_hard:
            continue
        assigned_soft[si] = hi
        used_hard.add(hi)
    return assigned_soft


def _compute_neupert_stats(
    leads: pd.Series,
    channel: str,
    window_min: tuple[int, int] = (-20, 20),
) -> dict:
    """Compute unfiltered Neupert statistics across ALL detected nonthermal peaks."""
    arr = leads.dropna().to_numpy(dtype="float64")
    n_total = int(len(arr))
    if n_total == 0:
        return {
            "channel": channel,
            "window_min": list(window_min),
            "n_total": 0,
            "n_with_lead": 0,
            "n_positive": 0,
            "n_negative": 0,
            "n_zero": 0,
            "frac_positive": None,
            "median_lead_s": None,
            "iqr_lead_s": [None, None],
            "mean_lead_s": None,
            "sign_test_p": None,
            "wilcoxon_p": None,
        }

    n_pos = int((arr > 0).sum())
    n_neg = int((arr < 0).sum())
    n_zero = int((arr == 0).sum())
    q25, q75 = np.quantile(arr, [0.25, 0.75])

    # Non-parametric tests of H0: median(soft_peak - hard_peak) <= 0
    # vs H1: hard nonthermal peak leads soft peak (> 0).
    nz = arr[arr != 0]
    sign_p = (
        float(binomtest(n_pos, n_pos + n_neg, 0.5, alternative="greater").pvalue)
        if (n_pos + n_neg) > 0
        else None
    )
    if len(nz) >= 10:
        wil_p = float(wilcoxon(nz, alternative="greater").pvalue)
    elif len(nz) > 0:
        wil_p = float(wilcoxon(nz, alternative="greater", method="exact").pvalue)
    else:
        wil_p = None

    return {
        "channel": channel,
        "window_min": list(window_min),
        "n_total": n_total,
        "n_with_lead": n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": n_zero,
        "frac_positive": round(n_pos / n_total, 4),
        "median_lead_s": round(float(np.median(arr)), 1),
        "iqr_lead_s": [round(float(q25), 1), round(float(q75), 1)],
        "mean_lead_s": round(float(np.mean(arr)), 1),
        "sign_test_p": float(f"{sign_p:.4e}") if sign_p is not None else None,
        "wilcoxon_p": float(f"{wil_p:.4e}") if wil_p is not None else None,
    }


def build_master(
    soft_cat: pd.DataFrame,
    hard_cat: pd.DataFrame,
    hel: pd.DataFrame,
    cfg: Config | None = None,
    coverage_window_min: int = 15,
    neupert_window_min: int = 20,
) -> tuple[pd.DataFrame, dict]:
    """Match soft & hard events (1-to-1) and build master catalogue + report."""
    cfg = cfg or load_config()
    default_window_s = int(cfg.goes["match_window_s"])

    # Ensure HEL1OS series is sorted and gap-clean (drop empty hr=NaN rows if present).
    hel_clean = hel.copy()
    hel_clean["time"] = pd.to_datetime(hel_clean["time"])
    if "hr" in hel_clean.columns and "b_30_40" not in hel_clean.columns:
        # Processed parquet uses hr=NaN strictly for gap-filled empty bins.
        hel_clean = hel_clean[hel_clean["hr"].notna()]
    hel_clean = hel_clean.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    hel_times_ns = hel_clean["time"].to_numpy(dtype="datetime64[ns]")
    nonth, nonth_channel = _nonthermal_channel(hel_clean)
    hr_arr = (
        hel_clean["hr"].to_numpy(dtype="float64")
        if "hr" in hel_clean.columns
        else np.full(len(hel_clean), np.nan)
    )

    soft = soft_cat.copy().reset_index(drop=True)
    soft["peak_time"] = pd.to_datetime(soft["peak_time"])
    soft_peaks_ns = soft["peak_time"].to_numpy(dtype="datetime64[ns]")

    hard = hard_cat.copy().reset_index(drop=True)
    if not hard.empty:
        hard["peak_time"] = pd.to_datetime(hard["peak_time"])
        hard_peaks_ns = hard["peak_time"].to_numpy(dtype="datetime64[ns]")
    else:
        hard_peaks_ns = np.array([], dtype="datetime64[ns]")

    # Class-adaptive match window per soft flare (use class_solexs to avoid GOES leak).
    cls_col = soft["class_solexs"] if "class_solexs" in soft.columns else pd.Series([None] * len(soft))
    windows_s = np.array(
        [_match_window_s(c, default_window_s) for c in cls_col],
        dtype="int64",
    )

    # Exclusive 1-to-1 greedy closest-pair matching.
    soft_to_hard = _match_one_to_one(soft_peaks_ns, hard_peaks_ns, windows_s)
    used_hard_idx = set(soft_to_hard.values())

    cov_ns = np.timedelta64(int(coverage_window_min), "m")
    rows = []
    for si in range(len(soft)):
        s = soft.iloc[si]
        sp = s["peak_time"]
        sp_ns = soft_peaks_ns[si]

        # Mutual-coverage check: any valid HEL1OS bin within +/-15 min of soft peak.
        c0 = int(np.searchsorted(hel_times_ns, sp_ns - cov_ns, side="left"))
        c1 = int(np.searchsorted(hel_times_ns, sp_ns + cov_ns, side="right"))
        has_cov = bool(c1 > c0)

        hi = soft_to_hard.get(si)
        if hi is not None:
            h = hard.iloc[hi]
            hid = h["flare_id"]
            hpk = h["peak_time"]
            hcounts = float(h["peak_counts"])
            hsig = float(h["peak_significance"])
        else:
            hid, hpk, hcounts, hsig = None, pd.NaT, np.nan, np.nan

        if has_cov:
            lead, nonth_pk = _nonthermal_lead_fast(
                hel_times_ns,
                nonth,
                sp,
                pre_min=neupert_window_min,
                post_min=neupert_window_min,
            )
            # Hardness ratio at nearest prior valid HEL1OS bin (causal, <= 5 min).
            j_hr = int(np.searchsorted(hel_times_ns, sp_ns, side="right")) - 1
            if j_hr >= 0 and (sp_ns - hel_times_ns[j_hr]) <= np.timedelta64(5, "m"):
                hr = float(hr_arr[j_hr])
            else:
                hr = np.nan
        else:
            lead, nonth_pk, hr = np.nan, np.nan, np.nan

        rows.append({
            "event_id": f"EVT-{len(rows) + 1:04d}",
            "soft_id": s["flare_id"],
            "soft_peak": sp,
            "class_solexs": s.get("class_solexs"),
            "class_goes": s.get("class_goes"),
            "soft_peak_counts": float(s["peak_counts"]),
            "soft_sig": float(s["peak_significance"]),
            "hard_id": hid,
            "hard_peak": hpk,
            "hard_peak_counts": hcounts,
            "hard_sig": hsig,
            "coincidence": hid is not None,
            "hel1os_coverage": has_cov,
            "match_window_s": int(windows_s[si]),
            "neupert_lead_s": lead,
            "nonthermal_peak_counts": nonth_pk,
            "hardness_ratio": hr,
            "confidence": "DUAL-CONFIRMED" if hid is not None else "SOFT-ONLY",
        })

    # Hard-only events (detected in hard X-ray, no soft match).
    for hi in range(len(hard)):
        if hi in used_hard_idx:
            continue
        h = hard.iloc[hi]
        rows.append({
            "event_id": f"EVT-{len(rows) + 1:04d}",
            "soft_id": None,
            "soft_peak": pd.NaT,
            "class_solexs": None,
            "class_goes": None,
            "soft_peak_counts": np.nan,
            "soft_sig": np.nan,
            "hard_id": h["flare_id"],
            "hard_peak": h["peak_time"],
            "hard_peak_counts": float(h["peak_counts"]),
            "hard_sig": float(h["peak_significance"]),
            "coincidence": False,
            "hel1os_coverage": True,
            "match_window_s": np.nan,
            "neupert_lead_s": np.nan,
            "nonthermal_peak_counts": np.nan,
            "hardness_ratio": np.nan,
            "confidence": "HARD-ONLY",
        })

    master = pd.DataFrame(rows)

    # ---- fusion report ----
    soft_rows = master[master["soft_id"].notna()]
    confirmed = soft_rows[soft_rows["coincidence"]]
    covered_soft = soft_rows[soft_rows["hel1os_coverage"]]
    confirmed_cov = covered_soft[covered_soft["coincidence"]]

    all_letters = soft_rows["class_solexs"].astype(str).str[0]
    cov_letters = covered_soft["class_solexs"].astype(str).str[0]
    conf_all_letters = confirmed["class_solexs"].astype(str).str[0]
    conf_cov_letters = confirmed_cov["class_solexs"].astype(str).str[0]

    report_classes = [L for L in ["B", "C", "M", "X"] if (all_letters == L).any()]
    if not report_classes:
        report_classes = ["C", "M", "X"]

    dual_mutual: dict[str, list[int]] = {}
    dual_mutual_rate: dict[str, float | None] = {}
    dual_all_soft: dict[str, list[int]] = {}
    for L in report_classes:
        tot_cov = int((cov_letters == L).sum())
        c_cov = int((conf_cov_letters == L).sum())
        dual_mutual[L] = [c_cov, tot_cov]
        dual_mutual_rate[L] = round(c_cov / tot_cov, 4) if tot_cov > 0 else None

        tot_all = int((all_letters == L).sum())
        c_all = int((conf_all_letters == L).sum())
        dual_all_soft[L] = [c_all, tot_all]

    dup_hard = int(confirmed["hard_id"].duplicated().sum()) if len(confirmed) else 0
    neupert_stats = _compute_neupert_stats(
        soft_rows["neupert_lead_s"],
        channel=nonth_channel,
        window_min=(-neupert_window_min, neupert_window_min),
    )

    report = {
        "n_soft": int(len(soft)),
        "n_soft_with_hel1os_coverage": int(len(covered_soft)),
        "n_hard": int(len(hard)),
        "n_master": int(len(master)),
        "n_dual_confirmed": int(len(confirmed)),
        "n_dual_confirmed_mutual_coverage": int(len(confirmed_cov)),
        "dual_confirm_rate_mutual_coverage": (
            round(len(confirmed_cov) / len(covered_soft), 4)
            if len(covered_soft) > 0
            else None
        ),
        "coverage_window_min": int(coverage_window_min),
        "dual_confirm_by_class": dual_mutual,
        "dual_confirm_rate_by_class": dual_mutual_rate,
        "dual_confirm_all_soft": dual_all_soft,
        "matching": {
            "mode": "one_to_one_greedy_closest",
            "windows_s": {
                "A_B_C": default_window_s,
                "M": max(default_window_s, 1200),
                "X": max(default_window_s, 1800),
            },
            "duplicate_hard_matches": dup_hard,
        },
        "neupert": neupert_stats,
    }
    return master, report


def run(cfg: Config | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    (cfg.paths["fusion"]).mkdir(parents=True, exist_ok=True)

    soft = pd.read_csv(cfg.paths["catalogs"] / "solexs_flares.csv")
    proc_pq: Path = cfg.paths["outputs"] / "processed" / "hel1os_lightcurve.parquet"

    if _has_raw_hel1os(cfg):
        data_source = "raw_fits"
        hel = load_hel1os(cfg, verbose=False)
    elif proc_pq.exists():
        data_source = "processed_10s"
        if verbose:
            print(
                f"Raw HEL1OS not found at {cfg.paths['raw_hel1os']}; "
                f"using processed {proc_pq} (preserving parquet intact)."
            )
        hel = load_hel1os_processed(cfg, proc_pq)
    else:
        raise FileNotFoundError(
            f"Neither raw HEL1OS ({cfg.paths['raw_hel1os']}) nor processed "
            f"parquet ({proc_pq}) exists."
        )

    hard = detect_hard(hel, cfg)
    if verbose:
        print(f"Hard X-ray flares detected ({data_source}): {len(hard)}")

    master, report = build_master(soft, hard, hel, cfg)
    report["data_source"] = data_source
    report["hel1os_date_range"] = [
        str(hel["time"].min()),
        str(hel["time"].max()),
    ]

    # Persist catalogs & report
    hard_out = hard.copy()
    for c in ("start_time", "peak_time", "end_time"):
        hard_out[c] = hard_out[c].astype(str)
    hard_out.to_csv(cfg.paths["catalogs"] / "hel1os_flares.csv", index=False)

    m_out = master.copy()
    for c in ("soft_peak", "hard_peak"):
        m_out[c] = m_out[c].astype(str)
    m_out.to_csv(cfg.paths["fusion"] / "master_catalog.csv", index=False)
    (cfg.paths["fusion"] / "fusion_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # ONLY regenerate the processed parquet when running from raw FITS!
    if data_source == "raw_fits":
        proc = cfg.paths["outputs"] / "processed"
        proc.mkdir(parents=True, exist_ok=True)
        hl = hel.set_index("time")
        lc = pd.DataFrame({
            "broad": hl["broad"].resample("10s").sum(),
            "hard": hl["hard"].resample("10s").sum(),
            "hr": hl["hr"].resample("10s").mean(),
        }).reset_index()
        lc.to_parquet(proc / "hel1os_lightcurve.parquet", index=False)

    if verbose:
        print("\n=== FUSION REPORT ===")
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
