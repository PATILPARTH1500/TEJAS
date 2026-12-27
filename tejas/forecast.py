"""Soft + hard X-ray flare onset forecasting — strictly causal, gap-aware, purged.

Key methodological guarantees:
  * **Strictly causal features** — 1-min resampling uses ``label='right', closed='right'``
    so bin ``t`` uses only samples ``<= t``. Multi-minute lags (5/15/30 min) use
    timestamp-aware backward ``merge_asof`` with a tight 2-min tolerance, returning
    ``NaN`` across real observing gaps instead of bogus cross-gap slopes.
  * **Honest HEL1OS missingness** — missing hard X-ray minutes stay ``NaN`` (never
    zero-filled!) with an explicit binary ``hel1os_available`` indicator.
  * **Flare ONSET target (``start_time``)** — predicts whether a flare begins within
    ``(t, t + horizon]`` from quiescent (non-in-flare) timestamps, so slow-rising
    flares (rise > 30 min) are never dropped from positive labels.
  * **14-day purged chronological splits** — half a solar rotation separates train,
    validation, and test partitions so no active region straddles a boundary.
  * **Honest lead times** — reports both overall ``median_lead_min`` and
    ``fresh_onset_lead_min`` + ``frac_already_active`` to expose persistent alarms.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump

from . import models
from .config import Config, load_config
from .detection import annotate
from .hel1os import load_hel1os
from .solexs import load_solexs

CLASS_ORDER = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}
DEFAULT_PURGE_DAYS = 14

# Soft X-ray (SoLEXS) precursor + causal flare-history features.
FEATURES = [
    "counts", "log_counts", "excess", "ratio",
    "mean_5", "mean_15", "mean_30",
    "std_5", "std_15", "std_30",
    "slope_5", "slope_15", "slope_30",
    "delta_5", "delta_15",
    "sig_max_15", "sig_max_30",
    "log_mean_60", "log_mean_360", "log_ratio_360",
    "accel_15", "frac_sig_gt2_60",
    "mins_since_flare", "log_mins_since_flare", "log_mins_since_m_flare",
    "flares_c_6h", "flares_c_24h",
    "flares_m_6h", "flares_m_24h", "flares_m_72h",
    "max_log_flux_6h", "max_log_flux_24h",
]

# Hard X-ray (HEL1OS) precursor features — NaN where unobserved + availability flag.
HARD_FEATURES = [
    "h_broad", "h_hard", "h_nonth", "h_hr",
    "log_h_broad", "log_h_hard", "log_h_nonth",
    "h_hard_d5", "h_hard_d15", "h_nonth_max15",
    "h_hr_mean15", "h_hr_ratio_60", "h_broad_slope15",
    "hel1os_available",
]


def _causal_lag(
    times: pd.Series,
    values: pd.Series,
    lag_min: int,
    tol_min: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal backward lookup of ``values`` at ``time - lag_min``.

    Returns ``(lagged_values, actual_dt_min)``. Any row whose nearest past sample
    at-or-before ``t - lag_min`` is further than ``tol_min`` away gets ``NaN``,
    eliminating bogus cross-gap differences and slopes.
    """
    t = pd.to_datetime(times).astype("datetime64[ns]")
    n = len(t)
    nan_arr = np.full(n, np.nan, dtype="float64")
    if n == 0:
        return nan_arr, nan_arr

    left = pd.DataFrame({
        "_target_t": t - pd.Timedelta(minutes=lag_min),
        "_t_now": t,
        "_pos": np.arange(n),
    }).sort_values("_target_t", kind="mergesort")

    right = pd.DataFrame({
        "_t_src": t,
        "_val": values.to_numpy(dtype="float64"),
    }).dropna(subset=["_val"]).sort_values("_t_src", kind="mergesort")

    if right.empty:
        return nan_arr, nan_arr

    merged = pd.merge_asof(
        left,
        right,
        left_on="_target_t",
        right_on="_t_src",
        direction="backward",
        tolerance=pd.Timedelta(minutes=tol_min),
    )

    pos = merged["_pos"].to_numpy()
    lag_val = np.empty(n, dtype="float64")
    lag_val[pos] = merged["_val"].to_numpy(dtype="float64")

    dt_s = (merged["_t_now"] - merged["_t_src"]).dt.total_seconds().to_numpy(dtype="float64")
    dt_min = np.empty(n, dtype="float64")
    dt_min[pos] = dt_s / 60.0
    return lag_val, dt_min


def _processed_path(cfg: Config, filename: str) -> Path:
    return cfg.paths["outputs"] / "processed" / filename


def minute_series(cfg: Config | None = None) -> pd.DataFrame:
    """Strictly causal 1-minute SoLEXS series (counts, background, significance).

    Falls back to ``outputs/processed/lightcurve.parquet`` when raw FITS folders
    are absent, re-running causal ``detection.annotate`` at the 10-second parquet
    cadence so background and significance are guaranteed strictly causal.
    """
    cfg = cfg or load_config()
    try:
        raw_dir = cfg.paths["raw_solexs"]
        if not raw_dir.exists():
            raise FileNotFoundError(f"{raw_dir} does not exist")
        raw = load_solexs(cfg, verbose=False)
        ann = annotate(raw, cfg)
    except FileNotFoundError:
        pq = _processed_path(cfg, "lightcurve.parquet")
        if not pq.exists():
            raise FileNotFoundError(
                f"Neither raw SoLEXS ({cfg.paths['raw_solexs']}) nor "
                f"processed parquet ({pq}) was found."
            )
        lc = pd.read_parquet(pq, columns=["time", "counts"])
        lc = lc.dropna(subset=["counts"]).sort_values("time").reset_index(drop=True)
        dt_med = float(lc["time"].diff().dt.total_seconds().median())
        cadence_s = dt_med if np.isfinite(dt_med) and dt_med > 0 else 10.0
        ann = annotate(lc, cfg, cadence_s=cadence_s, is_rate=True)

    ann = ann.set_index("time")
    # label="right", closed="right": bin timestamp t aggregates (t-1min, t] -> strictly causal.
    out = pd.DataFrame({
        "counts": ann["counts"].resample("1min", label="right", closed="right").mean(),
        "background": ann["background"].resample("1min", label="right", closed="right").mean(),
        "significance": ann["significance"].resample("1min", label="right", closed="right").max(),
    }).dropna(subset=["counts"]).reset_index()
    return out


def hel1os_minute_features(cfg: Config | None = None) -> pd.DataFrame:
    """Strictly causal, gap-aware 1-minute HEL1OS hard X-ray precursor features.

    Falls back to ``outputs/processed/hel1os_lightcurve.parquet`` when raw HEL1OS
    FITS folders are absent. Unobserved minutes are dropped (staying ``NaN`` upon
    left-merge onto SoLEXS) rather than zero-filled.
    """
    cfg = cfg or load_config()
    used_parquet = False
    try:
        raw_dir = cfg.paths["raw_hel1os"]
        if not raw_dir.exists():
            raise FileNotFoundError(f"{raw_dir} does not exist")
        hel = load_hel1os(cfg, verbose=False)
    except FileNotFoundError:
        pq = _processed_path(cfg, "hel1os_lightcurve.parquet")
        if not pq.exists():
            raise FileNotFoundError(
                f"Neither raw HEL1OS ({cfg.paths['raw_hel1os']}) nor "
                f"processed parquet ({pq}) was found."
            )
        hel = pd.read_parquet(pq)
        used_parquet = True

    # In the 10-second processed parquet, multi-minute observing gaps were originally
    # zero-filled in broad/hard while hr remained NaN. Strip those artificial gap rows
    # so missingness reflects genuine instrument coverage.
    if used_parquet and "hr" in hel.columns:
        hel = hel[hel["hr"].notna()].copy()

    hel = hel.sort_values("time").set_index("time")

    h_broad = hel["broad"].resample("1min", label="right", closed="right").sum(min_count=1)
    h_hard = hel["hard"].resample("1min", label="right", closed="right").sum(min_count=1)

    if "b_30_40" in hel.columns and "b_40_60" in hel.columns:
        nonth = hel["b_30_40"] + hel["b_40_60"]
        h_nonth = nonth.resample("1min", label="right", closed="right").sum(min_count=1)
    else:
        # Processed parquet exposes >20 keV hard channel as the nonthermal band.
        h_nonth = h_hard.copy()

    if "soft" in hel.columns:
        h_soft = hel["soft"].resample("1min", label="right", closed="right").sum(min_count=1)
        h_hr = h_hard / np.clip(h_soft, 1.0, None)
    elif "hr" in hel.columns:
        h_hr = hel["hr"].resample("1min", label="right", closed="right").mean()
    else:
        h_hr = h_hard / np.clip(h_broad - h_hard, 1.0, None)

    res = pd.DataFrame({
        "h_broad": h_broad,
        "h_hard": h_hard,
        "h_nonth": h_nonth,
        "h_hr": h_hr,
    }).dropna(subset=["h_broad"])

    res["h_nonth_max15"] = res["h_nonth"].rolling("15min").max()
    res["h_hr_mean15"] = res["h_hr"].rolling("15min").mean()
    h_hr_mean60 = res["h_hr"].rolling("60min", min_periods=1).mean()
    res["h_hr_ratio_60"] = res["h_hr"] / (h_hr_mean60 + 0.05)
    res["log_h_broad"] = np.log1p(np.clip(res["h_broad"].to_numpy(dtype="float64"), 0.0, None))
    res["log_h_hard"] = np.log1p(np.clip(res["h_hard"].to_numpy(dtype="float64"), 0.0, None))
    res["log_h_nonth"] = np.log1p(np.clip(res["h_nonth"].to_numpy(dtype="float64"), 0.0, None))

    res = res.reset_index()
    h5, _ = _causal_lag(res["time"], res["h_hard"], lag_min=5)
    h15, _ = _causal_lag(res["time"], res["h_hard"], lag_min=15)
    b15, dt15 = _causal_lag(res["time"], res["h_broad"], lag_min=15)

    res["h_hard_d5"] = res["h_hard"].to_numpy(dtype="float64") - h5
    res["h_hard_d15"] = res["h_hard"].to_numpy(dtype="float64") - h15
    res["h_broad_slope15"] = (res["h_broad"].to_numpy(dtype="float64") - b15) / dt15
    res["hel1os_available"] = 1.0
    return res


def make_features(m: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal, gap-aware precursor features on a 1-min SoLEXS series."""
    df = m.copy().sort_values("time").reset_index(drop=True)
    times = df["time"]
    c_arr = df["counts"].to_numpy(dtype="float64")
    bg_arr = df["background"].to_numpy(dtype="float64")

    df["log_counts"] = np.log10(np.clip(c_arr, 1.0, None))
    df["excess"] = c_arr - bg_arr
    df["ratio"] = c_arr / np.clip(bg_arr, 1.0, None)

    # Time-based trailing rolling statistics are strictly causal and gap-aware.
    idx_df = df.set_index("time")
    c_ser = idx_df["counts"]
    lc_ser = idx_df["log_counts"]
    sig_ser = idx_df["significance"]
    for w in (5, 15, 30):
        win = f"{w}min"
        df[f"mean_{w}"] = c_ser.rolling(win).mean().to_numpy()
        df[f"std_{w}"] = c_ser.rolling(win).std().to_numpy()
    df["sig_max_15"] = sig_ser.rolling("15min").max().to_numpy()
    df["sig_max_30"] = sig_ser.rolling("30min").max().to_numpy()
    df["log_mean_60"] = lc_ser.rolling("60min", min_periods=1).mean().to_numpy()
    df["log_mean_360"] = lc_ser.rolling("360min", min_periods=1).mean().to_numpy()
    df["log_ratio_360"] = df["log_counts"].to_numpy() - df["log_mean_360"].to_numpy()
    df["frac_sig_gt2_60"] = (sig_ser > 2.0).astype("float64").rolling("60min", min_periods=1).mean().to_numpy()

    # Strictly causal timestamp-aware lag differences & slopes (NaN across gaps!).
    for w in (5, 15, 30):
        lag_val, dt_min = _causal_lag(times, df["counts"], lag_min=w, tol_min=2.0)
        diff = c_arr - lag_val
        df[f"slope_{w}"] = diff / dt_min
        if w in (5, 15):
            df[f"delta_{w}"] = diff
    df["accel_15"] = df["slope_5"] - df["slope_15"]

    return df


def make_labels(m: pd.DataFrame, events: pd.Series, horizon_min: int) -> np.ndarray:
    """y(t) = 1 iff a target flare onset occurs in (t, t + horizon] (vectorised)."""
    times = pd.to_datetime(m["time"]).to_numpy(dtype="datetime64[ns]")
    ev = np.sort(pd.to_datetime(events).to_numpy(dtype="datetime64[ns]"))
    y = np.zeros(len(times), dtype=int)
    if len(ev) == 0:
        return y
    horizon = np.timedelta64(horizon_min, "m")
    lo = np.searchsorted(ev, times, side="right")
    valid = lo < len(ev)
    nxt = ev[np.where(valid, lo, 0)]
    y[valid & (nxt <= times + horizon)] = 1
    return y


def _load_catalog(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(
        cfg.paths["catalogs"] / "solexs_flares.csv",
        parse_dates=["start_time", "peak_time", "end_time"],
    )


def target_onsets(cfg: Config, target_class: str = "M") -> pd.Series:
    """Onset timestamps (``start_time``) of flares with GOES/SoLEXS class >= target_class."""
    cat = _load_catalog(cfg)
    cutoff = CLASS_ORDER.get(target_class, 2)
    letter = cat["class_goes"].fillna(cat["class_solexs"]).str[0]
    mask = letter.map(lambda c: CLASS_ORDER.get(c, 0)) >= cutoff
    return cat.loc[mask, "start_time"].astype("datetime64[ns]").reset_index(drop=True)


def completed_flare_ends(cfg: Config, target_class: str = "C") -> pd.Series:
    """End timestamps (``end_time``) of flares >= target_class for causal recency."""
    cat = _load_catalog(cfg)
    cutoff = CLASS_ORDER.get(target_class, 2)
    letter = cat["class_goes"].fillna(cat["class_solexs"]).str[0]
    mask = letter.map(lambda c: CLASS_ORDER.get(c, 0)) >= cutoff
    return cat.loc[mask, "end_time"].astype("datetime64[ns]").reset_index(drop=True)


def flare_intervals(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """(start, end) datetime arrays of every detected soft flare (any class)."""
    cat = _load_catalog(cfg)
    return (
        cat["start_time"].to_numpy(dtype="datetime64[ns]"),
        cat["end_time"].to_numpy(dtype="datetime64[ns]"),
    )


def in_flare_mask(times: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Boolean: is ``t`` inside any ``[start, end]`` flare interval (a flare in progress)."""
    times = np.asarray(times, dtype="datetime64[ns]")
    if len(starts) == 0:
        return np.zeros(len(times), dtype=bool)
    starts = np.asarray(starts, dtype="datetime64[ns]")
    ends = np.asarray(ends, dtype="datetime64[ns]")
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    idx = np.searchsorted(starts, times, side="right") - 1
    out = np.zeros(len(times), dtype=bool)
    v = idx >= 0
    out[v] = times[v] <= ends[idx[v]]
    return out


def add_time_since_flare(m: pd.DataFrame, events: pd.Series) -> pd.DataFrame:
    """Minutes since the most recent *past* completed flare timestamp strictly <= t."""
    times = pd.to_datetime(m["time"]).to_numpy(dtype="datetime64[ns]")
    ev = np.sort(pd.to_datetime(events).to_numpy(dtype="datetime64[ns]"))
    mins = np.full(len(times), 1e4, dtype="float64")
    if len(ev) > 0:
        idx = np.searchsorted(ev, times, side="right") - 1
        valid = idx >= 0
        mins[valid] = (times[valid] - ev[idx[valid]]) / np.timedelta64(1, "m")
    out = m.copy()
    out["mins_since_flare"] = np.clip(mins, 0.0, 1e4)
    out["log_mins_since_flare"] = np.log1p(out["mins_since_flare"])
    return out


def add_flare_history(m: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal trailing flare-rate & peak-fluence history (uses end_time <= t).

    Uses SoLEXS-only calibrated ``flux_pred`` (never future GOES ground truth) and
    completed flare ``end_time <= t`` so active or future flares never leak in.
    """
    times = pd.to_datetime(m["time"]).to_numpy(dtype="datetime64[ns]")
    out = m.copy()

    cat_s = cat.dropna(subset=["end_time"]).sort_values("end_time").reset_index(drop=True)
    ends_all = cat_s["end_time"].to_numpy(dtype="datetime64[ns]")
    letters = cat_s["class_solexs"].fillna("A0").astype(str).str[0]
    rank = letters.map(lambda c: CLASS_ORDER.get(c, 0)).to_numpy()
    flux_col = "flux_pred" if "flux_pred" in cat_s.columns else "peak_counts"
    log_flux = np.log10(np.clip(cat_s[flux_col].to_numpy(dtype="float64"), 1e-9, None))

    ends_c = ends_all[rank >= CLASS_ORDER["C"]]
    ends_m = ends_all[rank >= CLASS_ORDER["M"]]

    def _count_in_window(ev: np.ndarray, hours: int) -> np.ndarray:
        if len(ev) == 0:
            return np.zeros(len(times), dtype="float64")
        hi = np.searchsorted(ev, times, side="right")
        lo = np.searchsorted(ev, times - np.timedelta64(hours, "h"), side="right")
        return (hi - lo).astype("float64")

    # Minutes since last completed M+ flare (log-scaled)
    mins_m = np.full(len(times), 1e4, dtype="float64")
    if len(ends_m) > 0:
        idx_m = np.searchsorted(ends_m, times, side="right") - 1
        vm = idx_m >= 0
        mins_m[vm] = (times[vm] - ends_m[idx_m[vm]]) / np.timedelta64(1, "m")
    out["log_mins_since_m_flare"] = np.log1p(np.clip(mins_m, 0.0, 1e4))

    out["flares_c_6h"] = _count_in_window(ends_c, 6)
    out["flares_c_24h"] = _count_in_window(ends_c, 24)
    out["flares_m_6h"] = _count_in_window(ends_m, 6)
    out["flares_m_24h"] = _count_in_window(ends_m, 24)
    out["flares_m_72h"] = _count_in_window(ends_m, 72)

    # Trailing max log10(flux_pred) of completed flares in 6h and 24h windows
    def _max_flux_in_window(hours: int) -> np.ndarray:
        res = np.full(len(times), -8.0, dtype="float64")
        if len(ends_all) == 0:
            return res
        hi = np.searchsorted(ends_all, times, side="right")
        lo = np.searchsorted(ends_all, times - np.timedelta64(hours, "h"), side="right")
        has = hi > lo
        # Sparse table / segment max via vectorized block loop over unique (lo, hi) spans
        if not has.any():
            return res
        # Fast monotone-deque sweep over sorted timestamps (O(N + M))
        from collections import deque
        dq: deque[int] = deque()
        e_ptr = 0
        n_ev = len(ends_all)
        win_ns = np.timedelta64(hours, "h")
        for i in range(len(times)):
            ti = times[i]
            while e_ptr < n_ev and ends_all[e_ptr] <= ti:
                fv = log_flux[e_ptr]
                while dq and log_flux[dq[-1]] <= fv:
                    dq.pop()
                dq.append(e_ptr)
                e_ptr += 1
            cutoff = ti - win_ns
            while dq and ends_all[dq[0]] <= cutoff:
                dq.popleft()
            if dq:
                res[i] = log_flux[dq[0]]
        return res

    out["max_log_flux_6h"] = _max_flux_in_window(6)
    out["max_log_flux_24h"] = _max_flux_in_window(24)
    return out


def build_panel(
    cfg: Config,
    recency_class: str = "C",
    drop_in_flare: bool = True,
    subset_days: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build the shared strictly causal soft+hard 1-min feature panel.

    Returns ``(panel_df, quiescent_mask)``. When ``drop_in_flare=True``, in-flare
    rows are removed and ``quiescent_mask`` is all-True over the returned frame.
    Missing HEL1OS features remain ``NaN`` with binary ``hel1os_available``.
    """
    m = minute_series(cfg)
    m = make_features(m)
    cat = _load_catalog(cfg)
    m = add_time_since_flare(m, completed_flare_ends(cfg, recency_class))
    m = add_flare_history(m, cat)

    hard = hel1os_minute_features(cfg)
    merge_cols = [c for c in HARD_FEATURES if c != "hel1os_available"]
    m = m.merge(hard[["time"] + merge_cols], on="time", how="left")
    # NEVER zero-fill missing HEL1OS features — keep NaN + explicit binary mask!
    m["hel1os_available"] = m["h_broad"].notna().astype("float64")

    m = m.dropna(subset=FEATURES).reset_index(drop=True)
    if subset_days:
        days = pd.to_datetime(m["time"]).dt.normalize()
        m = m[days >= days.max() - pd.Timedelta(days=subset_days)].reset_index(drop=True)

    st, en = flare_intervals(cfg)
    quiescent = ~in_flare_mask(m["time"].to_numpy(), st, en)
    if drop_in_flare:
        m = m[quiescent].reset_index(drop=True)
        return m, np.ones(len(m), dtype=bool)
    return m, quiescent


def purged_train_test_split(
    df: pd.DataFrame,
    test_fraction: float = 0.25,
    purge_days: int = DEFAULT_PURGE_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Chronological train/test split with a ``purge_days`` embargo gap."""
    t = pd.to_datetime(df["time"])
    test_start = t.quantile(1.0 - test_fraction)
    train_end = test_start - pd.Timedelta(days=purge_days)
    tr = df[t <= train_end].copy()
    te = df[t >= test_start].copy()
    info = {
        "train_end": str(train_end),
        "test_start": str(test_start),
        "purge_days": int(purge_days),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
    }
    return tr, te, info


def purged_three_way_split(
    times: pd.Series,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    purge_days: int = DEFAULT_PURGE_DAYS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Chronological train / val / test masks with ``purge_days`` gap between every boundary."""
    t = pd.to_datetime(times)
    train_end = t.quantile(train_frac)
    val_start = train_end + pd.Timedelta(days=purge_days)
    val_end = t.quantile(train_frac + val_frac)
    test_start = val_end + pd.Timedelta(days=purge_days)

    train_mask = (t <= train_end).to_numpy()
    val_mask = ((t >= val_start) & (t <= val_end)).to_numpy()
    test_mask = (t >= test_start).to_numpy()

    info = {
        "train_end": str(train_end),
        "val_start": str(val_start),
        "val_end": str(val_end),
        "test_start": str(test_start),
        "purge_days": int(purge_days),
    }
    return train_mask, val_mask, test_mask, info


def lead_times(
    test: pd.DataFrame,
    prob: np.ndarray,
    onsets: pd.Series,
    threshold: float,
    horizon_min: int,
    pre_window_min: int = 5,
) -> dict:
    """Honest lead-time diagnostics separating fresh alerts from already-active alarms.

    Reports BOTH:
      * ``median_lead_min`` — first active alert in ``[onset - horizon, onset]``
      * ``fresh_onset_lead_min`` & ``frac_already_active`` — fraction of caught
        flares where an alert was already firing before ``onset - horizon`` vs
        a fresh alert transition inside the forecast window.
    """
    t = pd.to_datetime(test["time"]).to_numpy(dtype="datetime64[ns]")
    prob = np.asarray(prob, dtype="float64")
    if len(t) == 0:
        return {
            "n_flares": 0, "n_caught": 0, "event_recall": None,
            "median_lead_min": None, "mean_lead_min": None, "max_lead_min": None,
            "n_fresh_alerts": 0, "n_already_active": 0,
            "frac_already_active": None, "fresh_onset_lead_min": None,
            "leads": [],
        }

    horizon = np.timedelta64(horizon_min, "m")
    pre_buf = np.timedelta64(pre_window_min, "m")
    ev = pd.to_datetime(onsets).to_numpy(dtype="datetime64[ns]")
    in_test = (ev >= t.min()) & (ev <= t.max())
    ev_list = np.sort(ev[in_test])

    leads, fresh_leads = [], []
    caught, n_already = 0, 0
    for p in ev_list:
        window = (t >= p - horizon) & (t <= p)
        if not window.any():
            continue
        fired = window & (prob >= threshold)
        if not fired.any():
            continue

        win_idxs = np.flatnonzero(window)
        fired_idxs = np.flatnonzero(fired)
        first_idx = fired_idxs[0]
        lead_m = float((p - t[first_idx]) / np.timedelta64(1, "m"))
        leads.append(lead_m)
        caught += 1

        # Was the alarm already firing right before the forecast window opened?
        pre_win = (t >= p - horizon - pre_buf) & (t < p - horizon)
        already_active = (first_idx == win_idxs[0]) and bool((pre_win & (prob >= threshold)).any())
        if already_active:
            n_already += 1
        else:
            fresh_leads.append(lead_m)

    leads_arr = np.array(leads, dtype="float64")
    fresh_arr = np.array(fresh_leads, dtype="float64")
    return {
        "n_flares": int(len(ev_list)),
        "n_caught": int(caught),
        "event_recall": round(caught / len(ev_list), 3) if len(ev_list) else None,
        "median_lead_min": round(float(np.median(leads_arr)), 1) if len(leads_arr) else None,
        "mean_lead_min": round(float(np.mean(leads_arr)), 1) if len(leads_arr) else None,
        "max_lead_min": round(float(np.max(leads_arr)), 1) if len(leads_arr) else None,
        "n_fresh_alerts": int(len(fresh_arr)),
        "n_already_active": int(n_already),
        "frac_already_active": round(n_already / caught, 3) if caught else None,
        "fresh_onset_lead_min": round(float(np.median(fresh_arr)), 1) if len(fresh_arr) else None,
        "leads": leads_arr.tolist(),
    }


def alarm_episodes(
    times: np.ndarray,
    fire: np.ndarray,
    merge_gap_min: int = 10,
) -> list[tuple]:
    """Contiguous 'alert firing' runs, merged across short gaps -> (start, end)."""
    if not fire.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], fire.view(np.int8), [0]))))
    runs = [[a, b] for a, b in zip(edges[0::2], edges[1::2])]
    gap = np.timedelta64(merge_gap_min, "m")
    merged = [runs[0]]
    for a, b in runs[1:]:
        if times[a] - times[merged[-1][1] - 1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(times[a], times[b - 1]) for a, b in merged]


def event_skill(
    times: np.ndarray,
    prob: np.ndarray,
    onsets,
    threshold: float,
    horizon_min: int,
    merge_gap_min: int = 10,
) -> dict:
    """Operational, event-based skill (flare onset recall + false alarm episodes/day)."""
    times = np.asarray(times, dtype="datetime64[ns]")
    if len(times) == 0:
        return {}
    horizon = np.timedelta64(horizon_min, "m")
    fire = np.asarray(prob, dtype="float64") >= threshold
    lo, hi = times.min(), times.max()
    ev = np.sort(pd.to_datetime(onsets).to_numpy(dtype="datetime64[ns]"))
    ev = ev[(ev >= lo) & (ev <= hi)]

    caught = sum(bool(((times >= p - horizon) & (times <= p) & fire).any()) for p in ev)
    episodes = alarm_episodes(times, fire, merge_gap_min)
    n_false = sum(
        0 if np.any((ev >= s) & (ev <= e + horizon)) else 1
        for s, e in episodes
    )
    n_days = max(float((hi - lo) / np.timedelta64(1, "D")), 1e-9)
    return {
        "n_flares": int(len(ev)),
        "n_caught": int(caught),
        "event_recall": round(caught / len(ev), 3) if len(ev) else None,
        "n_alarms": len(episodes),
        "n_false_alarms": int(n_false),
        "false_alarms_per_day": round(n_false / n_days, 2),
        "episode_precision": round(1 - n_false / len(episodes), 3) if episodes else None,
    }


def _evaluate(name, tr, te, features, onsets, horizon, m_full, n_bootstrap: int = 0):
    """models.fit_eval + honest lead-time + full-series probabilities."""
    r = models.fit_eval(name, tr, te, features, n_bootstrap=n_bootstrap)
    lead = lead_times(te, r["prob_test"], onsets, r["thr"], horizon)
    r["lead"] = {k: v for k, v in lead.items() if k != "leads"}
    r["lead_raw"] = lead["leads"]
    r["prob_full"] = r["model"].predict_proba(m_full[features])[:, 1]
    return r


def _importances(name, train, features, model_kwargs: dict | None = None):
    """Feature importances (tree) or |coef| (logistic) from a raw fit."""
    raw = models.make_model(name, **(model_kwargs or {}))
    raw.fit(train[features], train["target"])
    est = raw.steps[-1][1] if hasattr(raw, "steps") else raw
    if hasattr(est, "coef_"):
        vals = np.abs(est.coef_[0])
    elif hasattr(est, "feature_importances_"):
        vals = est.feature_importances_
    else:
        vals = np.zeros(len(features))
    vals = np.asarray(vals, dtype="float64")
    if vals.sum() > 0:
        vals = vals / vals.sum()
    order = np.argsort(vals)[::-1]
    return [
        {"feature": features[i], "importance": round(float(vals[i]), 3)}
        for i in order[:10]
    ]


def run(cfg: Config | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    horizons = cfg.forecast.get("horizons_min", [15, 30, 60, 120])
    primary = cfg.forecast.get("primary_horizon_min", horizons[0])
    test_frac = cfg.forecast["test_fraction"]
    purge_days = int(cfg.forecast.get("purge_days", DEFAULT_PURGE_DAYS))
    target_class = cfg.forecast.get("target_class", "M")
    candidates = cfg.forecast.get("models", ["logistic", "rf", "lgbm"])

    onsets = target_onsets(cfg, target_class)
    if verbose:
        print(f"Forecasting {target_class}+ flare ONSETS: {len(onsets)} target events")

    m, _ = build_panel(cfg, recency_class="C", drop_in_flare=True)
    if verbose:
        h_cov = float(m["hel1os_available"].mean())
        print(f"Quiescent samples: {len(m):,} | HEL1OS coverage: {100*h_cov:.1f}%")

    feats_both = FEATURES + HARD_FEATURES

    # 1) Model comparison + baselines at the primary horizon (14-day purged split).
    m["target"] = make_labels(m, onsets, primary)
    tr, te, split_info = purged_train_test_split(
        m, test_fraction=test_frac, purge_days=purge_days
    )
    split = split_info["test_start"]

    baselines = {
        "climatology": models.climatology_baseline(
            tr["target"].to_numpy(), te["target"].to_numpy(),
            times_test=te["time"], n_bootstrap=200,
        ),
        "persistence": models.persistence_baseline(
            tr, te, purge_days=purge_days, n_bootstrap=200,
        )["metrics"],
    }

    model_comparison = {}
    for name in candidates:
        try:
            model_comparison[name] = models.fit_eval(
                name, tr, te, feats_both, purge_days=purge_days, n_bootstrap=200
            )["metrics"]
        except Exception as exc:
            if verbose:
                print(f"  model {name} skipped: {exc}")
    best = max(model_comparison, key=lambda n: model_comparison[n]["ROC_AUC"] or 0.0)

    # 2) Skill vs lead-time with the best model: soft vs soft+hard.
    keep = [
        "TSS", "HSS", "ROC_AUC", "PR_AUC", "Brier", "Brier_climatology", "BSS",
        "precision", "TPR_recall", "false_alarm_ratio",
    ]
    sweep, primary_soft, primary_both = [], None, None
    for hz in horizons:
        m["target"] = make_labels(m, onsets, hz)
        tr_h, te_h, _ = purged_train_test_split(
            m, test_fraction=test_frac, purge_days=purge_days
        )
        n_boot = 200 if hz == primary else 0
        s = _evaluate(best, tr_h, te_h, FEATURES, onsets, hz, m, n_bootstrap=n_boot)
        b = _evaluate(best, tr_h, te_h, feats_both, onsets, hz, m, n_bootstrap=n_boot)
        sweep.append({
            "horizon_min": hz,
            "soft": {k: s["metrics"][k] for k in keep},
            "soft_plus_hard": {k: b["metrics"][k] for k in keep},
            "median_lead_min": b["lead"]["median_lead_min"],
            "fresh_onset_lead_min": b["lead"]["fresh_onset_lead_min"],
            "frac_already_active": b["lead"]["frac_already_active"],
            "event_recall": b["lead"]["event_recall"],
        })
        if hz == primary:
            primary_soft, primary_both = s, b

    # 3) Purged walk-forward (expanding-window) CV at primary horizon.
    m["target"] = make_labels(m, onsets, primary)
    walkfwd = models.walk_forward(best, m, feats_both, n_splits=5, purge_days=purge_days)

    report = {
        "target_class": f"{target_class}+",
        "target_event": "start_time",
        "purge_days": purge_days,
        "train_end": split_info["train_end"],
        "split_time": split,
        "n_train": split_info["n_train"],
        "n_test": split_info["n_test"],
        "hel1os_coverage_frac": round(float(m["hel1os_available"].mean()), 3),
        "primary_horizon_min": primary,
        "best_model": best,
        "baselines": baselines,
        "model_comparison": model_comparison,
        "walk_forward_cv": walkfwd,
        "skill_vs_leadtime": sweep,
        "primary_soft_only": primary_soft["metrics"],
        "primary_soft_plus_hard": primary_both["metrics"],
        "fusion_benefit": {
            "ROC_AUC_gain": round(
                (primary_both["metrics"]["ROC_AUC"] or 0.0)
                - (primary_soft["metrics"]["ROC_AUC"] or 0.0), 4
            ),
            "PR_AUC_gain": round(
                (primary_both["metrics"]["PR_AUC"] or 0.0)
                - (primary_soft["metrics"]["PR_AUC"] or 0.0), 4
            ),
            "BSS_gain": round(
                (primary_both["metrics"]["BSS"] or 0.0)
                - (primary_soft["metrics"]["BSS"] or 0.0), 4
            ),
            "precision_gain": round(
                (primary_both["metrics"]["precision"] or 0.0)
                - (primary_soft["metrics"]["precision"] or 0.0), 3
            ),
            "false_alarm_drop": round(
                primary_soft["metrics"]["false_alarm_ratio"]
                - primary_both["metrics"]["false_alarm_ratio"], 3
            ),
        },
        "primary_lead_time": primary_both["lead"],
        "top_features": _importances(best, tr, feats_both),
    }

    dump(
        {
            "model": primary_both["model"],
            "features": feats_both,
            "threshold": primary_both["thr"],
            "horizon_min": primary,
            "model_name": best,
            "target_event": "start_time",
        },
        cfg.paths["models"] / "flare_forecaster.joblib",
    )
    out_dir = cfg.paths["forecasting"]
    (out_dir / "forecast_metrics.json").write_text(json.dumps(report, indent=2))
    prob_series = m[["time"]].copy()
    prob_series["prob"] = primary_both["prob_full"]
    prob_series["in_test"] = pd.to_datetime(prob_series["time"]) >= pd.Timestamp(split)
    prob_series.to_parquet(out_dir / "forecast_probability.parquet", index=False)
    pd.DataFrame({"lead_min": primary_both["lead_raw"]}).to_csv(
        out_dir / "lead_times.csv", index=False
    )

    if verbose:
        print("=== FORECAST (chronological, 14-day purged, onset target) ===")
        print(f"{target_class}+ | primary {primary} min | best model: {best}")
        for nm, mt in model_comparison.items():
            print(
                f"  {nm:>10}: AUC={mt['ROC_AUC']} PR-AUC={mt['PR_AUC']} "
                f"TSS={mt['TSS']} Brier={mt['Brier']} BSS={mt['BSS']}"
            )
    return report


if __name__ == "__main__":
    run()
