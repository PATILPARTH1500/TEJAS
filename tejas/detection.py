"""Flare detection on a soft or hard X-ray light curve.

The original pipeline used a single global ``mean + 3*std`` threshold over a whole
day.  That is statistically wrong: flares are huge outliers that inflate both the
mean and the std (raising the threshold and hiding small flares), and a single
global level cannot track a background that drifts over the day.

This module uses a strictly **causal** sliding-background + exact Poisson
significance detector:

1. **Causal trailing smoothing** — trailing boxcar mean (``center=False``) with
   zero future lookahead.
2. **Causal quiescent background** — trailing rolling low quantile
   (``detection.background_quantile``, default ``0.10``) with a strictly causal
   expanding-quantile warm-up (no ``bfill()``!).  When
   ``detection.background_bias_correct`` is enabled (default ``True``), the
   Poisson lower-quantile shift ``q_obs = lam + z_q * sqrt(lam / exposure)`` is
   inverted analytically so a flat Poisson baseline yields zero mean bias while
   still rejecting flares occupying up to ``1 - q`` of the window.
3. **Exact Poisson significance** —
   - For **counts per bin** (``is_rate=False``, e.g., 1 s SoLEXS raw counts or
     10 s HEL1OS summed counts), the mean over ``eff_n`` smoothed bins has
     Poisson variance ``safe_bg / eff_n``, so
     ``sig = (smooth - bg) / sqrt(safe_bg / eff_n)``.
   - For **count rates in counts/s** (``is_rate=True``, e.g., 10 s averaged
     ``lightcurve.parquet``), each bin has exposure ``cadence_s`` seconds, so
     the variance of the smoothed mean rate is
     ``safe_bg / (eff_n * cadence_s)``.
4. **Per-segment hysteresis event extraction** — runs independently inside each
   continuous segment (never merging across observing gaps), uses actual
   timestamp differences for ``merge_gap_s``, and computes exact elapsed
   ``duration_s = (end_time - start_time).total_seconds()``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import Config, load_config


def _split_segments(times: pd.Series, cadence_s: float, max_gap_factor: float = 5.0):
    """Yield (start_idx, stop_idx) slices of contiguously-sampled data."""
    dt = times.diff().dt.total_seconds().to_numpy()
    breaks = np.where(dt > cadence_s * max_gap_factor)[0]
    bounds = [0, *breaks.tolist(), len(times)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            yield a, b


def _invert_poisson_quantile(bg_obs: np.ndarray, q: float,
                             exposure_per_bin: float) -> np.ndarray:
    """Invert ``bg_obs = lam + z_q * sqrt(lam / exposure_per_bin)`` for ``lam``.

    For ``q = 0.5`` (``z_q = 0``), returns ``bg_obs`` unchanged.  For ``q < 0.5``,
    solves the quadratic in ``u = sqrt(lam)`` so pure Poisson noise has zero
    systematic positive significance bias.  Zero/negative observed quantiles
    (instrument dropouts) remain zero rather than inventing a positive floor.
    """
    if abs(q - 0.5) < 1e-12:
        return bg_obs
    z_q = float(norm.ppf(q))
    c = z_q / np.sqrt(exposure_per_bin)
    disc = np.maximum(c * c + 4.0 * np.maximum(bg_obs, 0.0), 0.0)
    u = 0.5 * (-c + np.sqrt(disc))
    est = np.maximum(u * u, 0.0)
    return np.where(bg_obs > 0.0, est, bg_obs)


def annotate(
    df: pd.DataFrame,
    cfg: Config | None = None,
    count_col: str = "counts",
    cadence_s: float | None = None,
    is_rate: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``df`` with causal ``smooth``, ``background``, ``significance``.

    Works on any count channel (``count_col``) at any ``cadence_s``.  Set
    ``is_rate=True`` when ``count_col`` holds mean counts/s over ``cadence_s``
    bins (e.g. ``outputs/processed/lightcurve.parquet``); leave ``False`` when
    ``count_col`` holds counts per bin (raw 1 s SoLEXS, 10 s HEL1OS).
    """
    cfg = cfg or load_config()
    d = cfg.detection
    cadence = float(cadence_s if cadence_s is not None else cfg.solexs["cadence_s"])
    smooth_n = max(1, int(d["smooth_window_s"] / cadence))
    bg_n = max(1, int(d["background_window_s"] / cadence))
    min_bg = max(5, bg_n // 6)
    q = float(d.get("background_quantile", 0.10))
    bias_correct = bool(d.get("background_bias_correct", True))
    exposure_per_bin = cadence if is_rate else 1.0

    out = df.copy().reset_index(drop=True)
    n_tot = len(out)
    smooth = np.full(n_tot, np.nan, dtype="float64")
    background = np.full(n_tot, np.nan, dtype="float64")
    eff_counts = np.full(n_tot, 1.0, dtype="float64")

    counts = out[count_col].to_numpy(dtype="float64")
    for a, b in _split_segments(out["time"], cadence):
        seg_arr = counts[a:b]
        n = len(seg_arr)
        seg = pd.Series(seg_arr)

        # Strictly causal trailing boxcar smoothing (center=False).
        if smooth_n > 1:
            roll = seg.rolling(smooth_n, min_periods=1, center=False)
            sm = roll.mean().to_numpy(dtype="float64")
            en = roll.count().to_numpy(dtype="float64")
        else:
            sm = seg_arr.copy()
            en = np.where(np.isfinite(seg_arr), 1.0, np.nan)

        # Strictly causal rolling quantile + expanding warm-up (ZERO bfill).
        bg = seg.rolling(bg_n, min_periods=min_bg).quantile(q).to_numpy(copy=True)
        w = min(min_bg - 1, n)
        if w > 0:
            bg[:w] = seg.iloc[:w].expanding(min_periods=1).quantile(q).to_numpy()
        # Any remaining NaN inside warm-up (e.g. leading NaN count) stays NaN
        # or fills only from causal past expanding quantile.
        if np.isnan(bg).any():
            bg = pd.Series(bg).ffill().to_numpy()

        if bias_correct and q < 0.5:
            bg = _invert_poisson_quantile(bg, q, exposure_per_bin)

        smooth[a:b] = sm
        background[a:b] = bg
        eff_counts[a:b] = np.clip(en, 1.0, None)

    out["smooth"] = smooth
    out["background"] = background
    # Floor background variance at >= 1.0 so dead-detector / occultation zero
    # bins cannot blow up Poisson S/N on 1-2 stray dark counts.
    safe_bg = np.clip(background, 1.0, None)
    denom = np.sqrt(safe_bg / (eff_counts * exposure_per_bin))
    out["significance"] = (smooth - background) / denom
    return out


def detect_events(
    df: pd.DataFrame,
    cfg: Config | None = None,
    count_col: str = "counts",
    cadence_s: float | None = None,
    id_prefix: str = "SLX",
    payload: str = "SoLEXS",
    is_rate: bool = False,
) -> pd.DataFrame:
    """Detect flares per continuous segment and return one row per event.

    ``df`` must already be annotated by :func:`annotate` (or a raw frame, in
    which case causal annotation is performed here).
    """
    cfg = cfg or load_config()
    d = cfg.detection
    cadence = float(cadence_s if cadence_s is not None else cfg.solexs["cadence_s"])

    if "significance" not in df.columns:
        df = annotate(df, cfg, count_col=count_col, cadence_s=cadence, is_rate=is_rate)
    else:
        df = df.reset_index(drop=True)

    hi = float(d["sigma_threshold"])
    lo = float(d["end_sigma"])
    min_dur = float(d["min_duration_s"])
    merge_gap_td = np.timedelta64(int(round(float(d["merge_gap_s"]) * 1000)), "ms")

    sig = df["significance"].to_numpy(dtype="float64")
    counts = df[count_col].to_numpy(dtype="float64")
    background = df["background"].to_numpy(dtype="float64")
    times_ns = pd.to_datetime(df["time"]).to_numpy(dtype="datetime64[ns]")

    rows = []
    # Run hysteresis extraction strictly PER continuous segment so events never
    # bridge observing gaps.
    for seg_a, seg_b in _split_segments(pd.to_datetime(df["time"]), cadence):
        seg_sig = sig[seg_a:seg_b]
        above_lo = np.isfinite(seg_sig) & (seg_sig > lo)
        runs = _contiguous_true(above_lo)

        seg_events = []
        for ra, rb in runs:
            if float(np.nanmax(seg_sig[ra:rb])) < hi:
                continue  # never reached opening threshold
            seg_events.append([seg_a + ra, seg_a + rb])

        # Merge events within the SAME segment using real elapsed timestamp gap.
        merged: list[list[int]] = []
        for ea, eb in seg_events:
            if merged and (times_ns[ea] - times_ns[merged[-1][1] - 1]) <= merge_gap_td:
                merged[-1][1] = eb
            else:
                merged.append([ea, eb])

        for ea, eb in merged:
            duration_s = float((times_ns[eb - 1] - times_ns[ea]) / np.timedelta64(1, "s"))
            if duration_s < min_dur:
                continue
            seg_counts = counts[ea:eb]
            if not np.isfinite(seg_counts).any():
                continue
            peak_off = int(np.nanargmax(seg_counts))
            peak_idx = ea + peak_off
            rows.append({
                "flare_id": "",
                "payload": payload,
                "start_time": pd.Timestamp(times_ns[ea]),
                "peak_time": pd.Timestamp(times_ns[peak_idx]),
                "end_time": pd.Timestamp(times_ns[eb - 1]),
                "duration_s": duration_s,
                "peak_counts": float(counts[peak_idx]),
                "background_counts": float(background[peak_idx]),
                "peak_significance": float(np.nanmax(sig[ea:eb])),
            })

    cat = pd.DataFrame(rows)
    if not cat.empty:
        cat = cat.sort_values("start_time").reset_index(drop=True)
        cat["flare_id"] = [f"{id_prefix}-{i:04d}" for i in range(1, len(cat) + 1)]
    return cat


def _contiguous_true(mask: np.ndarray):
    """Return [start, stop) index pairs for runs of True in a boolean array."""
    if not mask.any():
        return []
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(idx[0::2], idx[1::2]))


if __name__ == "__main__":
    from .solexs import load_solexs

    cfg = load_config()
    print("Loading SoLEXS...")
    df = load_solexs(cfg, verbose=False)
    print(f"  {len(df):,} samples")
    print("Annotating + detecting...")
    ann = annotate(df, cfg)
    cat = detect_events(ann, cfg)
    print(f"\nDetected {len(cat)} flares")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(cat.head(20).to_string(index=False))
