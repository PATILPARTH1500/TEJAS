"""End-to-end nowcasting pipeline.

Runs: load SoLEXS -> causal flare detection -> cross-calibrate to GOES (broken
power-law fit strictly on chronological training flares) -> classify ->
validate out-of-sample -> persist catalogs and validation summary.

If the raw SoLEXS archive (``cfg.paths["raw_solexs"]``) is unavailable, this
pipeline seamlessly operates on the existing 2-year 10-second processed
``outputs/processed/lightcurve.parquet`` *without* overwriting it.

Outputs (under ``outputs/``):
  catalogs/solexs_flares.csv     one row per detected flare, with GOES class
  catalogs/validation.json       out-of-sample calibration, recovery, confusion
  processed/lightcurve.parquet   10 s annotated light curve (written only from raw)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import Config, load_config
from .solexs import load_solexs, list_days
from .detection import annotate, detect_events
from .goes import load_goes, download_goes, fetch_donki
from .calibrate import (
    align_minute,
    fit_calibration,
    attach_goes_truth,
    fit_peak_calibration,
    apply_classification,
    evaluate_classification,
    validate_recovery,
)


def _has_raw_solexs(cfg: Config) -> bool:
    root = cfg.paths["raw_solexs"]
    if not root.exists():
        return False
    try:
        return len(list_days(cfg)) > 0
    except Exception:
        return False


def _load_donki_cached(d0_iso: str, d1_iso: str, cfg: Config) -> pd.DataFrame:
    """Use cached DONKI JSON matching ``d0_iso..d1_iso`` before hitting network."""
    ext = cfg.paths["external"]
    exact = ext / f"donki_{d0_iso}_{d1_iso}.json"
    if exact.exists():
        return fetch_donki(d0_iso, d1_iso, cfg)
    # Check if any wider cached file already covers the date range.
    for f in sorted(ext.glob("donki_*.json")):
        parts = f.stem.split("_")
        if len(parts) == 3 and parts[1] <= d0_iso and parts[2] >= d1_iso:
            df = fetch_donki(parts[1], parts[2], cfg)
            return df[
                (df["peak"] >= pd.Timestamp(d0_iso))
                & (df["peak"] <= pd.Timestamp(d1_iso) + pd.Timedelta(days=1))
            ].reset_index(drop=True)
    return fetch_donki(d0_iso, d1_iso, cfg)


def _resample_lightcurve(annotated: pd.DataFrame, goes: pd.DataFrame,
                         bin_s: int = 10) -> pd.DataFrame:
    """Downsample the 1 s annotated series to ``bin_s`` and overlay GOES flux."""
    a = annotated[["time", "counts", "background", "significance"]].copy()
    a["bin"] = a["time"].dt.floor(f"{bin_s}s")
    g = a.groupby("bin").agg(
        counts=("counts", "mean"),
        background=("background", "mean"),
        significance=("significance", "max"),
    ).reset_index().rename(columns={"bin": "time"})
    g["time"] = g["time"].astype("datetime64[ns]")

    gg = goes[["time", "xrsb", "xrsa"]].dropna(subset=["xrsb"]).sort_values("time").copy()
    gg["time"] = gg["time"].astype("datetime64[ns]")
    out = pd.merge_asof(
        g.sort_values("time"),
        gg,
        on="time",
        direction="nearest",
        tolerance=pd.Timedelta("60s"),
    )
    return out


def _infer_cadence_s(df: pd.DataFrame, default_s: float = 10.0) -> float:
    dt = df["time"].diff().dt.total_seconds().dropna()
    dt = dt[dt > 0]
    if dt.empty:
        return default_s
    return float(dt.median())


def run(
    cfg: Config | None = None,
    verbose: bool = True,
    calib_method: str = "broken_power_law",
) -> dict:
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    proc_dir = cfg.paths["outputs"] / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    lc_path: Path = proc_dir / "lightcurve.parquet"

    # 1. Load + causal detect ---------------------------------------------
    if _has_raw_solexs(cfg):
        data_source = "raw_1s"
        days = list_days(cfg)
        if verbose:
            print(f"=== TEJAS nowcasting pipeline — {len(days)} raw SoLEXS days ===")
        sol = load_solexs(cfg, verbose=False)
        cadence_s = float(cfg.solexs["cadence_s"])
        is_rate = False  # raw SoLEXS COUNTS = counts per 1 s bin
        download_goes(days, cfg, verbose=False)
        goes = load_goes(cfg, verbose=False)
    elif lc_path.exists():
        data_source = "processed_10s"
        if verbose:
            print(
                f"Raw SoLEXS not found at {cfg.paths['raw_solexs']}; "
                f"using processed {lc_path} (preserving parquet intact)."
            )
        sol = pd.read_parquet(lc_path, columns=["time", "counts"])
        sol["time"] = pd.to_datetime(sol["time"])
        sol = sol.sort_values("time").drop_duplicates("time").reset_index(drop=True)
        days = sorted(sol["time"].dt.strftime("%Y%m%d").unique().tolist())
        cadence_s = _infer_cadence_s(sol, default_s=10.0)
        # lightcurve.parquet stores 10 s mean counts/s (rate), NOT counts/10s bin.
        is_rate = True
        goes_cache = cfg.paths["external"] / "goes"
        if not list(goes_cache.glob(f"g{cfg.goes['satellite']}_*.nc")):
            download_goes(days, cfg, verbose=False)
        goes = load_goes(cfg, verbose=False)
    else:
        raise FileNotFoundError(
            f"Neither raw SoLEXS ({cfg.paths['raw_solexs']}) nor processed "
            f"parquet ({lc_path}) exists."
        )

    ann = annotate(sol, cfg, count_col="counts", cadence_s=cadence_s, is_rate=is_rate)
    cat = detect_events(
        ann,
        cfg,
        count_col="counts",
        cadence_s=cadence_s,
        id_prefix="SLX",
        payload="SoLEXS",
        is_rate=is_rate,
    )
    if verbose:
        print(f"Detected {len(cat)} flares ({data_source}, cadence={cadence_s:.0f}s, is_rate={is_rate})")

    # 2. GOES truth + chronological out-of-sample calibration -------------
    minute_cal = fit_calibration(align_minute(sol, goes))
    cat = attach_goes_truth(cat, goes, cfg)
    cat = cat.sort_values("peak_time").reset_index(drop=True)

    # Chronological split on GOES-matched flares (default: last 25% held out).
    test_frac = float(cfg.forecast.get("test_fraction", 0.25))
    matched_idx = cat.index[cat["flux_goes"].notna() & (cat["flux_goes"] > 0)].to_numpy()
    split_pos = max(1, int(round(len(matched_idx) * (1.0 - test_frac))))
    split_time = pd.Timestamp(cat.loc[matched_idx[split_pos - 1], "peak_time"])

    is_matched = cat["flux_goes"].notna() & (cat["flux_goes"] > 0)
    train_mask = is_matched & (cat["peak_time"] <= split_time)
    test_mask = is_matched & (cat["peak_time"] > split_time)

    # Fit calibration STRICTLY on chronological training flares (no future GOES leak).
    train_cal_df = cat.loc[train_mask]
    peak_cal = fit_peak_calibration(train_cal_df, method=calib_method)
    cat = apply_classification(cat, peak_cal, cfg)

    cat["calib_split"] = "unmatched"
    cat.loc[train_mask, "calib_split"] = "train"
    cat.loc[test_mask, "calib_split"] = "test"

    # Evaluate nonlinear calibration: OOS (headline!), IS, and full-catalog.
    oos_eval = evaluate_classification(cat.loc[test_mask])
    is_eval = evaluate_classification(cat.loc[train_mask])
    all_eval = evaluate_classification(cat.loc[is_matched])

    # Linear log-log baseline fitted on the exact same training flares.
    lin_cal = fit_peak_calibration(train_cal_df, method="linear")
    test_lin = apply_classification(cat.loc[test_mask], lin_cal, cfg)
    lin_oos_eval = evaluate_classification(test_lin)

    # 3. Validate recovery vs DONKI ---------------------------------------
    d0, d1 = days[0], days[-1]
    d0_iso = f"{d0[:4]}-{d0[4:6]}-{d0[6:]}"
    d1_iso = f"{d1[:4]}-{d1[4:6]}-{d1[6:]}"
    donki = _load_donki_cached(d0_iso, d1_iso, cfg)
    rec = validate_recovery(cat, donki, cfg.goes["match_window_s"])

    # 4. Persist ----------------------------------------------------------
    cat_out = cat.copy()
    for col in ("start_time", "peak_time", "end_time"):
        cat_out[col] = cat_out[col].astype(str)
    cat_path = cfg.paths["catalogs"] / "solexs_flares.csv"
    cat_out.to_csv(cat_path, index=False)

    # ONLY write processed lightcurve parquet when running from raw FITS.
    if data_source == "raw_1s":
        lc = _resample_lightcurve(ann, goes)
        lc.to_parquet(lc_path, index=False)

    report = {
        "data_source": data_source,
        "cadence_s": cadence_s,
        "is_rate": is_rate,
        "n_days": len(days),
        "date_range": [str(sol["time"].min()), str(sol["time"].max())],
        "n_flares": int(len(cat)),
        "class_counts": cat["class_solexs"].astype(str).str[0].value_counts().to_dict(),
        "minute_correlation_r": round(minute_cal.r, 3),
        "minute_correlation_n": int(minute_cal.n),
        "calibration_split": {
            "method": "chronological",
            "test_fraction": test_frac,
            "split_time": str(split_time),
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
        },
        "peak_calibration": peak_cal.to_dict(),
        # Headline agreement is STRICTLY out-of-sample on held-out test flares.
        "goes_letter_class_agreement": oos_eval["letter_class_agreement"],
        "goes_letter_class_agreement_in_sample": is_eval["letter_class_agreement"],
        "by_class_accuracy": oos_eval["by_class_accuracy"],
        "confusion_matrix": oos_eval["confusion_matrix"],
        "out_of_sample": oos_eval,
        "in_sample": is_eval,
        "all_matched_train_cal": all_eval,
        "linear_baseline_oos": lin_oos_eval,
        "linear_baseline_calibration": lin_cal.to_dict(),
        "recovery": {
            "n_reference": rec["n_reference"],
            "n_recovered": rec["n_recovered"],
            "recall_overall": round(rec["recall_overall"], 3),
            "by_class": rec["by_class"],
        },
    }
    val_path = cfg.paths["catalogs"] / "validation.json"
    val_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if verbose:
        print(f"\nSaved:\n  {cat_path}\n  {val_path}")
        if data_source == "raw_1s":
            print(f"  {lc_path}")
        print("\n=== VALIDATION SUMMARY ===")
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
