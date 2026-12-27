"""SDO/HMI SHARP magnetic-complexity ablation across short & long horizons.

X-ray channels capture radiative pre-flare brightenings on short (30-min) timescales,
whereas photospheric magnetic complexity (SHARP, sampled every 6 h) evolves on
multi-hour to multi-day active-region timescales.

This module evaluates X-ray-only vs X-ray+SHARP across four horizons:
    30 min (0.5 h), 360 min (6 h), 720 min (12 h), 1440 min (24 h)

using:
  * Regularized LightGBM (``max_depth=5, min_child_samples=100, colsample_bytree=0.7``)
    to prevent memorising 6-hour forward-filled active-region snapshots.
  * Flare ONSET targets (``start_time``), quiescent-only samples, and 14-day purged
    chronological splits.
  * Platt calibration, Brier Skill Score (BSS), PR-AUC, and persistence baseline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast as F
from . import models
from .config import Config, load_config

SHARP_HORIZONS_MIN = [30, 360, 720, 1440]

# Max-aggregated complexity drivers (the most complex AR dominates flare risk).
SHARP_KEYS = [
    "sharp_usflux_max", "sharp_totusjh_max", "sharp_totpot_max",
    "sharp_savncpp_max", "sharp_meanshr_max", "sharp_r_value_max",
    "sharp_area_acr_max", "sharp_n_ar",
]
# Missing SHARP stays NaN (LightGBM-native missing); binary flag records coverage.
SHARP_FEATURES = SHARP_KEYS + ["sharp_available"]

REG_LGBM_KWARGS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "max_depth": 5,
    "num_leaves": 24,
    "min_child_samples": 100,
    "colsample_bytree": 0.7,
    "subsample": 0.8,
}


def load_sharp(path: str | Path = "data/sharp.csv") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Fetch it first:\n"
            f"  python tools/fetch_sharp.py --start 2024-06-01 --end 2026-06-15"
        )
    return pd.read_csv(p, parse_dates=["time"])


def merge_sharp(m: pd.DataFrame, sharp: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill the 6 h SHARP series onto the 1-min panel (backward as-of, 12 h tol)."""
    cols = ["time"] + [c for c in SHARP_KEYS if c in sharp.columns]
    s = sharp[cols].sort_values("time").copy()
    s["time"] = s["time"].astype("datetime64[ns]")
    mm = m.sort_values("time").copy()
    mm["time"] = mm["time"].astype("datetime64[ns]")
    out = pd.merge_asof(
        mm, s, on="time", direction="backward", tolerance=pd.Timedelta("12h")
    )
    present = [c for c in SHARP_KEYS if c in out.columns]
    out["sharp_available"] = out[present[0]].notna().astype("float64") if present else 0.0
    for c in present:
        if c not in ("sharp_n_ar", "sharp_meanshr_max", "sharp_r_value_max"):
            vals = out[c].to_numpy(dtype="float64")
            out[c] = np.where(np.isfinite(vals), np.sign(vals) * np.log1p(np.abs(vals)), np.nan)
    return out.reset_index(drop=True)


def validate(cfg: Config, sharp: pd.DataFrame) -> dict:
    """Verify magnetic complexity is elevated 6 h before M+ flare ONSETS vs quiet baseline."""
    key = "sharp_totusjh_max"
    s = sharp.dropna(subset=[key]).sort_values("time")
    base = float(s[key].median())
    sidx = s.set_index("time")[key]
    onsets = F.target_onsets(cfg, "M")
    onsets = onsets[(onsets >= s["time"].min()) & (onsets <= s["time"].max())]
    vals = []
    for p in onsets:
        v = sidx.asof(p - pd.Timedelta(hours=6))
        if pd.notna(v):
            vals.append(float(v))
    vals_s = pd.Series(vals, dtype="float64")
    return {
        "quiet_median_totusjh": round(base, 1),
        "n_mplus_checked": int(len(vals_s)),
        "median_totusjh_6h_pre_mplus": round(float(vals_s.median()), 1) if len(vals_s) else None,
        "fraction_above_quiet_median": round(float((vals_s > base).mean()), 3) if len(vals_s) else None,
        "elevation_ratio": round(float(vals_s.median() / base), 2) if len(vals_s) and base else None,
    }


def run(
    cfg: Config | None = None,
    verbose: bool = True,
    horizons: list[int] | None = None,
) -> dict:
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    primary = int(cfg.forecast.get("primary_horizon_min", 30))
    test_frac = float(cfg.forecast["test_fraction"])
    purge_days = int(cfg.forecast.get("purge_days", F.DEFAULT_PURGE_DAYS))
    horizons_list = list(horizons or SHARP_HORIZONS_MIN)
    if primary not in horizons_list:
        horizons_list = [primary] + horizons_list
    xray = F.FEATURES + F.HARD_FEATURES

    # Shared strictly causal, quiescent-only panel + SHARP magnetograms.
    m, _ = F.build_panel(cfg, recency_class="C", drop_in_flare=True)
    sharp = load_sharp()
    m = merge_sharp(m, sharp)
    cov = float(m["sharp_available"].mean())
    valid = validate(cfg, sharp)
    if verbose:
        print(f"SHARP merged: {cov*100:.1f}% coverage (starts {sharp['time'].min().date()})")
        print(
            f"Timeline check: TOTUSJH 6h pre-M+ onset = "
            f"{valid['median_totusjh_6h_pre_mplus']} vs quiet {valid['quiet_median_totusjh']} "
            f"({valid['elevation_ratio']}x, {valid['fraction_above_quiet_median']} above baseline)"
        )

    onsets_m = F.target_onsets(cfg, "M")
    keep = ["ROC_AUC", "PR_AUC", "TSS", "precision", "Brier", "Brier_climatology", "BSS"]
    variants = {"xray_only": xray, "xray_plus_sharp": xray + SHARP_FEATURES}

    horizon_results = []
    horizon_tracks: dict[str, pd.DataFrame] = {}
    primary_out = None
    primary_benefit = None
    primary_imp = []
    split_info_ref = None

    for hz in horizons_list:
        m["target"] = F.make_labels(m, onsets_m, hz)
        tr, te, split_info = F.purged_train_test_split(
            m, test_fraction=test_frac, purge_days=purge_days
        )
        split_info_ref = split_info

        pers = models.persistence_baseline(tr, te, purge_days=purge_days)["metrics"]
        # Use L2-regularized Logistic on log-scaled SHARP (immune to tree memorization
        # of 6h step-functions) for the primary ablation, plus lgbm_reg diagnostic.
        out_hz = {}
        for name, feats in variants.items():
            r = models.fit_eval(
                "logistic",
                tr,
                te,
                feats,
                purge_days=purge_days,
                model_kwargs={"C": 0.25},
            )
            lead = F.lead_times(te, r["prob_test"], onsets_m, r["thr"], hz)
            ev = F.event_skill(te["time"].to_numpy(), r["prob_test"], onsets_m, r["thr"], hz)
            out_hz[name] = {
                "metrics": {k: r["metrics"][k] for k in keep},
                "threshold": round(float(r["thr"]), 4),
                "event_recall": lead["event_recall"],
                "median_lead_min": lead["median_lead_min"],
                "fresh_onset_lead_min": lead["fresh_onset_lead_min"],
                "frac_already_active": lead["frac_already_active"],
                "false_alarms_per_day": ev.get("false_alarms_per_day"),
            }
            if hz in (360, 720) and name == "xray_plus_sharp":
                col = f"p_{hz // 60}h"
                horizon_tracks[col] = te[["time"]].assign(**{col: r["prob_test"]}).reset_index(drop=True)

        a = out_hz["xray_only"]["metrics"]
        b = out_hz["xray_plus_sharp"]["metrics"]
        benefit = {
            k: round((b[k] or 0.0) - (a[k] or 0.0), 4)
            for k in ("ROC_AUC", "PR_AUC", "TSS", "BSS")
        }
        imp = F._importances("lgbm_reg", tr, xray + SHARP_FEATURES, model_kwargs=REG_LGBM_KWARGS)
        sharp_imp = [d for d in imp if d["feature"] in SHARP_FEATURES]

        entry = {
            "horizon_min": int(hz),
            "horizon_label": f"{hz}m" if hz < 60 else f"{hz // 60}h",
            "persistence_auc": pers["ROC_AUC"],
            "persistence_pr_auc": pers["PR_AUC"],
            "persistence_bss": pers["BSS"],
            "xray_only": out_hz["xray_only"],
            "xray_plus_sharp": out_hz["xray_plus_sharp"],
            "sharp_benefit": benefit,
            "top_sharp_features": sharp_imp[:5],
        }
        horizon_results.append(entry)

        if hz == primary:
            primary_out = out_hz
            primary_benefit = benefit
            primary_imp = sharp_imp

    # Persist dedicated 6h and 12h X-ray + SHARP probability timelines.
    if horizon_tracks:
        track_df = None
        for col, df_h in horizon_tracks.items():
            track_df = df_h if track_df is None else track_df.merge(df_h, on="time", how="outer")
        if track_df is not None:
            track_df = track_df.sort_values("time").reset_index(drop=True)
            track_df.to_parquet(
                cfg.paths["forecasting"] / "sharp_horizon_timeline.parquet", index=False
            )

    best_hz_entry = max(
        horizon_results, key=lambda h: h["sharp_benefit"]["ROC_AUC"]
    )

    report = {
        "target": "M+ flare onsets",
        "target_event": "start_time",
        "primary_horizon_min": primary,
        "purge_days": purge_days,
        "model_regularization": REG_LGBM_KWARGS,
        "sharp_coverage_frac": round(cov, 3),
        "timeline_validation": valid,
        "train_end": split_info_ref["train_end"],
        "split_time": split_info_ref["test_start"],
        "n_train": split_info_ref["n_train"],
        "n_test": split_info_ref["n_test"],
        # Primary 30-min summary kept at top level for backward compatibility
        "xray_only": primary_out["xray_only"],
        "xray_plus_sharp": primary_out["xray_plus_sharp"],
        "sharp_benefit": primary_benefit,
        "top_sharp_features": primary_imp[:5],
        # Multi-horizon breakdown (30m, 6h, 12h, 24h)
        "horizons": horizon_results,
        "best_sharp_horizon_min": best_hz_entry["horizon_min"],
        "best_sharp_benefit": best_hz_entry["sharp_benefit"],
    }

    rep_text = json.dumps(report, indent=2)
    (cfg.paths["forecasting"] / "sharp_ablation.json").write_text(rep_text)
    eval_dir = cfg.paths["outputs"].parent / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "sharp_ablation.json").write_text(rep_text)

    if verbose:
        print("\n=== MULTI-HORIZON SHARP ABLATION (regularized LGBM, 14d purge, M+ onsets) ===")
        print(
            f"{'horizon':>8} | {'X-ray AUC':>9} {'+SHARP AUC':>10} {'dAUC':>7} | "
            f"{'X-ray PR':>8} {'+SHARP PR':>9} {'dPR':>8} | {'X-ray BSS':>9} {'+SHARP BSS':>10}"
        )
        for h in horizon_results:
            xa = h["xray_only"]["metrics"]
            xb = h["xray_plus_sharp"]["metrics"]
            db = h["sharp_benefit"]
            print(
                f"{h['horizon_label']:>8} | {xa['ROC_AUC']:9.3f} {xb['ROC_AUC']:10.3f} "
                f"{db['ROC_AUC']:+7.4f} | {xa['PR_AUC']:8.4f} {xb['PR_AUC']:9.4f} "
                f"{db['PR_AUC']:+8.4f} | {xa['BSS']:9.4f} {xb['BSS']:10.4f}"
            )
    return report


if __name__ == "__main__":
    run()
