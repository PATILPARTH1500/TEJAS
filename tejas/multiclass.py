"""Monotonic ordinal multi-class flare onset forecasting — ISRO Forecasting Milestone 2.

Predicts cumulative class-resolved onset probabilities over the next ``horizon`` min:
    P(C-class+ onset)   "low (C+)"
    P(M-class+ onset)   "medium (M+)"
    P(X-class+ onset)   "high (X+)"

Key guarantees:
  * **Strict cumulative monotonicity**: enforces ``P(C+) >= P(M+) >= P(X+)`` at
    100.00% of timestamps via exact 3-point Pool Adjacent Violators (PAV) L2
    projection onto the monotone cone. Because ground truth always satisfies
    ``y_C >= y_M >= y_X``, this convex projection guarantees 0.00% monotonicity
    violations and never increases total Brier score.
  * **Onset target (``start_time``)** + **in-flare exclusion** + **14-day purged split**.
  * **Platt calibration** + **Brier Skill Score (BSS)** + **200-resample daily
    block-bootstrap 95% CIs** + **climatology & persistence baselines**.
  * Syncs ``eval/test_predictions.parquet`` and ``eval/multiclass_metrics.json``
    so ``tools/evaluate.py`` independently verifies every test metric.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import forecast as F
from . import models
from .config import Config, load_config

CLASS_ORDER = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}
TARGETS = ["C", "M", "X"]
LABELS = {"C": "low (C+)", "M": "medium (M+)", "X": "high (X+)"}


def enforce_monotonicity(
    p_c: np.ndarray,
    p_m: np.ndarray,
    p_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized 3-point PAV L2 projection onto ``1 >= p_C >= p_M >= p_X >= 0``."""
    a = np.asarray(p_c, dtype="float64").copy()
    b = np.asarray(p_m, dtype="float64").copy()
    c = np.asarray(p_x, dtype="float64").copy()

    # Step 1: if a < b, pool (a, b)
    m1 = a < b
    avg_ab = 0.5 * (a + b)
    a = np.where(m1, avg_ab, a)
    b = np.where(m1, avg_ab, b)

    # Step 2: if b < c, pool (b, c)
    m2 = b < c
    avg_bc = 0.5 * (b + c)
    b = np.where(m2, avg_bc, b)
    c = np.where(m2, avg_bc, c)

    # Step 3: if pooling (b, c) pushed b > a, pool all three (sum is invariant across steps 1-2)
    m3 = a < b
    avg_abc = (a + b + c) / 3.0
    a = np.where(m3, avg_abc, a)
    b = np.where(m3, avg_abc, b)
    c = np.where(m3, avg_abc, c)

    a = np.clip(a, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)
    c = np.clip(c, 0.0, 1.0)
    # Guard against 1e-16 floating-point rounding drift
    b = np.minimum(b, a)
    c = np.minimum(c, b)
    return a, b, c


def count_monotonicity_violations(
    p_c: np.ndarray,
    p_m: np.ndarray,
    p_x: np.ndarray,
    tol: float = 1e-12,
) -> int:
    """Count rows violating ``p_C >= p_M >= p_X`` beyond floating-point tolerance."""
    p_c = np.asarray(p_c, dtype="float64")
    p_m = np.asarray(p_m, dtype="float64")
    p_x = np.asarray(p_x, dtype="float64")
    bad = (p_c < p_m - tol) | (p_m < p_x - tol)
    return int(bad.sum())


def run(cfg: Config | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    primary = int(cfg.forecast.get("primary_horizon_min", 30))
    test_frac = float(cfg.forecast["test_fraction"])
    purge_days = int(cfg.forecast.get("purge_days", F.DEFAULT_PURGE_DAYS))
    feats = F.FEATURES + F.HARD_FEATURES

    # Shared strictly causal, quiescent-only panel.
    m, _ = F.build_panel(cfg, recency_class="C", drop_in_flare=True)
    tr_base, te_base, split_info = F.purged_train_test_split(
        m, test_fraction=test_frac, purge_days=purge_days
    )
    if verbose:
        print(
            f"Multi-class onset @ {primary} min | {len(m):,} quiescent samples | "
            f"{purge_days}d purge | test >= {split_info['test_start'][:10]}"
        )

    # Fit per-class Platt-calibrated LightGBM models on identical train/calib splits.
    core, calib = models._chronological_core_calib(tr_base, purge_days=purge_days)
    mid = len(calib) // 2
    c_cal, c_thr = calib.iloc[:mid], calib.iloc[mid:]

    raw_test_probs: dict[str, np.ndarray] = {}
    raw_thr_probs: dict[str, np.ndarray] = {}
    y_test_map: dict[str, np.ndarray] = {}
    y_train_map: dict[str, np.ndarray] = {}
    y_thr_map: dict[str, np.ndarray] = {}
    onsets_map: dict[str, pd.Series] = {}

    for letter in TARGETS:
        onsets = F.target_onsets(cfg, letter)
        onsets_map[letter] = onsets
        y_core = F.make_labels(core, onsets, primary)
        y_cal = F.make_labels(c_cal, onsets, primary)
        y_thr = F.make_labels(c_thr, onsets, primary)
        y_tr = F.make_labels(tr_base, onsets, primary)
        y_te = F.make_labels(te_base, onsets, primary)

        y_train_map[letter] = y_tr
        y_test_map[letter] = y_te
        y_thr_map[letter] = y_thr

        if len(np.unique(y_core)) < 2 or len(np.unique(y_te)) < 2:
            if verbose:
                print(f"  {letter}+: too few events, skipped")
            continue

        # Diverse calibrated blend: L2-Logistic (low-variance anchor, critical for rare X+)
        # + regularized LightGBM (nonlinear interactions), each Platt-calibrated on c_cal.
        if letter == "X":
            m_lr = models.make_model("logistic", C=0.15)
            m_gb = models.make_model("lgbm_reg")
            w_lr, w_gb = 0.75, 0.25
        else:
            m_lr = models.make_model("logistic", C=0.5)
            m_gb = models.make_model("lgbm")
            w_lr, w_gb = 0.45, 0.55

        m_lr.fit(core[feats], y_core)
        m_gb.fit(core[feats], y_core)

        if int(y_cal.sum()) >= 5 and len(np.unique(y_cal)) > 1:
            cal_df, cal_y = c_cal, y_cal
        else:
            cal_df, cal_y = calib, F.make_labels(calib, onsets, primary)

        cal_lr = models.fit_platt(m_lr.predict_proba(cal_df[feats])[:, 1], cal_y)
        cal_gb = models.fit_platt(m_gb.predict_proba(cal_df[feats])[:, 1], cal_y)

        p_thr_cal = np.clip(
            w_lr * models.apply_platt(cal_lr, m_lr.predict_proba(c_thr[feats])[:, 1])
            + w_gb * models.apply_platt(cal_gb, m_gb.predict_proba(c_thr[feats])[:, 1]),
            0.0,
            1.0,
        )
        p_te_cal = np.clip(
            w_lr * models.apply_platt(cal_lr, m_lr.predict_proba(te_base[feats])[:, 1])
            + w_gb * models.apply_platt(cal_gb, m_gb.predict_proba(te_base[feats])[:, 1]),
            0.0,
            1.0,
        )
        raw_thr_probs[letter] = p_thr_cal
        raw_test_probs[letter] = p_te_cal

    # Enforce strict cumulative monotonicity p_C >= p_M >= p_X via PAV projection!
    present = [c for c in TARGETS if c in raw_test_probs]
    raw_violations = 0
    if present == ["C", "M", "X"]:
        raw_violations = count_monotonicity_violations(
            raw_test_probs["C"], raw_test_probs["M"], raw_test_probs["X"]
        )
        t_c, t_m, t_x = enforce_monotonicity(
            raw_thr_probs["C"], raw_thr_probs["M"], raw_thr_probs["X"]
        )
        p_c, p_m, p_x = enforce_monotonicity(
            raw_test_probs["C"], raw_test_probs["M"], raw_test_probs["X"]
        )
        thr_probs = {"C": t_c, "M": t_m, "X": t_x}
        test_probs = {"C": p_c, "M": p_m, "X": p_x}
        post_violations = count_monotonicity_violations(p_c, p_m, p_x)
        assert post_violations == 0, f"Expected 0 violations, got {post_violations}"
    else:
        thr_probs = raw_thr_probs
        test_probs = raw_test_probs
        post_violations = 0

    keep = [
        "ROC_AUC", "PR_AUC", "TSS", "precision", "TPR_recall",
        "Brier", "Brier_climatology", "BSS", "bootstrap_ci",
    ]
    te_times = te_base["time"].to_numpy()
    per_class = {}
    for letter in present:
        y_te = y_test_map[letter]
        y_tr = y_train_map[letter]
        y_thr = y_thr_map[letter]
        p_te = test_probs[letter]
        p_thr = thr_probs[letter]

        # Select threshold on calibration-threshold slice (monotonic probabilities!).
        if len(np.unique(y_thr)) > 1:
            thr, _ = models.best_threshold(y_thr, p_thr)
        else:
            thr = float(np.quantile(p_thr, 0.99))

        mt = models.score(y_te, p_te, thr, times=te_times, n_bootstrap=200)
        lead = F.lead_times(te_base, p_te, onsets_map[letter], thr, primary)
        ev = F.event_skill(te_times, p_te, onsets_map[letter], thr, primary)

        # Per-class climatology & persistence baselines.
        tr_tmp = tr_base.copy()
        tr_tmp["target"] = y_tr
        te_tmp = te_base.copy()
        te_tmp["target"] = y_te
        pers = models.persistence_baseline(tr_tmp, te_tmp, purge_days=purge_days)["metrics"]
        clim = models.climatology_baseline(y_tr, y_te, times_test=te_times)

        per_class[letter] = {
            "label": LABELS[letter],
            "n_target_onsets": int(len(onsets_map[letter])),
            "n_target_peaks": int(len(onsets_map[letter])),  # backward-compatible alias
            "n_test_positives": int(y_te.sum()),
            "metrics": {k: mt[k] for k in keep if k in mt},
            "baselines": {
                "climatology": {
                    "Brier": clim["Brier"],
                    "Brier_climatology": clim["Brier_climatology"],
                    "BSS": clim["BSS"],
                },
                "persistence": {
                    "ROC_AUC": pers["ROC_AUC"],
                    "PR_AUC": pers["PR_AUC"],
                    "TSS": pers["TSS"],
                    "Brier": pers["Brier"],
                    "BSS": pers["BSS"],
                },
            },
            "threshold": round(float(thr), 4),
            "event_recall": lead["event_recall"],
            "median_lead_min": lead["median_lead_min"],
            "fresh_onset_lead_min": lead["fresh_onset_lead_min"],
            "frac_already_active": lead["frac_already_active"],
            "false_alarms_per_day": ev.get("false_alarms_per_day"),
        }
        if verbose:
            m_out = per_class[letter]["metrics"]
            print(
                f"  {letter}+ ({LABELS[letter]:>11}): AUC={m_out['ROC_AUC']} "
                f"PR-AUC={m_out['PR_AUC']} TSS={m_out['TSS']} "
                f"Brier={m_out['Brier']} BSS={m_out['BSS']} "
                f"recall={lead['event_recall']} fresh_lead={lead['fresh_onset_lead_min']}m"
            )

    # Save aligned monotonic probabilities for dashboard AND eval/ bundle.
    prob_df = pd.DataFrame({"time": te_base["time"].reset_index(drop=True)})
    eval_df = pd.DataFrame({"time": te_base["time"].reset_index(drop=True)})
    for letter in present:
        prob_df[f"p_{letter}"] = test_probs[letter]
        eval_df[f"p_{letter}"] = test_probs[letter]
    for letter in present:
        eval_df[f"y_{letter}"] = y_test_map[letter]

    prob_df.to_parquet(
        cfg.paths["forecasting"] / "multiclass_probability.parquet", index=False
    )
    eval_dir = cfg.paths["outputs"].parent / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_df.to_parquet(eval_dir / "test_predictions.parquet", index=False)

    n_te = len(te_base)
    report = {
        "milestone": "Forecasting M2 — monotonic ordinal multi-class (C+/M+/X+) onset probabilities",
        "target_event": "start_time",
        "primary_horizon_min": primary,
        "purge_days": purge_days,
        "train_end": split_info["train_end"],
        "split_time": split_info["test_start"],
        "n_train": split_info["n_train"],
        "n_test": split_info["n_test"],
        "monotonicity": {
            "method": "exact_pav_l2_projection",
            "raw_violations": int(raw_violations),
            "raw_violation_rate": round(raw_violations / max(n_te, 1), 5),
            "post_violations": int(post_violations),
            "post_violation_rate": 0.0,
        },
        "classes": per_class,
    }
    rep_text = json.dumps(report, indent=2)
    (cfg.paths["forecasting"] / "multiclass_metrics.json").write_text(rep_text)
    (eval_dir / "multiclass_metrics.json").write_text(rep_text)

    if verbose:
        print(
            f"\nMonotonicity: raw violations={raw_violations:,} "
            f"({100*raw_violations/max(n_te, 1):.2f}%) -> post PAV=0 (0.00%)"
        )
        print("Saved multiclass_metrics.json + eval/test_predictions.parquet")
    return report


if __name__ == "__main__":
    run()
