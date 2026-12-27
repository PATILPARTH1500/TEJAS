"""Apples-to-apples head-to-head comparison on the 2-year 14-day-purged test split.

Compares ALL models on the **exact same** quiescent contiguous test timestamps,
onset (``start_time``) target, 14-day purged three-way split, and identical
``val_meta`` Platt calibration + ``val_thr`` threshold selection:

    climatology | persistence | logistic | rf | lgbm | causal_tcn | ensemble

Replaces the legacy stale Oct-2024 comparison and eliminates the dead
``tcn_pretrained.pt`` mismatch.
"""

from __future__ import annotations

import json

import numpy as np

from . import ensemble as E
from . import forecast as F
from . import models
from .config import Config, load_config
from .tcn import contiguous_idx

_KEYS = [
    "ROC_AUC", "PR_AUC", "TSS", "HSS",
    "precision", "TPR_recall", "false_alarm_ratio",
    "Brier", "Brier_climatology", "BSS",
]


def _pick(m: dict) -> dict:
    return {k: m.get(k) for k in _KEYS}


def run(cfg: Config | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    cfg.ensure_dirs()

    ens_path = cfg.paths["forecasting"] / "ensemble_metrics.json"
    if not ens_path.exists():
        raise FileNotFoundError(
            f"{ens_path} missing — run `python -m tejas.ensemble` first."
        )
    ens = json.loads(ens_path.read_text())

    primary = int(cfg.forecast.get("primary_horizon_min", 30))
    target_class = cfg.forecast.get("target_class", "M")
    train_frac = float(cfg.forecast.get("train_fraction", 0.60))
    val_frac = float(cfg.forecast.get("val_fraction", 0.20))
    purge_days = int(cfg.forecast.get("purge_days", F.DEFAULT_PURGE_DAYS))
    feats = F.FEATURES + F.HARD_FEATURES

    # Rebuild the EXACT same purged panel & contiguous test indices as ensemble.py.
    onsets = F.target_onsets(cfg, target_class)
    m, valid = F.build_panel(cfg, recency_class="C", drop_in_flare=False)
    m["target"] = F.make_labels(m, onsets, primary)

    train_mask, val_mask, test_mask, split_info = F.purged_three_way_split(
        m["time"], train_frac=train_frac, val_frac=val_frac, purge_days=purge_days
    )
    times = m["time"].to_numpy()
    infer_idx = contiguous_idx(times, (val_mask | test_mask) & valid)
    in_infer = np.zeros(len(m), dtype=bool)
    in_infer[infer_idx] = True

    fit_rows = train_mask & valid
    val = m[val_mask & in_infer].copy()
    test = m[test_mask & in_infer].copy()
    val_meta, val_thr = E._split_val_meta_thr(val, gap_days=3 if purge_days > 0 else 0)

    # Sanity-check exact test alignment with ensemble_metrics.json.
    expected_n_test = ens.get("split", {}).get("n_test")
    if expected_n_test is not None and len(test) != expected_n_test:
        raise RuntimeError(
            f"Test alignment mismatch: compare has {len(test)} rows vs "
            f"ensemble_metrics.json {expected_n_test} — re-run tejas.ensemble first."
        )

    y_vm = val_meta["target"].to_numpy()
    y_vt = val_thr["target"].to_numpy()
    y_te = test["target"].to_numpy()
    test_times = test["time"].to_numpy()

    rows = [
        {"model": "climatology", **_pick(ens["baselines"]["climatology"])},
        {"model": "persistence", **_pick(ens["baselines"]["persistence"])},
        {"model": "lgbm", **_pick(ens["test_metrics"]["lgbm_only"])},
        {"model": "causal_tcn", **_pick(ens["test_metrics"]["tcn_only"])},
        {"model": "ensemble", **_pick(ens["test_metrics"]["ensemble"])},
    ]

    # Fit & Platt-calibrate logistic and rf on the EXACT same split.
    for name in ("logistic", "rf"):
        base = models.make_model(name)
        base.fit(m.loc[fit_rows, feats], m.loc[fit_rows, "target"])
        p_vm_raw = base.predict_proba(val_meta[feats])[:, 1]
        p_vt_raw = base.predict_proba(val_thr[feats])[:, 1]
        p_te_raw = base.predict_proba(test[feats])[:, 1]

        cal = models.fit_platt(p_vm_raw, y_vm, C=1.0)
        p_vt_cal = models.apply_platt(cal, p_vt_raw)
        p_te_cal = models.apply_platt(cal, p_te_raw)

        thr, _ = models.best_threshold(y_vt, p_vt_cal)
        mt = models.score(y_te, p_te_cal, thr, times=test_times, n_bootstrap=200)
        rows.append({"model": name, **_pick(mt)})

    rows.sort(key=lambda r: (r["ROC_AUC"] or 0.0), reverse=True)
    winner_auc = rows[0]["model"] if rows else None
    winner_pr = max(rows, key=lambda r: (r["PR_AUC"] or 0.0))["model"] if rows else None
    winner_bss = max(rows, key=lambda r: (r["BSS"] if r["BSS"] is not None else -999.0))["model"] if rows else None

    report = {
        "target_class": f"{target_class}+",
        "target_event": "start_time",
        "horizon_min": primary,
        "purge_days": purge_days,
        "test_period": split_info["test_start"],
        "n_train": int(fit_rows.sum()),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "ranking": rows,
        "winner_by_auc": winner_auc,
        "winner_by_pr_auc": winner_pr,
        "winner_by_bss": winner_bss,
        "note": (
            "All 7 models (climatology, persistence, logistic, rf, lgbm, 4-ch CausalTCN, "
            "and TCN+LGBM ensemble) evaluated on the identical 2-year 14-day-purged "
            "quiescent onset test set with identical val_meta Platt calibration and "
            "val_thr threshold selection."
        ),
    }
    (cfg.paths["forecasting"] / "model_comparison.json").write_text(
        json.dumps(report, indent=2)
    )

    if verbose:
        print(
            f"=== MODEL HEAD-TO-HEAD (identical 14d-purged test set, n={len(test):,}, "
            f"horizon {primary} min) ==="
        )
        print(
            f"{'model':>14} {'AUC':>6} {'PR-AUC':>7} {'TSS':>6} {'Brier':>8} "
            f"{'BSS':>7} {'prec':>6} {'recall':>7}"
        )
        for r in rows:
            print(
                f"{r['model']:>14} {r['ROC_AUC']!s:>6} {r['PR_AUC']!s:>7} "
                f"{r['TSS']!s:>6} {r['Brier']!s:>8} {r['BSS']!s:>7} "
                f"{r['precision']!s:>6} {r['TPR_recall']!s:>7}"
            )
        print(
            f"\nwinners -> ROC-AUC: {winner_auc} | PR-AUC: {winner_pr} | BSS: {winner_bss}"
        )
    return report


if __name__ == "__main__":
    run()
