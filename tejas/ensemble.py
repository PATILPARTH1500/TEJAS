"""TCN + LightGBM stacking ensemble — strictly causal, 14-day purged, Platt-calibrated.

Architecture:
    causal physics features (NaN-native HEL1OS + mask) ──> LightGBM ──┐
                                                                       ├─> logit stacking (Platt) ─> prob
    4-ch aligned 120-min sequences (log1p + mask)      ──> CausalTCN ─┘

Methodological guarantees:
  * **Zero off-by-one mismatch** — TCN window for timestamp ``i`` slices
    ``ch[:, i - W + 1 : i + 1]``, aligning 1:1 with LightGBM row ``i``.
  * **Onset target (``start_time``)** + **in-flare exclusion** — predicts flare
    onset from quiescent states only, without dropping slow-rising flares.
  * **14-day purged chronological splits** — half a solar rotation between
    ``train``, ``val``, and ``test``.
  * **Zero ``val`` triple-dipping** — ``val`` is split chronologically into
    ``val_meta`` (fits meta-learner AND apples-to-apples Platt calibrators for
    ``lgbm_only`` and ``tcn_only``) and ``val_thr`` (selects decision thresholds
    ``thr_lgbm``, ``thr_tcn``, ``thr_ens``, and ``thr_far``).
  * **Honest scoring** — ROC-AUC, PR-AUC, TSS, HSS, Brier, Brier_climatology,
    BSS, 200-resample daily block-bootstrap 95% CIs, climatology & persistence
    baselines, and fresh-onset vs already-active lead times.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from joblib import dump, load

from . import forecast as F
from . import models
from . import pretrain as P
from .config import Config, load_config
from .tcn import (
    DILATIONS,
    W,
    CausalTCN,
    _train,
    contiguous_idx,
    predict_dense,
    stack_windows,
)

_RNG = np.random.default_rng(42)
ENSEMBLE_WEIGHTS = (0.5, 0.5)  # Legacy default reference

# 14 strictly causal flare-history & multi-scale features fused into the CausalTCN head.
TCN_AUX_FEATURES = [
    "log_counts", "ratio", "log_mean_60", "log_mean_360", "log_ratio_360",
    "accel_15", "frac_sig_gt2_60", "log_mins_since_flare", "log_mins_since_m_flare",
    "flares_c_6h", "flares_c_24h", "flares_m_6h", "flares_m_24h", "max_log_flux_24h",
]

FEATURE_LABELS: dict[str, str] = {
    "counts": "Soft X-ray rate",
    "log_counts": "Soft X-ray flux",
    "excess": "Flux excess",
    "ratio": "Flux/bg ratio",
    "mean_5": "5m mean flux",
    "mean_15": "15m mean flux",
    "mean_30": "30m mean flux",
    "std_5": "5m variability",
    "std_15": "15m variability",
    "std_30": "30m variability",
    "slope_5": "5m flux slope",
    "slope_15": "15m flux slope",
    "slope_30": "30m flux slope",
    "delta_5": "5m flux jump",
    "delta_15": "15m flux jump",
    "sig_max_15": "15m peak S/N",
    "sig_max_30": "30m peak S/N",
    "log_mean_60": "1h mean flux",
    "log_mean_360": "6h mean flux",
    "log_ratio_360": "Flux vs 6h baseline",
    "accel_15": "15m flux acceleration",
    "frac_sig_gt2_60": "1h elevated S/N",
    "mins_since_flare": "Time since C+ flare",
    "log_mins_since_flare": "Recent C+ flare",
    "log_mins_since_m_flare": "Recent M+ flare",
    "flares_c_6h": "C+ flares (6h)",
    "flares_c_24h": "C+ flares (24h)",
    "flares_m_6h": "M+ flares (6h)",
    "flares_m_24h": "M+ flares (24h)",
    "flares_m_72h": "M+ flares (72h)",
    "max_log_flux_6h": "6h peak flare flux",
    "max_log_flux_24h": "24h peak flare flux",
    "h_broad": "Hard X-ray broad",
    "h_hard": "Hard X-ray rate",
    "h_nonth": "Nonthermal HXR",
    "h_hr": "Hardness ratio",
    "log_h_broad": "Hard X-ray broad flux",
    "log_h_hard": "Hard X-ray flux",
    "log_h_nonth": "Nonthermal HXR flux",
    "h_hard_d5": "5m HXR jump",
    "h_hard_d15": "15m HXR jump",
    "h_nonth_max15": "15m peak nonthermal",
    "h_hr_mean15": "15m hardness ratio",
    "h_hr_ratio_60": "Hard X-ray ratio",
    "h_broad_slope15": "15m HXR slope",
    "hel1os_available": "HEL1OS coverage",
}


def _prepare_aux(
    df: pd.DataFrame,
    train_mask: np.ndarray | None = None,
    stats: dict | None = None,
    features: list[str] | None = None,
) -> tuple[np.ndarray, dict]:
    """Build train-standardized, NaN-imputed auxiliary matrix for multimodal CausalTCN."""
    cols = list(features or TCN_AUX_FEATURES)
    raw = df[cols].to_numpy(dtype="float64")
    if stats is None:
        if train_mask is None:
            ref = raw
        else:
            ref = raw[np.asarray(train_mask, dtype=bool)]
        medians = np.nanmedian(ref, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        ref_imp = np.where(np.isfinite(ref), ref, medians[None, :])
        means = ref_imp.mean(axis=0)
        stds = ref_imp.std(axis=0)
        stds = np.where(stds > 1e-6, stds, 1.0)
        stats = {
            "medians": medians.tolist(),
            "means": means.tolist(),
            "stds": stds.tolist(),
        }
    else:
        medians = np.asarray(stats["medians"], dtype="float64")
        means = np.asarray(stats["means"], dtype="float64")
        stds = np.asarray(stats["stds"], dtype="float64")

    imp = np.where(np.isfinite(raw), raw, medians[None, :])
    z = (imp - means[None, :]) / stds[None, :]
    z = np.clip(np.nan_to_num(z, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0)
    return z.astype("float32"), stats


def top_feature_drivers(
    lr_pipeline,
    df: pd.DataFrame,
    features: list[str],
    top_k: int = 3,
) -> list[list[dict]]:
    """Exact linear Shapley/log-odds attribution ``coef_j * z_j`` for L2-Logistic alerts."""
    if len(df) == 0:
        return []
    steps = lr_pipeline.named_steps
    imputer = steps["simpleimputer"]
    scaler = steps["standardscaler"]
    clf = steps["logisticregression"]

    X_df = df[features].copy()
    X_imp = imputer.transform(X_df)
    Z = scaler.transform(X_imp)
    w = clf.coef_[0]
    contrib = Z * w[None, :]

    out: list[list[dict]] = []
    for row_vals in contrib:
        pos_idx = np.where(row_vals > 0)[0]
        if len(pos_idx) >= top_k:
            chosen = pos_idx[np.argsort(row_vals[pos_idx])[::-1][:top_k]]
        else:
            # Take all positives sorted descending, then fill with largest abs remaining
            pos_sorted = pos_idx[np.argsort(row_vals[pos_idx])[::-1]]
            rem = [i for i in np.argsort(np.abs(row_vals))[::-1] if i not in pos_sorted]
            chosen = np.concatenate([pos_sorted, np.asarray(rem, dtype=int)])[:top_k]
        out.append([
            {
                "feature": features[int(j)],
                "label": FEATURE_LABELS.get(features[int(j)], features[int(j)]),
                "impact": round(float(row_vals[int(j)]), 2),
            }
            for j in chosen
        ])
    return out


def _balance(idxs: np.ndarray, y: np.ndarray, neg_per_pos: int = 3) -> np.ndarray:
    """Keep all positives, subsample negatives to ``neg_per_pos`` x (single weighting)."""
    pos = idxs[y[idxs] == 1]
    neg = idxs[y[idxs] == 0]
    if len(neg) and len(pos):
        neg = _RNG.choice(neg, size=min(len(neg), neg_per_pos * len(pos)), replace=False)
    sel = np.concatenate([pos, neg])
    _RNG.shuffle(sel)
    return sel


def _fit_tcn(ch, aux, times, y, train_mask, verbose: bool = False):
    """Fit multimodal 4-ch CausalTCN (waveform + causal aux history) on quiescent train windows."""
    tr_idx = contiguous_idx(times, train_mask)
    if len(tr_idx) < 200 or y[tr_idx].sum() < 5:
        raise RuntimeError("too few contiguous training windows for the TCN")
    cut = int(len(tr_idx) * 0.85)
    fit_idx, es_idx = tr_idx[:cut], tr_idx[cut:]
    # Adjacent 1-min 120-min windows overlap 99.2%; stride fit_idx by 2 min when large
    # so CPU training stays fast without losing temporal diversity.
    if len(fit_idx) > 100_000:
        fit_idx = fit_idx[::2]
    fit_sel = _balance(fit_idx, y, neg_per_pos=3)
    # Strided un-subsampled tail for fast, unbiased early stopping on CPU.
    es_sel = es_idx[::5] if len(es_idx) > 15000 else es_idx
    # Single clean weighting: subsampled 1:3 with unweighted BCE (no double pos_weight!).
    aux_dim = int(aux.shape[1]) if aux is not None else 0
    model = CausalTCN(in_ch=4, aux_dim=aux_dim, dilations=DILATIONS)
    auc = _train(
        model,
        stack_windows(ch, fit_sel),
        y[fit_sel].astype("float32"),
        stack_windows(ch, es_sel),
        y[es_sel].astype("float32"),
        epochs=15,
        lr=1.5e-3,
        bs=512,
        use_pos_weight=False,
        patience=4,
        verbose=verbose,
        Auxtr=aux[fit_sel] if aux is not None else None,
        Auxva=aux[es_sel] if aux is not None else None,
    )
    return model, round(float(auc), 3)


def _split_val_meta_thr(val_df: pd.DataFrame, gap_days: int = 3):
    """Split ``val`` chronologically into ``val_meta`` (cal/stack) and ``val_thr`` (thresholds)."""
    t = pd.to_datetime(val_df["time"])
    span_days = (t.max() - t.min()).total_seconds() / 86400.0
    if span_days >= 4 * gap_days:
        mid_t = t.quantile(0.50)
        v_meta = val_df[t <= mid_t]
        v_thr = val_df[t >= mid_t + pd.Timedelta(days=gap_days)]
        if (
            len(v_meta) > 50
            and len(v_thr) > 50
            and v_meta["target"].nunique() > 1
            and v_thr["target"].nunique() > 1
        ):
            return v_meta, v_thr
    mid = len(val_df) // 2
    return val_df.iloc[:mid], val_df.iloc[mid:]


def run(
    cfg: Config | None = None,
    verbose: bool = True,
    subset_days: int | None = None,
    reuse_base: bool = False,
) -> dict:
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    global _RNG
    _RNG = np.random.default_rng(42)

    primary = int(cfg.forecast.get("primary_horizon_min", 30))
    target_class = cfg.forecast.get("target_class", "M")
    train_frac = float(cfg.forecast.get("train_fraction", 0.60))
    val_frac = float(cfg.forecast.get("val_fraction", 0.20))
    purge_days = int(cfg.forecast.get("purge_days", F.DEFAULT_PURGE_DAYS))
    if subset_days and subset_days < 4 * purge_days:
        purge_days = 0
    feats = F.FEATURES + F.HARD_FEATURES

    onsets = F.target_onsets(cfg, target_class)
    m, valid = F.build_panel(
        cfg, recency_class="C", drop_in_flare=False, subset_days=subset_days
    )
    m["target"] = F.make_labels(m, onsets, primary)
    if verbose:
        print(
            f"Panel: {len(m):,} minutes, {int(m['target'].sum()):,} positive; "
            f"quiescent: {int(valid.sum()):,} ({100*valid.mean():.1f}%); "
            f"HEL1OS cov: {100*m['hel1os_available'].mean():.1f}%"
        )

    # 14-day purged chronological three-way split.
    train_mask, val_mask, test_mask, split_info = F.purged_three_way_split(
        m["time"], train_frac=train_frac, val_frac=val_frac, purge_days=purge_days
    )
    if verbose:
        print(
            f"Purged split ({purge_days}d gap): "
            f"train {int(train_mask.sum()):,} | val {int(val_mask.sum()):,} | "
            f"test {int(test_mask.sum()):,}"
        )

    fit_rows = train_mask & valid
    times = m["time"].to_numpy()
    y = m["target"].to_numpy()
    ch_raw = P.to_channels(m["counts"], m["h_hard"], m["hel1os_available"])  # (4, N)

    tcn_pt = cfg.paths["models"] / "ensemble_tcn.pt"
    ens_jb = cfg.paths["models"] / "ensemble.joblib"

    # --- Base model 1: Regularized LightGBM on causal physics + flare-history features ---
    lgbm = models.make_model("lgbm")
    lgbm.fit(m.loc[fit_rows, feats], m.loc[fit_rows, "target"])

    # --- Base model 2: L2-Logistic on causal physics + flare-history features ---
    lr_base = models.make_model("logistic", C=0.5)
    lr_base.fit(m.loc[fit_rows, feats], m.loc[fit_rows, "target"])

    # --- Base model 3: Multimodal 4-channel CausalTCN (waveform + 14 causal flare-history) ---
    if reuse_base and tcn_pt.exists() and ens_jb.exists():
        art = load(ens_jb)
        stats = (np.asarray(art["tcn_stats"][0]), np.asarray(art["tcn_stats"][1]))
        ch, _ = P.standardize(ch_raw, stats)
        aux_feats = art.get("tcn_aux_features")
        aux_stats = art.get("tcn_aux_stats")
        if aux_feats and aux_stats:
            aux, aux_stats = _prepare_aux(m, stats=aux_stats, features=aux_feats)
            aux_dim = len(aux_feats)
        else:
            aux, aux_stats = None, None
            aux_dim = 0
        tcn = CausalTCN(in_ch=4, aux_dim=aux_dim, dilations=DILATIONS)
        tcn.load_state_dict(torch.load(tcn_pt, weights_only=True))
        tcn_es_auc = art.get("tcn_earlystop_auc", 0.733)
        if verbose:
            print(f"Reusing trained CausalTCN (aux_dim={aux_dim}); fitted fresh LightGBM + L2-Logistic.")
    else:
        _, stats = P.standardize(ch_raw[:, train_mask])  # train-only stats
        ch, _ = P.standardize(ch_raw, stats)
        aux, aux_stats = _prepare_aux(m, train_mask=train_mask)
        tcn, tcn_es_auc = _fit_tcn(ch, aux, times, y, fit_rows, verbose=verbose)

    m["p_lgbm_raw"] = lgbm.predict_proba(m[feats])[:, 1]
    m["p_lr_raw"] = lr_base.predict_proba(m[feats])[:, 1]
    infer_idx = contiguous_idx(times, (val_mask | test_mask) & valid)
    m["p_tcn_raw"] = np.nan
    m.loc[infer_idx, "p_tcn_raw"] = predict_dense(tcn, ch, infer_idx, aux=aux)
    if verbose:
        print(f"TCN early-stop AUC={tcn_es_auc}; dense probs on {len(infer_idx):,} val+test minutes")

    # --- Disjoint val_meta (Platt calibration + simplex weights) & val_thr (thresholds) ---
    both = m["p_tcn_raw"].notna()
    val = m[val_mask & both].copy()
    test = m[test_mask & both].copy()
    if val["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise RuntimeError(
            "degenerate split: a partition has one class only "
            "(use a longer subset_days or check the catalogue)"
        )

    val_meta, val_thr = _split_val_meta_thr(val, gap_days=3 if purge_days > 0 else 0)
    y_vm = val_meta["target"].to_numpy()
    y_vt = val_thr["target"].to_numpy()
    y_te = test["target"].to_numpy()

    # Apples-to-apples Platt calibration on val_meta (2-param logistic on log-odds).
    cal_lgbm = models.fit_platt(val_meta["p_lgbm_raw"].to_numpy(), y_vm, C=1.0)
    cal_lr = models.fit_platt(val_meta["p_lr_raw"].to_numpy(), y_vm, C=1.0)
    cal_tcn = models.fit_platt(val_meta["p_tcn_raw"].to_numpy(), y_vm, C=1.0)

    # Optimize convex simplex weights (w_lgbm, w_lr, w_tcn) on val_meta minimizing log-loss.
    from scipy.optimize import minimize

    p_vm_l = models.apply_platt(cal_lgbm, val_meta["p_lgbm_raw"].to_numpy())
    p_vm_r = models.apply_platt(cal_lr, val_meta["p_lr_raw"].to_numpy())
    p_vm_t = models.apply_platt(cal_tcn, val_meta["p_tcn_raw"].to_numpy())

    def _nll(w):
        p = np.clip(w[0] * p_vm_l + w[1] * p_vm_r + w[2] * p_vm_t, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_vm * np.log(p) + (1.0 - y_vm) * np.log(1.0 - p)))

    opt = minimize(
        _nll,
        x0=np.array([0.33, 0.34, 0.33]),
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
    )
    w_arr = opt.x / np.sum(opt.x) if opt.success else np.array([0.33, 0.34, 0.33])
    w_lgbm, w_lr, w_tcn = [round(float(v), 3) for v in w_arr]

    def ens_prob_df(df: pd.DataFrame) -> np.ndarray:
        pl = models.apply_platt(cal_lgbm, df["p_lgbm_raw"].to_numpy())
        pr = models.apply_platt(cal_lr, df["p_lr_raw"].to_numpy())
        pt = models.apply_platt(cal_tcn, df["p_tcn_raw"].to_numpy())
        return np.clip(w_lgbm * pl + w_lr * pr + w_tcn * pt, 0.0, 1.0)

    # Calibrated probabilities on val_thr (threshold selection) and untouched test.
    p_lgbm_vt = models.apply_platt(cal_lgbm, val_thr["p_lgbm_raw"].to_numpy())
    p_lgbm_te = models.apply_platt(cal_lgbm, test["p_lgbm_raw"].to_numpy())

    p_lr_vt = models.apply_platt(cal_lr, val_thr["p_lr_raw"].to_numpy())
    p_lr_te = models.apply_platt(cal_lr, test["p_lr_raw"].to_numpy())

    p_tcn_vt = models.apply_platt(cal_tcn, val_thr["p_tcn_raw"].to_numpy())
    p_tcn_te = models.apply_platt(cal_tcn, test["p_tcn_raw"].to_numpy())

    p_ens_vt = ens_prob_df(val_thr)
    p_ens_te = ens_prob_df(test)

    # Select ALL operating thresholds exclusively on val_thr; score on untouched test.
    test_times = test["time"].to_numpy()
    val_thr_times = val_thr["time"].to_numpy()

    thr_lgbm, _ = models.best_threshold(y_vt, p_lgbm_vt)
    thr_lr, _ = models.best_threshold(y_vt, p_lr_vt)
    thr_tcn, _ = models.best_threshold(y_vt, p_tcn_vt)
    thr_ens, _ = models.best_threshold(y_vt, p_ens_vt)

    n_boot = 200 if subset_days is None else 50
    m_lgbm = models.score(y_te, p_lgbm_te, thr_lgbm, times=test_times, n_bootstrap=n_boot)
    m_lr = models.score(y_te, p_lr_te, thr_lr, times=test_times, n_bootstrap=n_boot)
    m_tcn = models.score(y_te, p_tcn_te, thr_tcn, times=test_times, n_bootstrap=n_boot)
    m_ens = models.score(y_te, p_ens_te, thr_ens, times=test_times, n_bootstrap=n_boot)

    # Honest simple baselines on the EXACT same test rows.
    baselines = {
        "climatology": models.climatology_baseline(
            m.loc[fit_rows, "target"].to_numpy(), y_te,
            times_test=test_times, n_bootstrap=n_boot,
        ),
        "persistence": models.persistence_baseline(
            m.loc[fit_rows], test, val_thr=val_thr, n_bootstrap=n_boot
        )["metrics"],
    }

    # Honest lead-time diagnostics (overall + fresh onset transitions).
    lead = F.lead_times(test, p_ens_te, onsets, thr_ens, primary)

    # Operating points fixed on val_thr, scored on test.
    thr_far = thr_ens
    for cand in np.quantile(p_ens_vt, np.linspace(0.85, 0.9995, 80)):
        ev_v = F.event_skill(val_thr_times, p_ens_vt, onsets, float(cand), primary)
        if ev_v.get("false_alarms_per_day", 999.0) <= 1.0:
            thr_far = float(cand)
            break

    operating_points = {
        "recall_max": {
            "threshold": round(thr_ens, 4),
            **F.event_skill(test_times, p_ens_te, onsets, thr_ens, primary),
        },
        "low_far_1_per_day": {
            "threshold": round(thr_far, 4),
            **F.event_skill(test_times, p_ens_te, onsets, thr_far, primary),
        },
    }

    # Reliability diagram (10 uniform probability bins on untouched test).
    bins = np.linspace(0.0, 1.0, 11)
    who = np.clip(np.digitize(p_ens_te, bins) - 1, 0, 9)
    reliability = [
        {
            "p_pred": round(float(p_ens_te[who == b].mean()), 4),
            "p_obs": round(float(y_te[who == b].mean()), 4),
            "n": int((who == b).sum()),
        }
        for b in range(10)
        if (who == b).any()
    ]

    report = {
        "architecture": "Multimodal 4-ch CausalTCN (120m waveform + 14 causal flare-history) + Regularized LightGBM + L2-Logistic -> Platt-calibrated simplex ensemble",
        "calibration_method": "platt_logit (apples-to-apples on val_meta; thresholds on val_thr)",
        "target_class": f"{target_class}+",
        "target_event": "start_time",
        "primary_horizon_min": primary,
        "purge_days": purge_days,
        "forecasting_discipline": "in-flare samples excluded (quiescent-only prediction points)",
        "quiescent_fraction": round(float(valid.mean()), 3),
        "hel1os_coverage_frac": round(float(m["hel1os_available"].mean()), 3),
        "split": {
            **split_info,
            "n_train": int(fit_rows.sum()),
            "n_val": int(len(val)),
            "n_val_meta": int(len(val_meta)),
            "n_val_thr": int(len(val_thr)),
            "n_test": int(len(test)),
        },
        "tcn_in_channels": 4,
        "tcn_dilations": list(DILATIONS),
        "window_min": W,
        "tcn_earlystop_auc": tcn_es_auc,
        "baselines": baselines,
        "test_metrics": {
            "lgbm_only": m_lgbm,
            "logistic_only": m_lr,
            "tcn_only": m_tcn,
            "ensemble": m_ens,
        },
        "ensemble_gain_vs_best_base": {
            "ROC_AUC": round(
                (m_ens["ROC_AUC"] or 0.0)
                - max(m_lgbm["ROC_AUC"] or 0.0, m_lr["ROC_AUC"] or 0.0, m_tcn["ROC_AUC"] or 0.0), 4
            ),
            "PR_AUC": round(
                (m_ens["PR_AUC"] or 0.0)
                - max(m_lgbm["PR_AUC"] or 0.0, m_lr["PR_AUC"] or 0.0, m_tcn["PR_AUC"] or 0.0), 4
            ),
            "TSS": round(
                (m_ens["TSS"] or 0.0)
                - max(m_lgbm["TSS"] or 0.0, m_lr["TSS"] or 0.0, m_tcn["TSS"] or 0.0), 4
            ),
            "BSS": round(
                (m_ens["BSS"] or 0.0)
                - max(m_lgbm["BSS"] or 0.0, m_lr["BSS"] or 0.0, m_tcn["BSS"] or 0.0), 4
            ),
        },
        "meta_coefficients": {
            "lgbm": w_lgbm,
            "logistic": w_lr,
            "tcn": w_tcn,
            "intercept": 0.0,
            "blend": "simplex_nll_calibrated_probability",
        },
        "ensemble_threshold": round(thr_ens, 4),
        "operating_points": operating_points,
        "lead_time": {k: v for k, v in lead.items() if k != "leads"},
        "reliability": reliability,
    }

    # Probability timeline over val+test quiescent points + exact per-alert drivers.
    infer_df = m.loc[infer_idx]
    p_ens_inf = ens_prob_df(infer_df)
    drivers_col = [""] * len(infer_df)
    alert_pos = np.where(p_ens_inf >= thr_ens)[0]
    if len(alert_pos):
        alert_drivers = top_feature_drivers(lr_base, infer_df.iloc[alert_pos], feats, top_k=3)
        for pos, drv in zip(alert_pos, alert_drivers):
            drivers_col[int(pos)] = json.dumps(drv, separators=(",", ":"))
    timeline = pd.DataFrame({
        "time": infer_df["time"].to_numpy(),
        "p_ens": p_ens_inf,
        "top_drivers": drivers_col,
    })
    timeline.to_parquet(
        cfg.paths["forecasting"] / "ensemble_timeline.parquet", index=False
    )

    # Persist artifacts + sync eval/ copy.
    torch.save(tcn.state_dict(), tcn_pt)
    dump(
        {
            "lgbm": lgbm,
            "logistic": lr_base,
            "cal_lgbm": cal_lgbm,
            "cal_lr": cal_lr,
            "cal_tcn": cal_tcn,
            "weights": (w_lgbm, w_lr, w_tcn),
            "calibration_method": "platt_logit",
            "features": feats,
            "tcn_in_channels": 4,
            "tcn_aux_features": TCN_AUX_FEATURES if aux is not None else [],
            "tcn_aux_stats": aux_stats,
            "tcn_earlystop_auc": tcn_es_auc,
            "tcn_stats": (stats[0].tolist(), stats[1].tolist()),
            "tcn_dilations": list(DILATIONS),
            "window_min": W,
            "threshold": thr_ens,
            "horizon_min": primary,
            "target_event": "start_time",
        },
        ens_jb,
    )
    rep_text = json.dumps(report, indent=2)
    (cfg.paths["forecasting"] / "ensemble_metrics.json").write_text(rep_text)
    tcn_report = {
        "model": "causal_tcn_multimodal_4ch_aux14" if aux is not None else "causal_tcn_4ch",
        "target_class": f"{target_class}+",
        "target_event": "start_time",
        "in_channels": 4,
        "aux_dim": int(aux.shape[1]) if aux is not None else 0,
        "dilations": list(DILATIONS),
        "horizon_min": primary,
        "window_min": W,
        "purge_days": purge_days,
        "split": split_info,
        "earlystop_auc": tcn_es_auc,
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "test_positive_rate": m_tcn.get("positive_rate"),
        "threshold": round(float(thr_tcn), 4),
        "metrics_test": m_tcn,
    }
    (cfg.paths["forecasting"] / "tcn_metrics.json").write_text(
        json.dumps(tcn_report, indent=2)
    )
    eval_dir = cfg.paths["outputs"].parent / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "ensemble_metrics.json").write_text(rep_text)

    if verbose:
        print("\n=== TCN + LightGBM ENSEMBLE (14-day purged, Platt-calibrated, onset target) ===")
        hdr = (
            f"{'model':>12} {'AUC':>6} {'PR-AUC':>7} {'TSS':>6} {'Brier':>8} "
            f"{'BSS':>7} {'prec':>6} {'recall':>7}"
        )
        print(hdr)
        for name, mt in [
            ("climatology", baselines["climatology"]),
            ("persistence", baselines["persistence"]),
            ("lgbm_only", m_lgbm),
            ("logistic", m_lr),
            ("tcn_only", m_tcn),
            ("ensemble", m_ens),
        ]:
            print(
                f"{name:>12} {mt['ROC_AUC']!s:>6} {mt['PR_AUC']!s:>7} "
                f"{mt['TSS']!s:>6} {mt['Brier']!s:>8} {mt['BSS']!s:>7} "
                f"{mt['precision']!s:>6} {mt['TPR_recall']!s:>7}"
            )
        print(
            f"\nsimplex calibrated weights -> lgbm={w_lgbm}, logistic={w_lr}, tcn={w_tcn}"
        )
        print(
            f"lead time -> median={lead['median_lead_min']}m, "
            f"fresh_onset={lead['fresh_onset_lead_min']}m, "
            f"already_active={lead['frac_already_active']}"
        )
    return report


if __name__ == "__main__":
    import sys

    sd = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run(subset_days=sd)
