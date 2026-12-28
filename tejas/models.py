"""Forecasting models, Platt calibration, skill scoring, baselines, and purged CV.

Candidate tabular models:
  * ``logistic`` — MedianImputer + StandardScaler + balanced LogisticRegression
  * ``rf``       — MedianImputer + balanced RandomForestClassifier
  * ``lgbm``     — LightGBM (handles missing HEL1OS / SHARP NaNs natively)
  * ``lgbm_reg`` — Stronger regularization for slow-varying magnetogram features

Calibration & scoring discipline:
  * **Platt (logit-space logistic) calibration** fitted on a chronological,
    purged calibration slice — avoids IsotonicRegression tail clamping to 1.0.
  * **Brier Skill Score (BSS)** = ``1 - Brier / Brier_climatology`` reported
    alongside ROC-AUC, PR-AUC, TSS, and HSS.
  * **Daily block-bootstrap 95% CIs** account for intra-day autocorrelation.
  * **Climatology & persistence baselines** anchor every ML comparison honestly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Safe log-odds transform for probability calibration & logit stacking."""
    arr = np.clip(np.asarray(p, dtype="float64"), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def fit_platt(p_raw: np.ndarray, y: np.ndarray, C: float = 1.0) -> LogisticRegression:
    """Fit an unweighted Platt (logistic on log-odds) probability calibrator."""
    cal = LogisticRegression(C=C, max_iter=2000)
    cal.fit(logit(p_raw).reshape(-1, 1), np.asarray(y, dtype=int))
    return cal


def apply_platt(cal: LogisticRegression, p_raw: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt calibrator to raw probabilities."""
    return cal.predict_proba(logit(p_raw).reshape(-1, 1))[:, 1]


class CalibratedModel:
    """Fitted base classifier with a time-aware Platt probability calibrator.

    Picklable for joblib. Supports both Platt ``LogisticRegression`` calibrators
    (default) and legacy ``IsotonicRegression`` objects if loaded from disk.
    """

    def __init__(self, base, calibrator):
        self.base = base
        self.calibrator = calibrator
        self.iso = calibrator  # backward-compatible attribute alias

    def predict_proba(self, X):
        p = self.base.predict_proba(X)[:, 1]
        if isinstance(self.calibrator, LogisticRegression):
            pc = np.clip(apply_platt(self.calibrator, p), 0.0, 1.0)
        else:
            pc = np.clip(self.calibrator.predict(p), 0.0, 1.0)
        return np.column_stack([1.0 - pc, pc])


PlattCalibratedModel = CalibratedModel


def make_model(name: str, **kwargs):
    if name == "logistic":
        params = {"max_iter": 2000, "class_weight": "balanced", "C": 1.0}
        params.update(kwargs)
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(**params),
        )
    if name == "rf":
        params = {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 50,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": 42,
        }
        params.update(kwargs)
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(**params),
        )
    if name == "lgbm":
        import lightgbm as lgb

        params = {
            "n_estimators": 500,
            "learning_rate": 0.025,
            "max_depth": 4,
            "num_leaves": 15,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "min_child_samples": 400,
            "reg_alpha": 5.0,
            "reg_lambda": 15.0,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        params.update(kwargs)
        return lgb.LGBMClassifier(**params)
    if name == "lgbm_reg":
        import lightgbm as lgb

        params = {
            "n_estimators": 400,
            "learning_rate": 0.025,
            "max_depth": 3,
            "num_leaves": 8,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "min_child_samples": 600,
            "reg_alpha": 10.0,
            "reg_lambda": 25.0,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        params.update(kwargs)
        return lgb.LGBMClassifier(**params)
    raise ValueError(f"unknown model {name!r}")


def best_threshold(y_true: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """Decision threshold maximising TSS = TPR - FPR."""
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype="float64")
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0
    fpr, tpr, thr = roc_curve(y_true, prob)
    tss = tpr - fpr
    i = int(np.argmax(tss))
    t_best = float(thr[i])
    if not np.isfinite(t_best):
        t_best = float(np.median(prob))
    return t_best, float(tss[i])


def bootstrap_ci(
    y_true: np.ndarray,
    prob: np.ndarray,
    thr: float,
    times=None,
    n_resamples: int = 200,
    seed: int = 42,
) -> dict:
    """95% block-bootstrap confidence intervals (grouped by calendar day)."""
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype="float64")
    n = len(y_true)
    if n == 0 or len(np.unique(y_true)) < 2:
        return {"method": "daily_block_bootstrap", "n_resamples": 0}

    if times is not None:
        days = pd.DatetimeIndex(pd.to_datetime(times)).normalize()
        # Map each unique calendar day to its array of sample positions
        codes, _ = pd.factorize(days)
        order = np.argsort(codes, kind="mergesort")
        counts = np.bincount(codes)
        splits = np.cumsum(counts)[:-1]
        blocks = np.split(order, splits)
    else:
        n_blocks = min(20, max(2, n // 50))
        blocks = [b for b in np.array_split(np.arange(n), n_blocks) if len(b)]

    n_blocks = len(blocks)
    rng = np.random.default_rng(seed)

    aucs, praucs, tsss, bsss = [], [], [], []
    yhat_all = (prob >= thr).astype(int)
    for _ in range(n_resamples):
        draw = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[d] for d in draw])
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        pb = prob[idx]
        yh = yhat_all[idx]

        aucs.append(float(roc_auc_score(yb, pb)))
        praucs.append(float(average_precision_score(yb, pb)))

        tp = int(((yh == 1) & (yb == 1)).sum())
        fp = int(((yh == 1) & (yb == 0)).sum())
        tn = int(((yh == 0) & (yb == 0)).sum())
        fn = int(((yh == 0) & (yb == 1)).sum())
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        tsss.append(tpr - fpr)

        brier = float(np.mean((pb - yb) ** 2))
        p_bar = float(yb.mean())
        b_clim = p_bar * (1.0 - p_bar)
        bsss.append(1.0 - brier / b_clim if b_clim > 0 else 0.0)

    def _ci(vals, digits):
        if not vals:
            return None
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), digits), round(float(hi), digits)]

    return {
        "method": "daily_block_bootstrap" if times is not None else "contiguous_block_bootstrap",
        "n_blocks": int(n_blocks),
        "n_resamples": int(len(aucs)),
        "ROC_AUC": _ci(aucs, 3),
        "PR_AUC": _ci(praucs, 4),
        "TSS": _ci(tsss, 3),
        "BSS": _ci(bsss, 4),
    }


def score(
    y_true: np.ndarray,
    prob: np.ndarray,
    thr: float,
    times=None,
    n_bootstrap: int = 0,
) -> dict:
    """Full skill-score panel including Brier Skill Score (BSS) & optional bootstrap CIs."""
    y_true = np.asarray(y_true, dtype=int)
    prob = np.clip(np.asarray(prob, dtype="float64"), 0.0, 1.0)
    yhat = (prob >= thr).astype(int)
    tp = int(((yhat == 1) & (y_true == 1)).sum())
    fp = int(((yhat == 1) & (y_true == 0)).sum())
    tn = int(((yhat == 0) & (y_true == 0)).sum())
    fn = int(((yhat == 0) & (y_true == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    far = fp / (tp + fp) if (tp + fp) else 0.0
    n = tp + fp + tn + fn
    exp = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / n if n else 0.0
    hss = (tp + tn - exp) / (n - exp) if (n - exp) else 0.0
    two_class = len(np.unique(y_true)) > 1
    auc = roc_auc_score(y_true, prob) if two_class else float("nan")
    pr_auc = average_precision_score(y_true, prob) if two_class else float("nan")

    brier = float(brier_score_loss(y_true, prob)) if n else float("nan")
    p_bar = float(np.mean(y_true)) if n else 0.0
    brier_clim = p_bar * (1.0 - p_bar)
    bss = (1.0 - brier / brier_clim) if brier_clim > 0 else 0.0

    out = {
        "TSS": round(tpr - fpr, 3),
        "HSS": round(hss, 3),
        "ROC_AUC": round(float(auc), 3) if np.isfinite(auc) else None,
        "PR_AUC": round(float(pr_auc), 4) if np.isfinite(pr_auc) else None,
        "Brier": round(brier, 5) if np.isfinite(brier) else None,
        "Brier_climatology": round(brier_clim, 5),
        "BSS": round(float(bss), 4),
        "positive_rate": round(p_bar, 5),
        "precision": round(1 - far, 3) if (tp + fp) else None,
        "TPR_recall": round(tpr, 3),
        "FPR": round(fpr, 3),
        "false_alarm_ratio": round(far, 3),
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }
    if n_bootstrap > 0 and two_class:
        out["bootstrap_ci"] = bootstrap_ci(
            y_true, prob, thr, times=times, n_resamples=n_bootstrap
        )
    return out


def climatology_baseline(
    y_train: np.ndarray,
    y_test: np.ndarray,
    times_test=None,
    n_bootstrap: int = 0,
) -> dict:
    """Constant base-rate predictor (predicts training positive frequency everywhere)."""
    p_train = float(np.mean(y_train))
    prob = np.full(len(y_test), p_train, dtype="float64")
    # Threshold strictly above p_train -> never fires -> TSS=0, HSS=0.
    thr = min(1.0, p_train + 1e-3)
    return score(y_test, prob, thr, times=times_test, n_bootstrap=n_bootstrap)


def persistence_baseline(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cols: tuple[str, ...] = ("log_counts", "mins_since_flare"),
    val_thr: pd.DataFrame | None = None,
    purge_days: int = 14,
    n_bootstrap: int = 0,
) -> dict:
    """Honest persistence baseline: unweighted logistic on current flux + flare recency."""
    avail_cols = [c for c in cols if c in train.columns and c in test.columns]
    if not avail_cols:
        avail_cols = ["log_counts"]
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0),
    )
    if val_thr is not None and len(val_thr) > 10 and val_thr["target"].nunique() > 1:
        pipe.fit(train[avail_cols], train["target"])
        pv = pipe.predict_proba(val_thr[avail_cols])[:, 1]
        thr, _ = best_threshold(val_thr["target"].to_numpy(), pv)
    else:
        tr_s = train.sort_values("time")
        core, cal = _chronological_core_calib(tr_s, purge_days=purge_days)
        if len(cal) > 20 and cal["target"].nunique() > 1 and core["target"].nunique() > 1:
            pipe.fit(core[avail_cols], core["target"])
            pv = pipe.predict_proba(cal[avail_cols])[:, 1]
            thr, _ = best_threshold(cal["target"].to_numpy(), pv)
        else:
            pipe.fit(tr_s[avail_cols], tr_s["target"])
            pv = pipe.predict_proba(tr_s[avail_cols])[:, 1]
            thr, _ = best_threshold(tr_s["target"].to_numpy(), pv)

    pte = pipe.predict_proba(test[avail_cols])[:, 1]
    mt = score(
        test["target"].to_numpy(),
        pte,
        thr,
        times=test["time"] if "time" in test.columns else None,
        n_bootstrap=n_bootstrap,
    )
    return {
        "features": avail_cols,
        "threshold": round(float(thr), 4),
        "metrics": mt,
        "prob_test": pte,
    }


def _chronological_core_calib(
    train: pd.DataFrame,
    core_frac: float = 0.78,
    purge_days: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``train`` into chronological core + calibration slice with optional purge gap."""
    tr = train.sort_values("time")
    if "time" not in tr.columns or len(tr) < 100:
        cut = int(len(tr) * 0.8)
        return tr.iloc[:cut], tr.iloc[cut:]
    t = pd.to_datetime(tr["time"])
    span_days = (t.max() - t.min()).total_seconds() / 86400.0
    if purge_days > 0 and span_days >= 4 * purge_days:
        q = t.quantile(core_frac)
        core = tr[t <= q]
        calib = tr[t >= q + pd.Timedelta(days=purge_days)]
        has_both = (
            (calib["target"].nunique() > 1 and core["target"].nunique() > 1)
            if "target" in tr.columns
            else True
        )
        if len(calib) > 50 and has_both:
            return core, calib
    cut = int(len(tr) * 0.8)
    return tr.iloc[:cut], tr.iloc[cut:]


def fit_eval(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    calibrate: bool = True,
    purge_days: int = 14,
    n_bootstrap: int = 0,
    model_kwargs: dict | None = None,
):
    """Fit ``name`` on train (purged Platt calibration + separate threshold slice), score test."""
    train = train.sort_values("time")
    core, calib = _chronological_core_calib(train, purge_days=purge_days)
    base = make_model(name, **(model_kwargs or {}))

    if calibrate and len(calib) > 50 and calib["target"].nunique() > 1 and core["target"].nunique() > 1:
        base.fit(core[features], core["target"])
        # Split calib into calibration fit (first half) and threshold selection (second half)
        # whenever both halves have enough positive examples; otherwise Platt (2 params) on all calib.
        mid = len(calib) // 2
        c_cal, c_thr = calib.iloc[:mid], calib.iloc[mid:]
        use_split_cal = (
            len(c_cal) > 25
            and len(c_thr) > 25
            and int(c_cal["target"].sum()) >= 5
            and int(c_thr["target"].sum()) >= 5
            and c_cal["target"].nunique() > 1
            and c_thr["target"].nunique() > 1
        )
        if use_split_cal:
            p_cal_raw = base.predict_proba(c_cal[features])[:, 1]
            cal = fit_platt(p_cal_raw, c_cal["target"].to_numpy())
            model = CalibratedModel(base, cal)
            p_thr = model.predict_proba(c_thr[features])[:, 1]
            thr, _ = best_threshold(c_thr["target"].to_numpy(), p_thr)
            p_calib_out = p_thr
            y_calib_out = c_thr["target"].to_numpy()
        else:
            p_cal_raw = base.predict_proba(calib[features])[:, 1]
            cal = fit_platt(p_cal_raw, calib["target"].to_numpy())
            model = CalibratedModel(base, cal)
            p_cal = model.predict_proba(calib[features])[:, 1]
            thr, _ = best_threshold(calib["target"].to_numpy(), p_cal)
            p_calib_out = p_cal
            y_calib_out = calib["target"].to_numpy()
    else:
        model = base
        model.fit(train[features], train["target"])
        ptr = model.predict_proba(train[features])[:, 1]
        thr, _ = best_threshold(train["target"].to_numpy(), ptr)
        p_calib_out = ptr
        y_calib_out = train["target"].to_numpy()

    pte = model.predict_proba(test[features])[:, 1]
    metrics = score(
        test["target"].to_numpy(),
        pte,
        thr,
        times=test["time"] if "time" in test.columns else None,
        n_bootstrap=n_bootstrap,
    )
    return {
        "name": name,
        "metrics": metrics,
        "model": model,
        "thr": float(thr),
        "prob_test": pte,
        "prob_calib": p_calib_out,
        "y_calib": y_calib_out,
    }


def walk_forward(
    name: str,
    data: pd.DataFrame,
    features: list[str],
    n_splits: int = 5,
    purge_days: int = 14,
) -> dict:
    """Expanding-window CV with 14-day purge gap before every validation fold."""
    data = data.sort_values("time").reset_index(drop=True)
    tss_split = TimeSeriesSplit(n_splits=n_splits)
    times = pd.to_datetime(data["time"])
    aucs, praucs, tsss, bsss = [], [], [], []

    for tr_idx, te_idx in tss_split.split(data):
        te = data.iloc[te_idx]
        tr = data.iloc[tr_idx]
        if purge_days > 0:
            cutoff = times.iloc[te_idx[0]] - pd.Timedelta(days=purge_days)
            tr = tr[pd.to_datetime(tr["time"]) <= cutoff]
        if len(tr) < 100 or tr["target"].nunique() < 2 or te["target"].nunique() < 2:
            continue
        r = fit_eval(name, tr, te, features, calibrate=True, purge_days=purge_days)
        mt = r["metrics"]
        if mt["ROC_AUC"] is not None:
            aucs.append(mt["ROC_AUC"])
        if mt["PR_AUC"] is not None:
            praucs.append(mt["PR_AUC"])
        tsss.append(mt["TSS"])
        bsss.append(mt["BSS"])

    return {
        "n_folds": len(aucs),
        "purge_days": int(purge_days),
        "ROC_AUC_mean": round(float(np.mean(aucs)), 3) if aucs else None,
        "ROC_AUC_std": round(float(np.std(aucs)), 3) if aucs else None,
        "PR_AUC_mean": round(float(np.mean(praucs)), 4) if praucs else None,
        "PR_AUC_std": round(float(np.std(praucs)), 4) if praucs else None,
        "TSS_mean": round(float(np.mean(tsss)), 3) if tsss else None,
        "TSS_std": round(float(np.std(tsss)), 3) if tsss else None,
        "BSS_mean": round(float(np.mean(bsss)), 4) if bsss else None,
        "BSS_std": round(float(np.std(bsss)), 4) if bsss else None,
    }
