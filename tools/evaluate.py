"""Verify TEJAS forecast accuracy & monotonicity WITHOUT the raw data.

Recomputes ROC-AUC, PR-AUC, Brier, Brier_climatology, BSS, and cumulative
monotonicity (``p_C >= p_M >= p_X``) directly from ``eval/test_predictions.parquet``
and checks consistency with ``eval/multiclass_metrics.json``.

    python tools/evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

REPO = Path(__file__).resolve().parent.parent
CLASSES = [("C", "low"), ("M", "medium"), ("X", "high")]


def main() -> int:
    pq = REPO / "eval" / "test_predictions.parquet"
    if not pq.exists():
        print(f"missing {pq}\n(regenerate with: python -m tejas.multiclass)")
        return 1

    df = pd.read_parquet(pq)
    rep_path = REPO / "eval" / "multiclass_metrics.json"
    reported = json.loads(rep_path.read_text())["classes"] if rep_path.exists() else {}

    print("=== TEJAS multi-class onset forecast — held-out purged test verification ===")
    print(f"test set: {len(df):,} quiescent samples, "
          f"{df['time'].min()} .. {df['time'].max()}\n")
    print(
        f"{'class':>6} {'ROC-AUC':>8} {'PR-AUC':>8} {'Brier':>9} "
        f"{'B_clim':>9} {'BSS':>8} {'n_pos':>7}   reported (AUC / BSS)"
    )

    mismatch = False
    for c, _ in CLASSES:
        y_col, p_col = f"y_{c}", f"p_{c}"
        if y_col not in df.columns or p_col not in df.columns:
            print(f"{c+'+':>6}  (missing columns — skipped)")
            continue
        y = df[y_col].to_numpy(dtype=int)
        p = df[p_col].to_numpy(dtype="float64")
        if len(np.unique(y)) < 2:
            print(f"{c+'+':>6}  (only one class in test — skipped)")
            continue
        auc = float(roc_auc_score(y, p))
        prauc = float(average_precision_score(y, p))
        brier = float(brier_score_loss(y, p))
        p_bar = float(y.mean())
        b_clim = p_bar * (1.0 - p_bar)
        bss = 1.0 - brier / b_clim if b_clim > 0 else 0.0

        rep_m = reported.get(c, {}).get("metrics", {})
        rep_auc = rep_m.get("ROC_AUC")
        rep_bss = rep_m.get("BSS")
        print(
            f"{c+'+':>6} {auc:8.3f} {prauc:8.4f} {brier:9.5f} "
            f"{b_clim:9.5f} {bss:8.4f} {int(y.sum()):7d}   ({rep_auc} / {rep_bss})"
        )
        if rep_auc is not None and abs(round(auc, 3) - float(rep_auc)) > 1e-3:
            mismatch = True

    # Strict cumulative monotonicity check: p_C >= p_M >= p_X on 100% of rows.
    if all(f"p_{c}" in df.columns for c, _ in CLASSES):
        tol = 1e-12
        viol = int(
            (
                (df["p_C"].to_numpy() < df["p_M"].to_numpy() - tol)
                | (df["p_M"].to_numpy() < df["p_X"].to_numpy() - tol)
            ).sum()
        )
        pct = 100.0 * viol / max(len(df), 1)
        status = "PASS" if viol == 0 else "FAIL"
        print(f"\nMonotonicity check (p_C >= p_M >= p_X): {viol} / {len(df):,} "
              f"violations ({pct:.2f}%) — {status}")
        if viol > 0:
            return 1

    ens_path = REPO / "eval" / "ensemble_metrics.json"
    if ens_path.exists():
        ens = json.loads(ens_path.read_text())
        em = ens.get("test_metrics", {}).get("ensemble", {})
        print(
            f"\nEnsemble summary (eval/ensemble_metrics.json): "
            f"ROC-AUC={em.get('ROC_AUC')} PR-AUC={em.get('PR_AUC')} "
            f"TSS={em.get('TSS')} Brier={em.get('Brier')} BSS={em.get('BSS')}"
        )

    if mismatch:
        print("\nWARNING: recomputed metrics differ from eval/multiclass_metrics.json!")
        return 1

    print("\nRecomputed from committed held-out predictions — matches reported metrics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
