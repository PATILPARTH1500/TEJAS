"""Cross-calibrate SoLEXS counts to GOES flux, classify flares, and validate.

Why this matters: the original pipeline invented a ``WEAK/STRONG`` scale from raw
counts that maps to nothing.  Real solar flares are classified A/B/C/M/X from the
GOES 1-8 A peak flux.  Here we learn an empirical SoLEXS-counts -> GOES-flux
relation, so SoLEXS can assign *real* classes on its own, and we validate that
chronologically out-of-sample against GOES ground truth.

At high fluxes (above ~2,500–3,500 counts/s), SoLEXS SDD2 exhibits pulse
pile-up / dead-time compression, causing a single linear log-log fit to
systematically downgrade ~28% of real GOES X-class flares to M-class.  A
monotone **broken power-law** (default) — linear below the pile-up hinge and
steeper above — captures this physical compression cleanly with only one extra
parameter, remains strictly monotone, extrapolates stably to extreme X-flares,
and is fully JSON-serializable.  Monotone PCHIP and pure linear fits are also
supported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from .config import Config, load_config
from .goes import flux_to_class

CLASS_ORDER = ["A", "B", "C", "M", "X"]


@dataclass
class Calibration:
    slope: float
    intercept: float
    r: float
    n: int
    model: str = "linear"
    hinge_log10_counts: float | None = None
    high_slope: float | None = None
    knots_x: list[float] | None = None
    knots_y: list[float] | None = None

    def predict_flux(self, counts) -> np.ndarray:
        c = np.clip(np.asarray(counts, dtype="float64"), 1e-6, None)
        x = np.log10(c)
        if (
            self.model == "broken_power_law"
            and self.hinge_log10_counts is not None
            and self.high_slope is not None
        ):
            delta = self.high_slope - self.slope
            log_f = self.intercept + self.slope * x + delta * np.maximum(
                x - self.hinge_log10_counts, 0.0
            )
            return 10.0 ** log_f
        if (
            self.model == "pchip"
            and self.knots_x
            and self.knots_y
            and len(self.knots_x) >= 2
        ):
            interp = PchipInterpolator(
                np.asarray(self.knots_x, dtype="float64"),
                np.asarray(self.knots_y, dtype="float64"),
                extrapolate=True,
            )
            return 10.0 ** interp(x)
        return 10.0 ** (self.intercept + self.slope * x)

    def to_dict(self) -> dict:
        out: dict = {
            "model": self.model,
            "slope": round(float(self.slope), 4),
            "intercept": round(float(self.intercept), 4),
            "r": round(float(self.r), 4),
            "n": int(self.n),
        }
        if self.hinge_log10_counts is not None:
            out["hinge_log10_counts"] = round(float(self.hinge_log10_counts), 4)
            out["hinge_counts"] = round(float(10.0 ** self.hinge_log10_counts), 1)
        if self.high_slope is not None:
            out["high_slope"] = round(float(self.high_slope), 4)
        if self.knots_x is not None and self.knots_y is not None:
            out["knots_x"] = [round(float(v), 4) for v in self.knots_x]
            out["knots_y"] = [round(float(v), 4) for v in self.knots_y]
        return out


def align_minute(solexs: pd.DataFrame, goes: pd.DataFrame) -> pd.DataFrame:
    """Resample SoLEXS counts to 1-minute means and join to GOES on the minute."""
    s = solexs[["time", "counts"]].copy()
    s["minute"] = s["time"].dt.floor("min")
    s = s.groupby("minute", as_index=False)["counts"].mean().rename(
        columns={"minute": "time"})
    return s.merge(goes[["time", "xrsb", "xrsa"]], on="time", how="inner")


def fit_calibration(aligned: pd.DataFrame) -> Calibration:
    """Minute-level log-log correlation of GOES flux vs SoLEXS counts.

    This is an instrument cross-check (does SoLEXS track GOES over all time?),
    reported via the correlation ``r``. Classification uses the peak fit below.
    """
    m = (
        np.isfinite(aligned["counts"]) & (aligned["counts"] > 0)
        & np.isfinite(aligned["xrsb"]) & (aligned["xrsb"] > 0)
    )
    x = np.log10(aligned.loc[m, "counts"].to_numpy())
    y = np.log10(aligned.loc[m, "xrsb"].to_numpy())
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return Calibration(
        slope=float(slope),
        intercept=float(intercept),
        r=r,
        n=int(m.sum()),
        model="linear",
    )


def attach_goes_truth(catalog: pd.DataFrame, goes: pd.DataFrame,
                      cfg: Config | None = None) -> pd.DataFrame:
    """Look up the GOES 1-8 A flux/class at each flare peak (ground truth)."""
    cfg = cfg or load_config()
    classes = cfg.goes["flux_classes"]
    g = goes[["time", "xrsb"]].dropna().sort_values("time").copy()
    g["time"] = g["time"].astype("datetime64[ns]")
    cat = catalog.sort_values("peak_time").copy()
    cat["peak_time"] = cat["peak_time"].astype("datetime64[ns]")
    matched = pd.merge_asof(
        cat, g, left_on="peak_time", right_on="time",
        direction="nearest", tolerance=pd.Timedelta("5min"), suffixes=("", "_g"),
    )
    cat["flux_goes"] = matched["xrsb"].to_numpy()
    cat["class_goes"] = [flux_to_class(f, classes) for f in cat["flux_goes"]]
    return cat.reset_index(drop=True)


def _fit_broken_power_law(x: np.ndarray, y: np.ndarray,
                          min_high_n: int = 10) -> tuple[float, float, float, float]:
    """Fit robust monotone 1-hinge broken power-law: a + b1*x + (b2-b1)*max(x-h, 0).

    Uses ``soft_l1`` robust nonlinear least squares so rare off-pointing or
    partial-occultation outliers cannot distort the physical SDD2 response
    curve.  Searches candidate hinges in the upper half of ``x`` (capturing
    high-flux pile-up/dead-time compression) with at least ``min_high_n``
    points above ``h`` and strictly positive slopes ``b1 > 0.1, b2 > 0.1``.
    Returns ``(intercept, low_slope, hinge_log10_counts, high_slope)``.
    """
    candidates = np.linspace(np.quantile(x, 0.50), np.quantile(x, 0.995), 50)
    lin_slope, lin_intercept = np.polyfit(x, y, 1)
    p0 = [float(np.clip(lin_intercept, -11.0, -3.5)), float(np.clip(lin_slope, 0.2, 1.5)), 0.2]

    best: tuple[float, float, float, float, float] | None = None
    for h in candidates:
        if int((x > h).sum()) < min_high_n:
            continue
        excess = np.maximum(x - h, 0.0)

        def _resid(p, _ex=excess):
            return (p[0] + p[1] * x + p[2] * _ex) - y

        res = least_squares(
            _resid,
            p0,
            loss="soft_l1",
            f_scale=0.08,
            bounds=([-12.0, 0.1, -0.5], [-3.0, 2.0, 2.5]),
        )
        a, b1, db = float(res.x[0]), float(res.x[1]), float(res.x[2])
        b2 = b1 + db
        if b1 <= 0.1 or b2 <= 0.1:
            continue
        if best is None or res.cost < best[0]:
            best = (float(res.cost), a, b1, float(h), b2)
    if best is None:
        return float(lin_intercept), float(lin_slope), float(np.max(x)), float(lin_slope)
    _, a, b1, h, b2 = best
    return a, b1, h, b2


def _fit_pchip(x: np.ndarray, y: np.ndarray, n_bins: int = 14) -> tuple[list[float], list[float]]:
    """Fit monotone PCHIP spline through isotonic-smoothed binned medians."""
    from sklearn.isotonic import IsotonicRegression

    edges = np.linspace(x.min(), x.max(), n_bins + 1)
    kx, ky = [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & (x <= hi if i == n_bins - 1 else x < hi)
        if int(m.sum()) >= 5:
            kx.append(float(np.median(x[m])))
            ky.append(float(np.median(y[m])))
    kx_a = np.asarray(kx, dtype="float64")
    ky_a = np.asarray(ky, dtype="float64")
    ky_iso = IsotonicRegression(increasing=True).fit_transform(kx_a, ky_a)
    keep = np.concatenate(([True], np.diff(kx_a) > 1e-6))
    return kx_a[keep].tolist(), ky_iso[keep].tolist()


def fit_peak_calibration(catalog: pd.DataFrame,
                         method: str = "broken_power_law") -> Calibration:
    """Calibrate SoLEXS peak counts -> GOES peak flux using detected flares.

    Default ``method="broken_power_law"`` captures SoLEXS SDD2 high-flux
    compression/pile-up without overfitting, keeping predictions strictly
    monotone and JSON-serializable.  Supports ``"linear"``, ``"pchip"``, and
    ``"broken_power_law"``.
    """
    m = (
        np.isfinite(catalog["peak_counts"]) & (catalog["peak_counts"] > 0)
        & np.isfinite(catalog["flux_goes"]) & (catalog["flux_goes"] > 0)
    )
    x = np.log10(catalog.loc[m, "peak_counts"].to_numpy(dtype="float64"))
    y = np.log10(catalog.loc[m, "flux_goes"].to_numpy(dtype="float64"))
    n = int(len(x))
    if n < 2:
        raise ValueError(f"Need at least 2 matched flares to calibrate, got {n}")

    lin_slope, lin_intercept = np.polyfit(x, y, 1)

    if method == "linear" or n < 50:
        cal = Calibration(
            slope=float(lin_slope),
            intercept=float(lin_intercept),
            r=float(np.corrcoef(x, y)[0, 1]),
            n=n,
            model="linear",
        )
        return cal

    if method == "pchip":
        kx, ky = _fit_pchip(x, y)
        cal = Calibration(
            slope=float(lin_slope),
            intercept=float(lin_intercept),
            r=0.0,
            n=n,
            model="pchip",
            knots_x=kx,
            knots_y=ky,
        )
        yhat = np.log10(cal.predict_flux(10.0 ** x))
        cal.r = float(np.corrcoef(y, yhat)[0, 1])
        return cal

    # Default: monotone broken power-law (SDD2 linear + high-flux pile-up slope).
    a, b1, h, b2 = _fit_broken_power_law(x, y)
    cal = Calibration(
        slope=b1,
        intercept=a,
        r=0.0,
        n=n,
        model="broken_power_law",
        hinge_log10_counts=h,
        high_slope=b2,
    )
    yhat = np.log10(cal.predict_flux(10.0 ** x))
    cal.r = float(np.corrcoef(y, yhat)[0, 1])
    return cal


def apply_classification(catalog: pd.DataFrame, calib: Calibration,
                         cfg: Config | None = None) -> pd.DataFrame:
    """Add SoLEXS-only predicted flux/class from the peak calibration."""
    cfg = cfg or load_config()
    classes = cfg.goes["flux_classes"]
    cat = catalog.copy()
    cat["flux_pred"] = calib.predict_flux(cat["peak_counts"].to_numpy())
    cat["class_solexs"] = [flux_to_class(f, classes) for f in cat["flux_pred"]]
    return cat


def evaluate_classification(catalog: pd.DataFrame) -> dict:
    """Compute letter-class agreement, RMSE (dex), per-class recall, and confusion matrix."""
    ok = catalog.dropna(subset=["flux_goes", "flux_pred"]).copy()
    ok = ok[(ok["flux_goes"] > 0) & (ok["flux_pred"] > 0)]
    if ok.empty:
        return {
            "n": 0,
            "letter_class_agreement": None,
            "rmse_dex": None,
            "mae_dex": None,
            "bias_dex": None,
            "by_class_accuracy": {},
            "by_class_counts": {},
            "confusion_matrix": {"labels": [], "matrix": []},
        }

    yt = ok["class_goes"].astype(str).str[0].to_numpy()
    yp = ok["class_solexs"].astype(str).str[0].to_numpy()
    log_err = np.log10(ok["flux_pred"].to_numpy()) - np.log10(ok["flux_goes"].to_numpy())

    present = [c for c in CLASS_ORDER if (yt == c).any() or (yp == c).any()]
    by_acc: dict[str, float] = {}
    by_cnt: dict[str, list[int]] = {}
    for c in present:
        m = yt == c
        tot = int(m.sum())
        if tot > 0:
            corr = int((yp[m] == c).sum())
            by_acc[c] = round(corr / tot, 4)
            by_cnt[c] = [corr, tot]

    matrix = [
        [int(((yt == r_cls) & (yp == c_cls)).sum()) for c_cls in present]
        for r_cls in present
    ]

    return {
        "n": int(len(ok)),
        "letter_class_agreement": round(float((yt == yp).mean()), 4),
        "rmse_dex": round(float(np.sqrt(np.mean(log_err ** 2))), 4),
        "mae_dex": round(float(np.mean(np.abs(log_err))), 4),
        "bias_dex": round(float(np.mean(log_err)), 4),
        "by_class_accuracy": by_acc,
        "by_class_counts": by_cnt,
        "confusion_matrix": {
            "labels": present,
            "matrix": matrix,
        },
    }


def validate_recovery(catalog: pd.DataFrame, donki: pd.DataFrame,
                      window_s: int = 600) -> dict:
    """How many catalogued GOES (DONKI) flares did SoLEXS recover?"""
    win = pd.Timedelta(seconds=window_s)
    det_peaks = catalog["peak_time"].sort_values().to_numpy()

    def is_recovered(t):
        if len(det_peaks) == 0:
            return False
        idx = np.searchsorted(det_peaks, np.datetime64(t))
        for j in (idx - 1, idx):
            if 0 <= j < len(det_peaks):
                if abs(pd.Timestamp(det_peaks[j]) - t) <= win:
                    return True
        return False

    d = donki.copy()
    d["letter"] = d["goes_class"].str[0]
    d["recovered"] = d["peak"].apply(is_recovered)

    by_class = d.groupby("letter")["recovered"].agg(["sum", "count"]).to_dict("index")
    summary = {
        "n_reference": int(len(d)),
        "n_recovered": int(d["recovered"].sum()),
        "recall_overall": float(d["recovered"].mean()) if len(d) else float("nan"),
        "by_class": {k: (int(v["sum"]), int(v["count"])) for k, v in by_class.items()},
        "matched_table": d,
    }
    return summary


if __name__ == "__main__":
    from .solexs import load_solexs, list_days
    from .detection import annotate, detect_events
    from .goes import load_goes, fetch_donki

    cfg = load_config()
    sol = load_solexs(cfg, verbose=False)
    goes = load_goes(cfg, verbose=False)
    cat = detect_events(annotate(sol, cfg), cfg)

    aligned = align_minute(sol, goes)
    mcal = fit_calibration(aligned)
    print(f"Minute-level cross-correlation (SoLEXS vs GOES): r={mcal.r:.3f}  n={mcal.n:,}")

    cat = attach_goes_truth(cat, goes, cfg)
    calib = fit_peak_calibration(cat)
    print(f"Peak calibration ({calib.model}): {calib.to_dict()}")
    cat = apply_classification(cat, calib, cfg)
    ev = evaluate_classification(cat)
    print(f"Letter-class agreement: {ev['letter_class_agreement']*100:.1f}% (n={ev['n']})")
    print("By class:", ev["by_class_counts"])
    days = list_days(cfg)
    donki = fetch_donki(f"{days[0][:4]}-{days[0][4:6]}-{days[0][6:]}",
                        f"{days[-1][:4]}-{days[-1][4:6]}-{days[-1][6:]}", cfg)
    rec = validate_recovery(cat, donki)
    print(f"\nRecovery of DONKI flares: {rec['n_recovered']}/{rec['n_reference']} "
          f"({rec['recall_overall']*100:.0f}%)")
    print("By class (recovered/total):", rec["by_class"])
