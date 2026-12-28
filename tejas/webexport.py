"""Export pipeline outputs into a single JS payload for the WebGL dashboard.

Writes ``app/web/data/data.js`` defining ``window.TEJAS`` with leak-free,
mutually consistent metrics from ``outputs/``: KPIs, the flare catalogue
(joined with real fusion provenance and DONKI active-region / heliographic
coordinates when matched within +-10 min of peak), a compact downsampled light
curve, class distribution, recovery, calibration scatter & out-of-sample
per-class accuracy, ensemble forecast metrics, multi-class probabilities,
red-noise QPP metrics, multi-horizon SHARP ablation, and model comparison.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_config

CLASS_ORDER = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}
_LOC_RE = re.compile(r"^([NS])(\d{1,2})([EW])(\d{1,3})$")


def _parse_heliographic(loc: str | None) -> tuple[float, float] | None:
    """Parse DONKI Stonyhurst sourceLocation like 'N20E05' into (lon, lat).

    Convention facing Earth: East is negative longitude (left limb),
    West is positive longitude (right limb), North is positive latitude.
    """
    if not loc or not isinstance(loc, str):
        return None
    m = _LOC_RE.match(loc.strip().upper())
    if not m:
        return None
    ns, lat_s, ew, lon_s = m.groups()
    lat = float(lat_s) * (1.0 if ns == "N" else -1.0)
    lon = float(lon_s) * (-1.0 if ew == "E" else 1.0)
    if abs(lat) > 90 or abs(lon) > 180:
        return None
    return (round(float(np.clip(lon, -85, 85)), 1),
            round(float(np.clip(lat, -75, 75)), 1))


def _disk_position(seed: int) -> tuple[float, float]:
    """Stable pseudo active-region position on the visible solar disk.

    Used ONLY when no DONKI heliographic sourceLocation matches the flare.
    SoLEXS is a Sun-as-a-star spectrometer without spatial imaging.
    """
    rng = np.random.default_rng(seed)
    centers = [(-28, 18), (22, -12), (5, 30)]
    cx, cy = centers[seed % len(centers)]
    lon = float(np.clip(cx + rng.normal(0, 12), -75, 75))
    lat = float(np.clip(cy + rng.normal(0, 10), -60, 60))
    return (round(lon, 1), round(lat, 1))


def _load_donki_lookup(external_dir: Path) -> pd.DataFrame:
    """Load and deduplicate DONKI flare records for AR & location joins."""
    if not external_dir.exists():
        return pd.DataFrame(columns=["peak_time", "ar", "lon", "lat"])
    rows: list[dict] = []
    seen: set[str] = set()
    for p in sorted(external_dir.glob("donki_*.json")):
        try:
            records = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(records, list):
            continue
        for rec in records:
            fid = str(rec.get("flrID") or rec.get("peakTime") or "")
            if not fid or fid in seen:
                continue
            seen.add(fid)
            pt = rec.get("peakTime")
            if not pt:
                continue
            ts = pd.to_datetime(pt, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            ar_raw = rec.get("activeRegionNum")
            ar = None
            if ar_raw is not None:
                try:
                    ar_int = int(ar_raw)
                    if ar_int > 0:
                        ar = f"AR {ar_int}"
                except (TypeError, ValueError):
                    ar = None
            coords = _parse_heliographic(rec.get("sourceLocation"))
            rows.append({
                "peak_time": ts.tz_convert(None),
                "ar": ar,
                "lon": coords[0] if coords else np.nan,
                "lat": coords[1] if coords else np.nan,
            })
    if not rows:
        return pd.DataFrame(columns=["peak_time", "ar", "lon", "lat"])
    return pd.DataFrame(rows).sort_values("peak_time").reset_index(drop=True)


def _short_ts(ts: pd.Timestamp) -> str:
    """Compact minute-resolution ISO timestamp (YYYY-MM-DDTHH:MM)."""
    return ts.strftime("%Y-%m-%dT%H:%M")


def _rfloat(val, ndigits: int = 3):
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, ndigits) if np.isfinite(f) else None


def _sfloat(val):
    """Compact scientific-notation float for fluxes spanning decades."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return float(f"{f:.2e}") if np.isfinite(f) and f > 0 else None


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_validation(val: dict) -> dict:
    """Normalize validation.json across legacy and out-of-sample schemas."""
    oos = val.get("out_of_sample") or val.get("calibration_oos") or {}
    ins = val.get("in_sample") or val.get("calibration_in_sample") or {}
    agreement_oos = (
        oos.get("goes_letter_class_agreement")
        if oos.get("goes_letter_class_agreement") is not None
        else oos.get("letter_class_agreement")
    )
    agreement_ins = (
        ins.get("goes_letter_class_agreement")
        if ins.get("goes_letter_class_agreement") is not None
        else ins.get("letter_class_agreement")
    )
    if agreement_ins is None and agreement_oos is None:
        agreement_ins = val.get("goes_letter_class_agreement")
    headline_agreement = agreement_oos if agreement_oos is not None else val.get("goes_letter_class_agreement")

    per_class = (
        oos.get("per_class_recall")
        or oos.get("by_class_accuracy")
        or oos.get("by_class_recall")
        or val.get("per_class_recall")
        or val.get("by_class_accuracy")
        or None
    )
    confusion = (
        oos.get("confusion_matrix")
        or val.get("confusion_matrix")
        or None
    )
    n_oos = oos.get("n_flares") or oos.get("n") or None
    split_time = (
        (val.get("calibration_split") or {}).get("split_time")
        or oos.get("split_time")
        or val.get("calibration_split_time")
        or None
    )
    return {
        "agreement": _rfloat(headline_agreement, 4),
        "agreementIsOos": agreement_oos is not None,
        "agreementOos": _rfloat(agreement_oos, 4),
        "agreementInSample": _rfloat(agreement_ins, 4),
        "nOos": int(n_oos) if n_oos is not None else None,
        "splitTime": str(split_time)[:10] if split_time else None,
        "perClassRecall": per_class,
        "confusion": confusion,
    }


def _extract_calibration(val: dict) -> dict:
    """Export peak calibration metadata plus broken power-law / curve params."""
    pc = val.get("peak_calibration") or {}
    model = pc.get("model") or pc.get("method") or (
        "broken_power_law" if pc.get("hinge_log10_counts") is not None
        else ("nonlinear" if pc.get("knots") or pc.get("curve") else "linear")
    )
    out: dict = {
        "slope": _rfloat(pc.get("slope"), 4),
        "intercept": _rfloat(pc.get("intercept"), 4),
        "r": _rfloat(pc.get("r"), 4),
        "n": int(pc["n"]) if pc.get("n") is not None else 0,
        "method": model,
    }
    for key in ("hinge_log10_counts", "hinge_counts", "high_slope",
                "knots_x", "knots_y", "poly_coeffs", "curve"):
        if key in pc and pc[key] is not None:
            out[key] = pc[key]
    return out


def _extract_fusion(fusion: dict | None) -> dict | None:
    if not fusion:
        return None
    neup = fusion.get("neupert") or {}
    n_total = neup.get("n_total")
    if n_total is None:
        n_total = neup.get("n_with_lead")
    p_val = (
        neup.get("p_value")
        if neup.get("p_value") is not None
        else neup.get("wilcoxon_p")
        if neup.get("wilcoxon_p") is not None
        else neup.get("sign_test_p")
    )
    dual_mutual = fusion.get("dual_confirm_mutual_coverage") or fusion.get("dual_confirm_by_class")
    return {
        "nSoft": fusion.get("n_soft"),
        "nSoftCovered": fusion.get("n_soft_with_hel1os_coverage"),
        "nHard": fusion.get("n_hard"),
        "nMaster": fusion.get("n_master"),
        "nDualConfirmed": fusion.get("n_dual_confirmed"),
        "dualRateMutual": _rfloat(fusion.get("dual_confirm_rate_mutual_coverage"), 4),
        "dualByClass": dual_mutual,
        "dualRateByClass": fusion.get("dual_confirm_rate_by_class"),
        "dualByClassAllSoft": fusion.get("dual_confirm_all_soft"),
        "neupertLeadMedianS": _rfloat(neup.get("median_lead_s"), 1),
        "neupertLeadMeanS": _rfloat(neup.get("mean_lead_s"), 1),
        "neupertIqrLeadS": neup.get("iqr_lead_s"),
        "neupertFracPositive": _rfloat(neup.get("frac_positive"), 4),
        "neupertNPositive": neup.get("n_positive"),
        "neupertPValue": _sfloat(p_val) if p_val is not None and p_val > 0 else (0.0 if p_val == 0 else None),
        "neupertN": n_total,
    }


def _extract_ensemble(ensemble: dict | None, forecast_track: dict | None) -> dict | None:
    if not ensemble:
        return None
    tm = ensemble.get("test_metrics") or {}
    em = tm.get("ensemble") or {}
    ops = ensemble.get("operating_points") or {}
    lt = ensemble.get("lead_time") or {}

    base_models = {}
    for name, m in tm.items():
        if name == "ensemble" or not isinstance(m, dict):
            continue
        base_models[name] = {
            "auc": _rfloat(m.get("ROC_AUC"), 3),
            "prAuc": _rfloat(m.get("PR_AUC"), 4),
            "tss": _rfloat(m.get("TSS"), 3),
            "hss": _rfloat(m.get("HSS"), 3),
            "brier": _rfloat(m.get("Brier"), 4),
            "bss": _rfloat(m.get("BSS"), 4),
        }

    low_far_thr = (ops.get("low_far_1_per_day") or {}).get("threshold")
    recall_thr = (ops.get("recall_max") or {}).get("threshold")
    if recall_thr is None:
        recall_thr = ensemble.get("ensemble_threshold")

    return {
        "architecture": ensemble.get("architecture"),
        "auc": _rfloat(em.get("ROC_AUC"), 3),
        "prAuc": _rfloat(em.get("PR_AUC"), 4),
        "tss": _rfloat(em.get("TSS"), 3),
        "hss": _rfloat(em.get("HSS"), 3),
        "brier": _rfloat(em.get("Brier"), 4),
        "brierClimatology": _rfloat(em.get("Brier_climatology"), 4),
        "bss": _rfloat(em.get("BSS"), 4),
        "precision": _rfloat(em.get("precision"), 4),
        "tprRecall": _rfloat(em.get("TPR_recall"), 3),
        "bootstrapCi": em.get("bootstrap_ci") or ensemble.get("bootstrap_ci"),
        "baseModels": base_models,
        "gainVsBestBase": ensemble.get("ensemble_gain_vs_best_base"),
        "metaCoefficients": ensemble.get("meta_coefficients"),
        "split": ensemble.get("split"),
        "horizon": ensemble.get("primary_horizon_min"),
        "leadMedian": _rfloat(lt.get("median_lead_min"), 1),
        "freshOnsetLeadMedian": _rfloat(lt.get("fresh_onset_lead_min"), 1),
        "fracAlreadyActive": _rfloat(lt.get("frac_already_active"), 3),
        "eventRecall": _rfloat(lt.get("event_recall"), 3),
        "nFlaresTest": lt.get("n_flares"),
        "nCaughtTest": lt.get("n_caught"),
        "operatingPoints": ops,
        "recallThreshold": _rfloat(recall_thr, 4),
        "lowFarThreshold": _rfloat(low_far_thr, 4),
        "reliability": ensemble.get("reliability"),
        "track": forecast_track,
    }


def _extract_model_comparison(modelcmp: dict | None) -> dict | None:
    if not modelcmp:
        return None
    ranking = []
    for r in modelcmp.get("ranking", []):
        ranking.append({
            "model": r.get("model"),
            "auc": _rfloat(r.get("ROC_AUC"), 3),
            "prAuc": _rfloat(r.get("PR_AUC"), 4),
            "tss": _rfloat(r.get("TSS"), 3),
            "hss": _rfloat(r.get("HSS"), 3),
            "precision": _rfloat(r.get("precision"), 4),
            "brier": _rfloat(r.get("Brier"), 4),
            "bss": _rfloat(r.get("BSS"), 4),
        })
    return {
        "horizon": modelcmp.get("horizon_min"),
        "testPeriod": modelcmp.get("test_period"),
        "nTest": modelcmp.get("n_test"),
        "winner": modelcmp.get("winner_by_auc"),
        "winnerByPrAuc": modelcmp.get("winner_by_pr_auc"),
        "note": modelcmp.get("note"),
        "purged": bool(modelcmp.get("purge_days") or "purge" in str(modelcmp.get("note", "")).lower()),
        "purgeDays": modelcmp.get("purge_days"),
        "ranking": ranking,
    }


def _extract_qpp(qpp: dict | None) -> dict | None:
    if not qpp:
        return None
    p_val = qpp.get("red_noise_p_threshold")
    return {
        "method": qpp.get("method") or (
            "AFINO red-noise BIC" if (qpp.get("delta_bic_threshold") is not None or qpp.get("median_delta_bic_detected") is not None)
            else "Lomb-Scargle"
        ),
        "fraction": _rfloat(qpp.get("qpp_fraction"), 4),
        "nDetected": qpp.get("n_qpp_detected"),
        "nRawCandidates": qpp.get("n_raw_candidates"),
        "nBgVetoed": qpp.get("n_bg_artifact_vetoed"),
        "nAnalysed": qpp.get("n_flares_analysed"),
        "medianPeriodS": _rfloat(qpp.get("median_qpp_period_s"), 1),
        "periodRangeS": qpp.get("period_range_detected_s") or qpp.get("period_range_s"),
        "searchRangeS": qpp.get("period_range_s"),
        "deltaBicThreshold": _rfloat(qpp.get("delta_bic_threshold"), 1),
        "medianDeltaBic": _rfloat(
            qpp.get("median_delta_bic_detected")
            if qpp.get("median_delta_bic_detected") is not None
            else qpp.get("median_delta_bic"),
            2,
        ),
        "medianRedNoiseAlpha": _rfloat(qpp.get("median_red_noise_alpha"), 2),
        "medianRedNoiseAlphaBright": _rfloat(qpp.get("median_red_noise_alpha_bright_1000"), 2),
        "redNoisePThreshold": _rfloat(p_val, 4) if p_val is not None else None,
        "boundaryFraction": _rfloat(
            qpp.get("period_to_dur3_gt_080_frac")
            if qpp.get("period_to_dur3_gt_080_frac") is not None
            else qpp.get("boundary_fraction"),
            3,
        ),
        "note": qpp.get("note"),
    }


def _extract_sharp(sharp_abl: dict | None) -> dict | None:
    if not sharp_abl:
        return None
    horizons_out = []
    raw_h = sharp_abl.get("horizons") or sharp_abl.get("multi_horizon")
    if isinstance(raw_h, dict):
        items = sorted(raw_h.items(), key=lambda kv: int(str(kv[0]).rstrip("mh")) if str(kv[0]).rstrip("mh").isdigit() else 0)
        for k, v in items:
            if not isinstance(v, dict):
                continue
            xo = (v.get("xray_only") or {}).get("metrics") or v.get("xray_only") or {}
            xs = (v.get("xray_plus_sharp") or {}).get("metrics") or v.get("xray_plus_sharp") or {}
            bf = v.get("sharp_benefit") or {}
            h_min = v.get("horizon_min")
            if h_min is None and str(k).isdigit():
                h_min = int(k)
            horizons_out.append({
                "h": h_min if h_min is not None else k,
                "xrayAuc": _rfloat(xo.get("ROC_AUC"), 3),
                "sharpAuc": _rfloat(xs.get("ROC_AUC"), 3),
                "benefitAuc": _rfloat(bf.get("ROC_AUC"), 3),
                "xrayPrAuc": _rfloat(xo.get("PR_AUC"), 4),
                "sharpPrAuc": _rfloat(xs.get("PR_AUC"), 4),
                "benefitPrAuc": _rfloat(bf.get("PR_AUC"), 4),
                "xrayTss": _rfloat(xo.get("TSS"), 3),
                "sharpTss": _rfloat(xs.get("TSS"), 3),
                "benefitTss": _rfloat(bf.get("TSS"), 3),
                "xrayBss": _rfloat(xo.get("BSS"), 4),
                "sharpBss": _rfloat(xs.get("BSS"), 4),
            })
    elif isinstance(raw_h, list):
        for v in raw_h:
            if not isinstance(v, dict):
                continue
            xo = (v.get("xray_only") or {}).get("metrics") or v.get("xray_only") or {}
            xs = (v.get("xray_plus_sharp") or {}).get("metrics") or v.get("xray_plus_sharp") or {}
            bf = v.get("sharp_benefit") or {}
            horizons_out.append({
                "h": v.get("horizon_min") or v.get("h"),
                "xrayAuc": _rfloat(xo.get("ROC_AUC"), 3),
                "sharpAuc": _rfloat(xs.get("ROC_AUC"), 3),
                "benefitAuc": _rfloat(bf.get("ROC_AUC"), 3),
                "xrayPrAuc": _rfloat(xo.get("PR_AUC"), 4),
                "sharpPrAuc": _rfloat(xs.get("PR_AUC"), 4),
                "benefitPrAuc": _rfloat(bf.get("PR_AUC"), 4),
                "xrayTss": _rfloat(xo.get("TSS"), 3),
                "sharpTss": _rfloat(xs.get("TSS"), 3),
                "benefitTss": _rfloat(bf.get("TSS"), 3),
                "xrayBss": _rfloat(xo.get("BSS"), 4),
                "sharpBss": _rfloat(xs.get("BSS"), 4),
            })

    xo_top = (sharp_abl.get("xray_only") or {}).get("metrics") or {}
    xs_top = (sharp_abl.get("xray_plus_sharp") or {}).get("metrics") or {}
    bf_top = sharp_abl.get("sharp_benefit") or {}
    if not xo_top and horizons_out:
        first = horizons_out[0]
        xray_auc = first["xrayAuc"]
        sharp_auc = first["sharpAuc"]
        benefit_auc = first["benefitAuc"]
        benefit_tss = first["benefitTss"]
        benefit_pr = first["benefitPrAuc"]
    else:
        xray_auc = _rfloat(xo_top.get("ROC_AUC"), 3)
        sharp_auc = _rfloat(xs_top.get("ROC_AUC"), 3)
        benefit_auc = _rfloat(bf_top.get("ROC_AUC"), 3)
        benefit_tss = _rfloat(bf_top.get("TSS"), 3)
        benefit_pr = _rfloat(bf_top.get("PR_AUC"), 4)

    return {
        "coverage": _rfloat(sharp_abl.get("sharp_coverage_frac"), 3),
        "primaryHorizon": sharp_abl.get("primary_horizon_min", 30),
        "xrayAuc": xray_auc,
        "sharpAuc": sharp_auc,
        "benefitAuc": benefit_auc,
        "benefitTss": benefit_tss,
        "benefitPrAuc": benefit_pr,
        "horizons": horizons_out or None,
        "topFeatures": [
            d["feature"].replace("sharp_", "").replace("_max", "")
            for d in sharp_abl.get("top_sharp_features", [])
            if isinstance(d, dict) and "feature" in d
        ],
        "validation": sharp_abl.get("timeline_validation"),
    }


def build_payload(cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    cat = pd.read_csv(cfg.paths["catalogs"] / "solexs_flares.csv",
                      parse_dates=["start_time", "peak_time", "end_time"])
    val = _read_json(cfg.paths["catalogs"] / "validation.json") or {}
    lc = pd.read_parquet(cfg.paths["outputs"] / "processed" / "lightcurve.parquet")

    forecast = _read_json(cfg.paths["forecasting"] / "forecast_metrics.json")
    fusion = _read_json(cfg.paths["fusion"] / "fusion_report.json")
    modelcmp = _read_json(cfg.paths["forecasting"] / "model_comparison.json")
    ensemble = _read_json(cfg.paths["forecasting"] / "ensemble_metrics.json")
    multiclass = _read_json(cfg.paths["forecasting"] / "multiclass_metrics.json")
    qpp = _read_json(cfg.paths["catalogs"] / "qpp_report.json")
    sharp_abl = _read_json(cfg.paths["forecasting"] / "sharp_ablation.json")

    # Join real instrument provenance from master_catalog.csv
    prov_map: dict[str, str] = {}
    master_path = cfg.paths["fusion"] / "master_catalog.csv"
    if master_path.exists():
        mc_df = pd.read_csv(master_path, usecols=lambda c: c in {"soft_id", "confidence"})
        if "soft_id" in mc_df.columns and "confidence" in mc_df.columns:
            mc_df = mc_df.dropna(subset=["soft_id", "confidence"])
            prov_map = dict(zip(mc_df["soft_id"].astype(str), mc_df["confidence"].astype(str)))

    # Join real DONKI active region & heliographic coordinates within +-10 min
    external_dir = cfg.paths["outputs"].parent / "data" / "external"
    donki = _load_donki_lookup(external_dir)

    # Class-resolved probability track (20-min peak) for live C/M/X bars.
    mct_path = cfg.paths["forecasting"] / "multiclass_probability.parquet"
    mc_track = None
    if mct_path.exists():
        mt = pd.read_parquet(mct_path)
        mt["tbin"] = pd.to_datetime(mt["time"]).dt.floor("20min")
        cols = [c for c in ("p_C", "p_M", "p_X") if c in mt.columns]
        tg = mt.groupby("tbin")[cols].max().reset_index()
        mc_track = {"t": [_short_ts(t) for t in tg["tbin"]]}
        for c in cols:
            mc_track[c] = [round(float(v), 3) for v in tg[c]]

    # Ensemble probability track (20-min peak), the live forecast-alert driver.
    tl_path = cfg.paths["forecasting"] / "ensemble_timeline.parquet"
    forecast_track = None
    if tl_path.exists():
        tl = pd.read_parquet(tl_path)
        tl["tbin"] = pd.to_datetime(tl["time"]).dt.floor("20min")
        p_col = "p_ens" if "p_ens" in tl.columns else ("p_cal" if "p_cal" in tl.columns else tl.columns[-1])
        tg = tl.groupby("tbin")[p_col].max().reset_index()
        forecast_track = {
            "t": [_short_ts(t) for t in tg["tbin"]],
            "p": [round(float(p), 4) for p in tg[p_col]],
        }
        if "top_drivers" in tl.columns:
            drivers_map: dict[str, list] = {}
            non_empty = tl[tl["top_drivers"].astype(str).str.len() > 2]
            if len(non_empty):
                peak_idx = non_empty.groupby("tbin")[p_col].idxmax()
                for _, row in non_empty.loc[peak_idx].iterrows():
                    try:
                        parsed = json.loads(str(row["top_drivers"]))
                        if parsed:
                            drivers_map[_short_ts(row["tbin"])] = parsed
                    except Exception:
                        continue
            if drivers_map:
                forecast_track["drivers"] = drivers_map

    # Dedicated 6h/12h X-ray + SHARP forecast tracks (60-min max bins).
    sharp_out = _extract_sharp(sharp_abl)
    st_path = cfg.paths["forecasting"] / "sharp_horizon_timeline.parquet"
    if sharp_out is not None and st_path.exists():
        st = pd.read_parquet(st_path)
        st["tbin"] = pd.to_datetime(st["time"]).dt.floor("60min")
        agg_cols = {c: "max" for c in ("p_6h", "p_12h") if c in st.columns}
        if agg_cols:
            sg = st.groupby("tbin").agg(agg_cols).reset_index().sort_values("tbin")
            tracks: dict[str, list] = {"t": [_short_ts(t) for t in sg["tbin"]]}
            if "p_6h" in sg.columns:
                tracks["p6h"] = [_rfloat(v, 4) for v in sg["p_6h"]]
            if "p_12h" in sg.columns:
                tracks["p12h"] = [_rfloat(v, 4) for v in sg["p_12h"]]
            sharp_out["tracks"] = tracks
            thresholds: dict[str, float | None] = {}
            for h_item in (sharp_abl or {}).get("horizons") or []:
                h_min = h_item.get("horizon_min")
                thr_val = (h_item.get("xray_plus_sharp") or {}).get("threshold")
                if h_min == 360 and thr_val is not None:
                    thresholds["t6h"] = _rfloat(thr_val, 4)
                elif h_min == 720 and thr_val is not None:
                    thresholds["t12h"] = _rfloat(thr_val, 4)
            if thresholds:
                sharp_out["thresholds"] = thresholds

    # --- Flares ----------------------------------------------------------
    cat = cat.sort_values("peak_time").reset_index(drop=True)
    if len(donki):
        cat_match = pd.merge_asof(
            cat[["peak_time"]].assign(_idx=np.arange(len(cat))),
            donki,
            on="peak_time",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=10),
        ).sort_values("_idx").reset_index(drop=True)
    else:
        cat_match = None

    flares = []
    n_ar_matched = 0
    n_loc_real = 0
    for i, r in cat.iterrows():
        fid = str(r["flare_id"])
        letter = str(r["class_solexs"])[0]
        ar = None
        loc_real = False
        lon, lat = _disk_position(i)
        if cat_match is not None:
            m = cat_match.iloc[i]
            if pd.notna(m["ar"]):
                ar = str(m["ar"])
                n_ar_matched += 1
            if pd.notna(m["lon"]) and pd.notna(m["lat"]):
                lon, lat = round(float(m["lon"]), 1), round(float(m["lat"]), 1)
                loc_real = True
                n_loc_real += 1

        flares.append({
            "id": fid,
            "t": r["peak_time"].strftime("%Y-%m-%dT%H:%M:%S"),
            "start": r["start_time"].strftime("%Y-%m-%dT%H:%M:%S"),
            "end": r["end_time"].strftime("%Y-%m-%dT%H:%M:%S"),
            "cls": str(r["class_solexs"]),
            "clsGoes": str(r["class_goes"]) if pd.notna(r["class_goes"]) else None,
            "letter": letter,
            "counts": round(float(r["peak_counts"]), 1),
            "flux": _sfloat(r.get("flux_pred")) if pd.notna(r.get("flux_pred")) else None,
            "fluxGoes": _sfloat(r.get("flux_goes")) if pd.notna(r.get("flux_goes")) else None,
            "sig": round(float(r["peak_significance"]), 1),
            "durMin": round(float(r["duration_s"]) / 60.0, 1),
            "lon": lon,
            "lat": lat,
            "locReal": loc_real,
            "ar": ar,
            "confidence": prov_map.get(fid, "SOFT-ONLY"),
        })

    # --- Downsampled light curve (20-min): soft + GOES + hard X-ray -------
    lc = lc.dropna(subset=["counts"]).copy()
    lc["tbin"] = pd.to_datetime(lc["time"]).dt.floor("20min")
    g = lc.groupby("tbin").agg(counts=("counts", "mean"),
                               xrsb=("xrsb", "mean")).reset_index()

    hel_path = cfg.paths["outputs"] / "processed" / "hel1os_lightcurve.parquet"
    hard_map: dict = {}
    if hel_path.exists():
        hlc = pd.read_parquet(hel_path, columns=["time", "broad"])
        hlc["tbin"] = pd.to_datetime(hlc["time"]).dt.floor("20min")
        hg = hlc.groupby("tbin").agg(broad=("broad", "mean")).reset_index()
        hard_map = dict(zip(hg["tbin"], hg["broad"]))

    light = {
        "t": [_short_ts(t) for t in g["tbin"]],
        "counts": [round(float(c), 1) for c in g["counts"]],
        "xrsb": [_sfloat(x) for x in g["xrsb"]],
        "hard": [
            None if t not in hard_map or not np.isfinite(hard_map[t])
            else round(float(hard_map[t]), 1)
            for t in g["tbin"]
        ],
    }

    # --- Distributions / scatter ----------------------------------------
    dist = {k: int((cat["class_solexs"].str[0] == k).sum())
            for k in ["A", "B", "C", "M", "X"]}
    scat = cat.dropna(subset=["flux_goes"])
    scatter = [
        [round(float(c), 1), _sfloat(f), str(cl)[0]]
        for c, f, cl in zip(scat["peak_counts"], scat["flux_goes"], scat["class_goes"])
    ]

    val_norm = _extract_validation(val)
    calib_out = _extract_calibration(val)
    ens_out = _extract_ensemble(ensemble, forecast_track)

    mc_classes = {}
    if multiclass:
        for c, v in (multiclass.get("classes") or {}).items():
            m = v.get("metrics") or {}
            mc_classes[c] = {
                "auc": _rfloat(m.get("ROC_AUC"), 3),
                "prAuc": _rfloat(m.get("PR_AUC"), 4),
                "tss": _rfloat(m.get("TSS"), 3),
                "brier": _rfloat(m.get("Brier"), 4),
                "bss": _rfloat(m.get("BSS"), 4),
                "recall": _rfloat(v.get("event_recall"), 3),
                "lead": _rfloat(v.get("median_lead_min"), 1),
                "label": v.get("label"),
            }

    payload = {
        "meta": {
            "dateStart": val["date_range"][0][:10],
            "dateEnd": val["date_range"][1][:10],
            "nDays": val["n_days"],
            "nArMatched": n_ar_matched,
            "nLocReal": n_loc_real,
            "lightCadenceMin": 20,
        },
        "kpis": {
            "nFlares": val["n_flares"],
            "nX": dist["X"], "nM": dist["M"], "nC": dist["C"],
            "agreement": val_norm["agreement"],
            "agreementIsOos": val_norm["agreementIsOos"],
            "agreementInSample": val_norm["agreementInSample"],
            "calibR": calib_out["r"],
            "xRecovered": (val.get("recovery") or {}).get("by_class", {}).get("X", [0, 0]),
            "recallOverall": (val.get("recovery") or {}).get("recall_overall"),
        },
        "flares": flares,
        "light": light,
        "dist": dist,
        "recovery": (val.get("recovery") or {}).get("by_class", {}),
        "scatter": scatter,
        "calib": calib_out,
        "validation": val_norm,
        "fusion": _extract_fusion(fusion),
        "forecast": ({
            "primaryHorizon": forecast["primary_horizon_min"],
            "skillCurve": [
                {"h": s["horizon_min"],
                 "auc": _rfloat(s["soft_plus_hard"]["ROC_AUC"], 3),
                 "aucSoft": _rfloat(s["soft"]["ROC_AUC"], 3),
                 "prAuc": _rfloat(s["soft_plus_hard"].get("PR_AUC"), 4),
                 "tss": _rfloat(s["soft_plus_hard"]["TSS"], 3),
                 "bss": _rfloat(s["soft_plus_hard"].get("BSS"), 4),
                 "precision": _rfloat(s["soft_plus_hard"]["precision"], 4),
                 "precisionSoft": _rfloat(s["soft"]["precision"], 4),
                 "far": _rfloat(s["soft_plus_hard"]["false_alarm_ratio"], 3),
                 "lead": _rfloat(s.get("median_lead_min"), 1)}
                for s in forecast["skill_vs_leadtime"]],
            "primary": forecast["primary_soft_plus_hard"],
            "fusionBenefit": forecast["fusion_benefit"],
            "leadMedian": _rfloat((forecast.get("primary_lead_time") or {}).get("median_lead_min"), 1),
            "freshOnsetLeadMedian": _rfloat((forecast.get("primary_lead_time") or {}).get("fresh_onset_lead_min"), 1),
            "fracAlreadyActive": _rfloat((forecast.get("primary_lead_time") or {}).get("frac_already_active"), 3),
            "eventRecall": _rfloat((forecast.get("primary_lead_time") or {}).get("event_recall"), 3),
            "bestModel": forecast.get("best_model"),
            "walkForward": forecast.get("walk_forward_cv"),
            "baselines": forecast.get("baselines"),
        } if forecast else None),
        "modelComparison": _extract_model_comparison(modelcmp),
        "ensemble": ens_out,
        "multiclass": ({
            "horizon": multiclass["primary_horizon_min"],
            "monotonicityViolations": (
                (multiclass.get("monotonicity") or {}).get("post_violations")
                if multiclass.get("monotonicity")
                else multiclass.get("monotonicity_violations", 0)
            ),
            "monotonicityRawViolations": (multiclass.get("monotonicity") or {}).get("raw_violations"),
            "classes": mc_classes,
            "track": mc_track,
        } if multiclass else None),
        "qpp": _extract_qpp(qpp),
        "sharp": sharp_out,
        "climate": (
            json.loads((cfg.paths["forecasting"] / "solar_climate_forecast.json").read_text(encoding="utf-8"))
            if (cfg.paths["forecasting"] / "solar_climate_forecast.json").exists()
            else None
        ),
    }
    return payload


def export(cfg: Config | None = None, verbose: bool = True) -> None:
    cfg = cfg or load_config()
    payload = build_payload(cfg)
    out = cfg.paths["outputs"].parent / "app" / "web" / "data" / "data.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "window.TEJAS = " + json.dumps(payload, separators=(",", ":")) + ";",
        encoding="utf-8",
    )
    if verbose:
        size_kb = out.stat().st_size / 1024
        print(f"Exported {len(payload['flares'])} flares "
              f"({payload['meta']['nArMatched']} DONKI AR matched, "
              f"{payload['meta']['nLocReal']} real heliographic coords), "
              f"{len(payload['light']['t'])} light-curve points "
              f"-> {out}  ({size_kb:.0f} KiB)")


if __name__ == "__main__":
    export()
