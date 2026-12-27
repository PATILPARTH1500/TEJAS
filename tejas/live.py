"""Real-time Space Weather Inference using live NOAA SWPC telemetry + trained TEJAS model.

Pulls live 1-minute GOES X-ray flux, live 7-day catalogued flares, and live NOAA
Active Regions, maps GOES 1-8A flux through TEJAS's SoLEXS<->GOES broken power-law
calibration, computes the exact causal physics + flare-history feature vector, and
runs TEJAS's trained Platt-calibrated L2-Logistic forecaster live on today's Sun.

CLI:
    python -m tejas.live          # prints live JSON payload to stdout
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from joblib import load

from . import detection as D
from . import forecast as F
from . import models
from .config import Config, load_config
from .ensemble import top_feature_drivers
from .goes import class_to_flux, flux_to_class

_XRAY_3D_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-3-day.json"
_FLARES_7D_URL = "https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json"
_REGIONS_URL = "https://services.swpc.noaa.gov/json/solar_regions.json"
_LOC_RE = re.compile(r"([NS])(\d+)([EW])(\d+)")


def _invert_solexs_calibration(flux: np.ndarray, val_report: dict) -> np.ndarray:
    """Invert TEJAS's broken power-law SoLEXS->GOES calibration to equivalent counts/s."""
    pc = val_report.get("peak_calibration", {})
    slope = float(pc.get("slope", 0.7014))
    intercept = float(pc.get("intercept", -6.95))
    hinge_lx = pc.get("hinge_log10_counts")
    high_slope = pc.get("high_slope")

    ly = np.log10(np.clip(np.asarray(flux, dtype="float64"), 1e-9, None))
    if hinge_lx is not None and high_slope is not None:
        h = float(hinge_lx)
        hs = float(high_slope)
        hinge_ly = intercept + slope * h
        lx = np.where(ly <= hinge_ly, (ly - intercept) / slope, h + (ly - hinge_ly) / hs)
    else:
        lx = (ly - intercept) / slope
    return np.clip(10.0 ** lx, 1.0, 1e7)


def _parse_location(loc: str | None) -> tuple[float | None, float | None]:
    if not loc:
        return None, None
    m = _LOC_RE.search(str(loc).upper())
    if not m:
        return None, None
    lat = float(m.group(2)) * (1.0 if m.group(1) == "N" else -1.0)
    lon = float(m.group(4)) * (1.0 if m.group(3) == "W" else -1.0)
    return lon, lat


def fetch_live_state(cfg: Config | None = None, timeout: int = 15) -> dict:
    """Fetch live NOAA SWPC feeds and run live TEJAS 30-min M+ flare inference."""
    cfg = cfg or load_config()
    xr_raw = requests.get(_XRAY_3D_URL, timeout=timeout).json()
    fl_raw = requests.get(_FLARES_7D_URL, timeout=timeout).json()
    rg_raw = requests.get(_REGIONS_URL, timeout=timeout).json()

    # 1. Build 1-minute live GOES XRSB (0.1-0.8nm) and XRSA (0.05-0.4nm) series
    long_rows, short_rows = [], []
    for r in xr_raw:
        t = r.get("time_tag")
        f = r.get("flux")
        e = r.get("energy")
        if not t or f is None or f <= 0:
            continue
        if e == "0.1-0.8nm":
            long_rows.append((t, float(f)))
        elif e == "0.05-0.4nm":
            short_rows.append((t, float(f)))

    df_l = pd.DataFrame(long_rows, columns=["time", "xrsb"])
    df_l["time"] = pd.to_datetime(df_l["time"], utc=True).dt.tz_convert(None)
    df_l = df_l.drop_duplicates("time").sort_values("time").reset_index(drop=True)

    df_s = pd.DataFrame(short_rows, columns=["time", "xrsa"])
    df_s["time"] = pd.to_datetime(df_s["time"], utc=True).dt.tz_convert(None)
    df_s = df_s.drop_duplicates("time").sort_values("time").reset_index(drop=True)

    df = df_l.merge(df_s, on="time", how="left")

    # 2. Invert TEJAS SoLEXS<->GOES calibration to equivalent counts/s & annotate causally
    val_path = cfg.paths["catalogs"] / "validation.json"
    val_rep = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {}
    df["counts"] = _invert_solexs_calibration(df["xrsb"].to_numpy(), val_rep)

    ann = D.annotate(df[["time", "counts"]], cfg, cadence_s=60.0, is_rate=True)
    m = F.make_features(ann[["time", "counts", "background", "significance"]])

    # 3. Parse live 7-day NOAA flares for strictly causal flare-history features
    flares_out = []
    cat_rows = []
    for r in fl_raw:
        cls = r.get("max_class") or r.get("current_class")
        bt = r.get("begin_time")
        pt = r.get("max_time") or bt
        et = r.get("end_time") or pt
        if not cls or not pt:
            continue
        t_st = pd.to_datetime(bt, utc=True).tz_convert(None) if bt else pd.to_datetime(pt, utc=True).tz_convert(None)
        t_pk = pd.to_datetime(pt, utc=True).tz_convert(None)
        t_en = pd.to_datetime(et, utc=True).tz_convert(None)
        flux = class_to_flux(cls)
        cat_rows.append({
            "start_time": t_st,
            "peak_time": t_pk,
            "end_time": t_en,
            "class_solexs": cls,
            "flux_pred": flux if np.isfinite(flux) else 1e-7,
        })
        dur_min = max(1.0, (t_en - t_st).total_seconds() / 60.0)
        flares_out.append({
            "id": f"LIVE-{len(flares_out)+1:03d}",
            "t": t_pk.isoformat(),
            "start": t_st.isoformat(),
            "end": t_en.isoformat(),
            "cls": cls,
            "letter": cls[0].upper(),
            "flux": float(flux) if np.isfinite(flux) else None,
            "durMin": round(dur_min, 1),
            "confidence": "NOAA GOES LIVE",
        })

    cat_df = pd.DataFrame(cat_rows) if cat_rows else pd.DataFrame(
        columns=["start_time", "peak_time", "end_time", "class_solexs", "flux_pred"]
    )
    c_ends = cat_df[cat_df["class_solexs"].astype(str).str[0].isin(["C", "M", "X"])]["end_time"] if len(cat_df) else pd.Series([], dtype="datetime64[ns]")
    m = F.add_time_since_flare(m, c_ends)
    m = F.add_flare_history(m, cat_df)

    # Hard X-ray features are NaN on GOES-only live feed (handled natively by our imputer/LGBM!)
    for hc in F.HARD_FEATURES:
        m[hc] = 0.0 if hc == "hel1os_available" else np.nan

    # 4. Run TEJAS's actual trained Platt-calibrated L2-Logistic forecaster live!
    ens_jb = cfg.paths["models"] / "ensemble.joblib"
    ens_m_path = cfg.paths["forecasting"] / "ensemble_metrics.json"
    prob_live = None
    prob_series = []
    top_drivers = []
    thr_recall = 0.016
    thr_low_far = 0.046

    if ens_m_path.exists():
        em = json.loads(ens_m_path.read_text(encoding="utf-8"))
        thr_recall = float(em.get("operating_points", {}).get("recall_max", {}).get("threshold", thr_recall))
        thr_low_far = float(em.get("operating_points", {}).get("low_far_1_per_day", {}).get("threshold", thr_low_far))

    if ens_jb.exists() and len(m):
        art = load(ens_jb)
        feats = art["features"]
        lr_model = art.get("logistic") or art.get("lgbm")
        cal_lr = art.get("cal_lr") or art.get("cal_lgbm")
        valid_m = m.dropna(subset=["counts", "log_counts"]).copy()
        for fcol in feats:
            if fcol not in valid_m.columns:
                valid_m[fcol] = np.nan
        if len(valid_m) and lr_model is not None:
            p_raw = lr_model.predict_proba(valid_m[feats])[:, 1]
            p_cal = models.apply_platt(cal_lr, p_raw) if cal_lr is not None else p_raw
            prob_live = float(p_cal[-1])
            if hasattr(lr_model, "named_steps"):
                top_drivers = top_feature_drivers(lr_model, valid_m.iloc[[-1]], feats, top_k=3)[0]
            valid_m["p_live"] = p_cal
            # 10-min resampled live probability curve
            valid_m["t10"] = valid_m["time"].dt.floor("10min")
            pg = valid_m.groupby("t10")["p_live"].max().reset_index()
            prob_series = [[t.isoformat(), round(float(p), 4)] for t, p in zip(pg["t10"], pg["p_live"])]

    # 5. Active regions currently on the visible solar disk (latest observation date)
    regions_out = []
    if rg_raw:
        dates = [r.get("observed_date") for r in rg_raw if r.get("observed_date")]
        latest_date = max(dates) if dates else None
        for r in rg_raw:
            if latest_date and r.get("observed_date") != latest_date:
                continue
            lon, lat = _parse_location(r.get("location"))
            regions_out.append({
                "ar": f"AR {r.get('region')}" if r.get("region") else "Unassigned",
                "location": r.get("location"),
                "lon": lon,
                "lat": lat,
                "magClass": r.get("mag_class") or "Alpha",
                "area": r.get("area"),
                "spots": r.get("number_spots"),
                "cProb": r.get("c_flare_probability"),
                "mProb": r.get("m_flare_probability"),
                "xProb": r.get("x_flare_probability"),
            })

    # 6. Downsample 3-day live X-ray light curve to 10-min bins for crisp charting
    df["t10"] = df["time"].dt.floor("10min")
    g = df.groupby("t10").agg(xrsb=("xrsb", "mean"), counts=("counts", "mean")).reset_index()

    latest_row = df.iloc[-1]
    latest_flux = float(latest_row["xrsb"])
    latest_cls = flux_to_class(latest_flux)

    return {
        "fetchedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latestTime": latest_row["time"].isoformat(),
        "currentFlux": float(f"{latest_flux:.3e}"),
        "currentClass": latest_cls,
        "probM30m": round(prob_live, 4) if prob_live is not None else None,
        "topDrivers": top_drivers,
        "thresholds": {"recallMax": round(thr_recall, 4), "lowFar": round(thr_low_far, 4)},
        "light": {
            "t": [t.isoformat() for t in g["t10"]],
            "counts": [round(float(c), 1) for c in g["counts"]],
            "xrsb": [float(f"{x:.3e}") for x in g["xrsb"]],
        },
        "forecastTrack": prob_series,
        "flares": sorted(flares_out, key=lambda x: x["t"], reverse=True)[:12],
        "activeRegions": regions_out,
    }


if __name__ == "__main__":
    print(json.dumps(fetch_live_state()))
