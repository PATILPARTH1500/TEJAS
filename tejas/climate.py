"""Long-term Space Climate Forecaster (10-Year & 50-Year Solar Cycle Outlook).

Scientific boundary:
  * Individual solar flares cannot be predicted years ahead (active regions live
    days to weeks). Over 10-50 year horizons, space climate forecasts
    **statistical flare-rate envelopes** driven by the ~11-year Schwabe solar
    cycle and ~88-year Gleissberg secular modulation.

Methodology:
  1. Fetches and caches NOAA SWPC / SILSO observed monthly Sunspot Numbers
     (1749-present) and official NOAA Solar Cycle 25 predictions.
  2. Calibrates monthly SSN -> annual M+ and X+ flare rates directly against
     TEJAS's 2024-2026 Cycle 25 catalogue (with standard GOES scaling).
  3. Runs a 500-member Monte Carlo ensemble of asymmetric Hathaway solar cycles
     (Solar Cycles 25 -> 26 -> 27 -> 28 -> 29, covering 2026-2076) with
     empirically sampled cycle periods (11.0 +/- 1.1 yr) and Gleissberg-modulated
     amplitudes, producing honest widening 50% (IQR) and 90% (p05-p95) fan bands.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import Config, load_config

_OBS_URL = "https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json"
_PRED_URL = "https://services.swpc.noaa.gov/json/solar-cycle/predicted-solar-cycle.json"


def _fetch_json(url: str, cache_path: Path, timeout: int = 20) -> list[dict]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        cache_path.write_text(json.dumps(data), encoding="utf-8")
        return data
    except Exception:
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        raise


def load_solar_cycle_data(cfg: Config | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load observed (1749-present) and official NOAA predicted monthly SSN."""
    cfg = cfg or load_config()
    ext = cfg.paths["external"]
    obs_raw = _fetch_json(_OBS_URL, ext / "noaa_observed_solar_cycle.json")
    pred_raw = _fetch_json(_PRED_URL, ext / "noaa_predicted_solar_cycle.json")

    obs_rows = []
    for row in obs_raw:
        tt = row.get("time-tag")
        ssn = row.get("ssn")
        if tt and ssn is not None and ssn >= 0:
            obs_rows.append({"time": pd.to_datetime(tt + "-01"), "ssn": float(ssn)})
    obs = pd.DataFrame(obs_rows).dropna().sort_values("time").reset_index(drop=True)
    obs["ssn_smooth"] = obs["ssn"].rolling(13, center=True, min_periods=1).mean()

    pred_rows = []
    for row in pred_raw:
        tt = row.get("time-tag")
        ssn = row.get("predicted_ssn")
        if tt and ssn is not None:
            pred_rows.append({
                "time": pd.to_datetime(tt + "-01"),
                "ssn": float(ssn),
                "high": float(row.get("high_ssn", ssn)),
                "low": float(row.get("low_ssn", ssn)),
            })
    pred = pd.DataFrame(pred_rows).dropna().sort_values("time").reset_index(drop=True)
    return obs, pred


def _hathaway(t_yr: np.ndarray, amp: float, period_yr: float, b_frac: float = 0.38, c: float = 0.71) -> np.ndarray:
    """Asymmetric Hathaway (1994) solar cycle profile normalized to peak = ``amp``."""
    u = np.clip(t_yr, 0.0, None)
    b = max(1.5, period_yr * b_frac)
    raw = (u ** 3) / np.maximum(np.exp((u / b) ** 2) - c, 1e-6)
    # Normalize peak to amp
    peak = float(np.max(raw)) if len(raw) and np.max(raw) > 0 else 1.0
    # Compute analytical peak over [0, period_yr] so short slices stay properly scaled
    grid = np.linspace(0.0, period_yr, 200)
    g_raw = (grid ** 3) / np.maximum(np.exp((grid / b) ** 2) - c, 1e-6)
    norm = float(np.max(g_raw)) if np.max(g_raw) > 0 else peak
    return amp * (raw / norm)


def calibrate_flare_rates(cfg: Config, obs: pd.DataFrame) -> dict:
    """Calibrate annual M+ and X+ flare rates per unit SSN from TEJAS's Cycle 25 catalog."""
    cat_path = cfg.paths["catalogs"] / "solexs_flares.csv"
    if not cat_path.exists():
        # Literature fallback (GOES 1975-2025 averages)
        return {"m_per_year_at_ssn100": 240.0, "x_per_year_at_ssn100": 18.0, "mean_ssn_calib": 140.0}

    cat = pd.read_csv(cat_path, parse_dates=["start_time"])
    letters = cat["class_goes"].fillna(cat["class_solexs"]).astype(str).str[0]
    t0, t1 = cat["start_time"].min(), cat["start_time"].max()
    years = max(0.5, (t1 - t0).total_seconds() / (365.25 * 86400.0))

    n_mplus = int(letters.isin(["M", "X"]).sum())
    n_xplus = int((letters == "X").sum())

    obs_win = obs[(obs["time"] >= t0 - pd.Timedelta(days=30)) & (obs["time"] <= t1 + pd.Timedelta(days=30))]
    mean_ssn = float(obs_win["ssn"].mean()) if len(obs_win) else 145.0
    mean_ssn = max(40.0, mean_ssn)

    # Slight super-linear scaling of X-flares with SSN (~SSN^1.25), linear-ish for M+ (~SSN^1.10)
    m_rate_100 = (n_mplus / years) / ((mean_ssn / 100.0) ** 1.10)
    x_rate_100 = (n_xplus / years) / ((mean_ssn / 100.0) ** 1.25)
    return {
        "m_per_year_at_ssn100": round(float(m_rate_100), 1),
        "x_per_year_at_ssn100": round(float(x_rate_100), 2),
        "mean_ssn_calib": round(mean_ssn, 1),
        "calib_years": round(years, 2),
        "n_mplus_obs": n_mplus,
        "n_xplus_obs": n_xplus,
    }


def _ssn_to_rates(ssn: np.ndarray, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    s = np.clip(ssn, 0.0, None) / 100.0
    m_yr = cal["m_per_year_at_ssn100"] * (s ** 1.10)
    x_yr = cal["x_per_year_at_ssn100"] * (s ** 1.25)
    return m_yr, x_yr


def run(cfg: Config | None = None, horizon_years: int = 50, n_sims: int = 500, verbose: bool = True) -> dict:
    """Generate 10-year and 50-year Solar Cycle Space Climate forecasts."""
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    obs, pred = load_solar_cycle_data(cfg)
    cal = calibrate_flare_rates(cfg, obs)

    # Anchor forecast start at latest observed month (or Jan 2026)
    last_obs_t = obs["time"].max()
    start_year = last_obs_t.year + (last_obs_t.month - 1) / 12.0
    end_year = start_year + horizon_years

    # Quarterly grid (every 3 months -> 200 points for 50 years, super compact & smooth!)
    n_steps = horizon_years * 4 + 1
    f_years = np.linspace(start_year, end_year, n_steps)
    f_dates = [
        f"{int(np.floor(y)):04d}-{int(round((y - np.floor(y)) * 12)) + 1:02d}-01"
        if int(round((y - np.floor(y)) * 12)) < 12
        else f"{int(np.floor(y)) + 1:04d}-01-01"
        for y in f_years
    ]

    # Interpolate NOAA official Cycle 25 declining-phase forecast where available
    pred_yr = pred["time"].dt.year + (pred["time"].dt.month - 1) / 12.0
    noaa_end = float(pred_yr.max()) if len(pred) else start_year + 4.0

    # Empirical historical solar cycle statistics (Cycles 1-24, SILSO v2.0)
    # Mean period ~11.0 yr (std ~1.05 yr), mean peak SSN ~165 (std ~48, min ~80, max ~285)
    rng = np.random.default_rng(42)
    sim_ssn = np.zeros((n_sims, n_steps), dtype="float64")
    cycle_peaks_record: dict[int, list[tuple[float, float]]] = {26: [], 27: [], 28: [], 29: []}

    # Cycle 25 started Dec 2019 (2019.95), peaked ~late 2024 (~160 SSN)
    c25_start = 2019.95
    c25_amp_base = float(obs[obs["time"] >= "2020-01-01"]["ssn_smooth"].max())
    c25_amp_base = max(135.0, min(195.0, c25_amp_base))

    for s in range(n_sims):
        # Cycle 25 declining tail (tight uncertainty anchored on NOAA SWPC)
        p25 = float(np.clip(rng.normal(10.8, 0.45), 9.6, 12.2))
        a25 = float(np.clip(rng.normal(c25_amp_base, 10.0), 115.0, 210.0))
        curve = _hathaway(f_years - c25_start, a25, p25)

        # Blend smoothly with NOAA official predictions during Cycle 25 overlap
        if len(pred):
            noaa_mid = np.interp(f_years, pred_yr.to_numpy(), pred["ssn"].to_numpy(), left=np.nan, right=np.nan)
            noaa_hi = np.interp(f_years, pred_yr.to_numpy(), pred["high"].to_numpy(), left=np.nan, right=np.nan)
            noaa_lo = np.interp(f_years, pred_yr.to_numpy(), pred["low"].to_numpy(), left=np.nan, right=np.nan)
            z = float(rng.normal(0.0, 0.55))
            noaa_draw = np.clip(noaa_mid + z * 0.5 * (noaa_hi - noaa_lo), 0.0, 300.0)
            in_noaa = np.isfinite(noaa_draw) & (f_years <= noaa_end)
            # Smooth transition weight from 1.0 -> 0.0 over last 1.5 years of NOAA window
            w = np.clip((noaa_end - f_years) / 1.5, 0.0, 1.0)
            curve = np.where(in_noaa, w * noaa_draw + (1.0 - w) * curve, curve)

        # Subsequent cycles 26, 27, 28, 29, 30 with Gleissberg secular modulation (~88 yr)
        t_cur = c25_start + p25 - 0.5  # slight overlap at solar minimum
        prev_amp = a25
        gleissberg_phase = float(rng.uniform(-0.3, 0.3))
        for cyc_num in range(26, 31):
            p_k = float(np.clip(rng.normal(10.95, 1.05), 8.8, 13.4))
            # Mild Gleissberg secular envelope + AR(1) persistence + historical variance
            sec = 1.0 + 0.16 * np.sin(2.0 * np.pi * (t_cur - 2005.0) / 88.0 + gleissberg_phase)
            mean_amp = (0.35 * prev_amp + 0.65 * 155.0) * sec
            # Uncertainty widens honestly with cycle index
            amp_std = 36.0 + 6.0 * (cyc_num - 26)
            a_k = float(np.clip(rng.normal(mean_amp, amp_std), 65.0, 275.0))
            c_k = _hathaway(f_years - t_cur, a_k, p_k)
            curve = curve + c_k
            if cyc_num in cycle_peaks_record:
                pk_yr = t_cur + p_k * 0.37
                cycle_peaks_record[cyc_num].append((pk_yr, a_k))
            t_cur += p_k
            prev_amp = a_k

        # Minimum baseline floor + small solar-activity noise
        sim_ssn[s] = np.clip(curve + rng.normal(0.0, 3.0, size=n_steps), 2.0, 320.0)

    # Quantiles across Monte Carlo ensemble
    q05, q25, q50, q75, q95 = np.percentile(sim_ssn, [5, 25, 50, 75, 95], axis=0)
    m_med, x_med = _ssn_to_rates(q50, cal)
    m_lo, x_lo = _ssn_to_rates(q05, cal)
    m_hi, x_hi = _ssn_to_rates(q95, cal)

    # Cumulative expected flare totals over 10-year and 50-year windows (trapezoidal integration)
    def _window_summary(yrs: int) -> dict:
        mask = f_years <= start_year + yrs + 1e-6
        dt = np.diff(f_years[mask])
        sim_sub = sim_ssn[:, mask]
        m_sim, x_sim = _ssn_to_rates(sim_sub, cal)
        m_tot = np.sum(0.5 * (m_sim[:, :-1] + m_sim[:, 1:]) * dt, axis=1)
        x_tot = np.sum(0.5 * (x_sim[:, :-1] + x_sim[:, 1:]) * dt, axis=1)
        return {
            "horizon_years": yrs,
            "start_year": int(np.floor(start_year)),
            "end_year": int(np.floor(start_year)) + yrs,
            "expected_mplus_median": int(round(float(np.median(m_tot)))),
            "expected_mplus_ci90": [int(round(float(np.percentile(m_tot, 5)))), int(round(float(np.percentile(m_tot, 95))))],
            "expected_xplus_median": int(round(float(np.median(x_tot)))),
            "expected_xplus_ci90": [int(round(float(np.percentile(x_tot, 5)))), int(round(float(np.percentile(x_tot, 95))))],
            "peak_ssn_median": round(float(np.max(q50[mask])), 1),
        }

    # Per-cycle peak summary
    cycles_summary = []
    for cyc_num in [26, 27, 28, 29]:
        recs = cycle_peaks_record[cyc_num]
        yrs_c = [r[0] for r in recs]
        amps_c = [r[1] for r in recs]
        pk_ssn = float(np.median(amps_c))
        m_pk, x_pk = _ssn_to_rates(np.array([pk_ssn]), cal)
        cycles_summary.append({
            "cycle": cyc_num,
            "peak_year_median": round(float(np.median(yrs_c)), 1),
            "peak_year_ci90": [round(float(np.percentile(yrs_c, 5)), 1), round(float(np.percentile(yrs_c, 95)), 1)],
            "peak_ssn_median": round(pk_ssn, 1),
            "peak_ssn_ci90": [round(float(np.percentile(amps_c, 5)), 1), round(float(np.percentile(amps_c, 95)), 1)],
            "peak_mplus_per_yr": int(round(float(m_pk[0]))),
            "peak_xplus_per_yr": int(round(float(x_pk[0]))),
        })

    # Recent observed Cycle 25 history (quarterly 2020 -> last_obs_t) for seamless chart continuity
    obs_recent = obs[obs["time"] >= "2020-01-01"].iloc[::3]

    report = {
        "method": "Hathaway asymmetric solar-cycle Monte Carlo (500 sims) + Gleissberg modulation, anchored on NOAA/SILSO 1749-2026 & Cycle 25 predictions",
        "scientific_boundary": "Individual flares are predictable minutes to ~72 hours ahead. 10-50 year horizons forecast statistical flare-rate envelopes across solar cycles (space climate), with uncertainty bands widening across future cycles.",
        "last_observed_month": str(last_obs_t.date()),
        "n_simulations": n_sims,
        "flare_rate_calibration": cal,
        "summary_10yr": _window_summary(10),
        "summary_50yr": _window_summary(50),
        "cycles": cycles_summary,
        "observed_recent": {
            "t": [t.strftime("%Y-%m-%d") for t in obs_recent["time"]],
            "ssn": [round(float(v), 1) for v in obs_recent["ssn_smooth"]],
        },
        "forecast": {
            "t": f_dates,
            "ssn_p05": [round(float(v), 1) for v in q05],
            "ssn_p25": [round(float(v), 1) for v in q25],
            "ssn_p50": [round(float(v), 1) for v in q50],
            "ssn_p75": [round(float(v), 1) for v in q75],
            "ssn_p95": [round(float(v), 1) for v in q95],
            "mplus_yr_p50": [round(float(v), 1) for v in m_med],
            "mplus_yr_p05": [round(float(v), 1) for v in m_lo],
            "mplus_yr_p95": [round(float(v), 1) for v in m_hi],
            "xplus_yr_p50": [round(float(v), 1) for v in x_med],
        },
    }

    txt = json.dumps(report, indent=2)
    (cfg.paths["forecasting"] / "solar_climate_forecast.json").write_text(txt, encoding="utf-8")
    eval_dir = cfg.paths["outputs"].parent / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "solar_climate_forecast.json").write_text(txt, encoding="utf-8")

    if verbose:
        s10, s50 = report["summary_10yr"], report["summary_50yr"]
        print(f"=== SOLAR CLIMATE FORECAST (anchored {report['last_observed_month']}, {n_sims} sims) ===")
        print(f"  10-Year ({s10['start_year']}-{s10['end_year']}): ~{s10['expected_mplus_median']:,} M+ flares (90% CI {s10['expected_mplus_ci90']}), ~{s10['expected_xplus_median']} X+ flares")
        print(f"  50-Year ({s50['start_year']}-{s50['end_year']}): ~{s50['expected_mplus_median']:,} M+ flares (90% CI {s50['expected_mplus_ci90']}), ~{s50['expected_xplus_median']} X+ flares")
        for c in cycles_summary:
            print(f"  Cycle {c['cycle']} peak: ~{c['peak_year_median']} (90% CI {c['peak_year_ci90']}), SSN {c['peak_ssn_median']} ({c['peak_mplus_per_yr']} M+/yr, {c['peak_xplus_per_yr']} X+/yr)")
    return report


if __name__ == "__main__":
    run()
