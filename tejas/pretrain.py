"""Transfer-learning & sequence-channel support for the temporal CNN.

Maps soft + hard X-ray light curves onto 4 smooth, gap-safe channels:
    ch0 = log1p(clip(soft, 0))
    ch1 = log1p(clip(hard, 0))       (0 when HEL1OS is unavailable)
    ch2 = ch1 - ch0                  (smooth log-hardness proxy; 0 when unavailable)
    ch3 = hel1os_available           (binary 1.0 where HEL1OS observed, 0.0 otherwise)

Using ``log1p`` + an explicit binary availability mask eliminates the 15-decade
``-12`` log-cliff artifact that ``log10(clip(hard, 1e-12))`` injected whenever
hard X-ray counts were zero or missing.
"""

from __future__ import annotations

import concurrent.futures as cf

import numpy as np
import pandas as pd

from .config import Config, load_config
from .goes import _EPOCH, _NCEI_BASE, _get, _month_index


def download_pretrain_goes(years: list[int], cfg: Config | None = None,
                           workers: int = 8, verbose: bool = True) -> int:
    """Download GOES-16/18 1-min flux for whole years into a pretrain cache."""
    cfg = cfg or load_config()
    sat = cfg.goes["satellite"]
    cache = cfg.paths["external"] / "goes_pretrain"
    cache.mkdir(parents=True, exist_ok=True)

    jobs = []
    for year in years:
        for month in range(1, 13):
            try:
                index = _month_index(sat, year, month)
            except Exception:
                continue
            for date, fname in index.items():
                dest = cache / f"g{sat}_{date}.nc"
                if dest.exists() and dest.stat().st_size > 0:
                    continue
                url = f"{_NCEI_BASE.format(sat=sat)}/{year:04d}/{month:02d}/{fname}"
                jobs.append((url, dest))
            if verbose:
                print(f"  indexed {year}-{month:02d} ({len(jobs)} queued)")

    def fetch(job):
        url, dest = job
        try:
            dest.write_bytes(_get(url, timeout=120).content)
            return True
        except Exception:
            return False

    ok = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, good in enumerate(ex.map(fetch, jobs), 1):
            ok += int(good)
            if verbose and i % 50 == 0:
                print(f"  downloaded {i}/{len(jobs)} ({ok} ok)")
    if verbose:
        n = len(list(cache.glob(f"g{sat}_*.nc")))
        print(f"GOES pretrain cache: {n} daily files in {cache}")
    return ok


def load_pretrain_goes(cfg: Config | None = None) -> pd.DataFrame:
    """Load the cached pretrain GOES years into [time, soft, hard]."""
    import netCDF4 as nc

    cfg = cfg or load_config()
    sat = cfg.goes["satellite"]
    cache = cfg.paths["external"] / "goes_pretrain"
    files = sorted(cache.glob(f"g{sat}_*.nc"))
    frames = []
    for f in files:
        ds = nc.Dataset(f)
        t = np.array(ds.variables["time"][:], dtype="float64")
        xb = np.array(ds.variables["xrsb_flux"][:], dtype="float64")
        xa = np.array(ds.variables["xrsa_flux"][:], dtype="float64")
        bf = np.array(ds.variables["xrsb_flag"][:], dtype="float64")
        ds.close()
        xb[bf != 0] = np.nan
        frames.append(pd.DataFrame({
            "time": _EPOCH + pd.to_timedelta(t, unit="s"),
            "soft": xb,
            "hard": xa,
        }))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["soft"])
    return out.drop_duplicates("time").sort_values("time").reset_index(drop=True)


# ----------------------------------------------------------------------
# 4-channel representation with zero -12 log cliff:
#   ch0 = log1p(clip(soft, 0))
#   ch1 = log1p(clip(hard, 0))       (0 when HEL1OS missing)
#   ch2 = ch1 - ch0                  (0 when HEL1OS missing)
#   ch3 = hel1os_available           (binary 0.0 / 1.0 mask)
# ----------------------------------------------------------------------
def to_channels(soft, hard, hel1os_available=None) -> np.ndarray:
    """Convert soft & hard X-ray series into 4 smooth TCN input channels (4, N)."""
    s_raw = np.asarray(soft, dtype="float64")
    h_raw = np.asarray(hard, dtype="float64")

    if hel1os_available is None:
        avail = np.isfinite(h_raw).astype("float64")
    else:
        avail_arr = np.asarray(hel1os_available, dtype="float64")
        avail = np.where(np.isfinite(avail_arr) & (avail_arr > 0.5), 1.0, 0.0)
        # If hard is NaN even where flag was set, mark unavailable
        avail = np.where(np.isfinite(h_raw), avail, 0.0)

    s_clean = np.where(np.isfinite(s_raw), np.clip(s_raw, 0.0, None), 0.0)
    h_clean = np.where((avail > 0.5) & np.isfinite(h_raw), np.clip(h_raw, 0.0, None), 0.0)

    s = np.log1p(s_clean)
    h = np.log1p(h_clean)
    hr = np.where(avail > 0.5, h - s, 0.0)
    return np.vstack([s, h, hr, avail])  # (4, N)


def standardize(ch: np.ndarray, stats=None):
    """Standardize continuous channels (0..2) using train-only stats; keep ch3 binary."""
    ch = np.asarray(ch, dtype="float64")
    if stats is None:
        mu = np.nanmean(ch, axis=1, keepdims=True)
        sd = np.nanstd(ch, axis=1, keepdims=True) + 1e-6
        if ch.shape[0] >= 4:
            # Keep binary availability mask unscaled in {0.0, 1.0}.
            mu[3, 0] = 0.0
            sd[3, 0] = 1.0
        stats = (mu, sd)
    mu, sd = stats
    mu = np.asarray(mu, dtype="float64").reshape(-1, 1)
    sd = np.asarray(sd, dtype="float64").reshape(-1, 1)
    out = (ch - mu) / sd
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out, (mu, sd)


def goes_flare_peaks(df: pd.DataFrame, mclass: float = 1e-5, sep_min: int = 10):
    """Local maxima of GOES soft flux above M1 — pretraining flare markers."""
    from scipy.signal import find_peaks

    y = df["soft"].to_numpy()
    idx, _ = find_peaks(np.log10(np.clip(y, 1e-12, None)),
                        height=np.log10(mclass), distance=sep_min)
    return df["time"].to_numpy()[idx]


def make_windows(times, ch, events, W: int = 120, H: int = 30, cadence_s: int = 60,
                 neg_per_pos: int = 3, seed: int = 42):
    """Strictly causal sliding windows (C, W) ending at timestamp i -> label in (t_i, t_i+H]."""
    rng = np.random.default_rng(seed)
    times = np.asarray(times)
    ev = np.sort(np.asarray(events))
    n = ch.shape[1]
    span = np.timedelta64((W - 1) * cadence_s, "s")
    horizon = np.timedelta64(H, "m")
    pos, neg = [], []
    for i in range(W - 1, n):
        if times[i] - times[i - (W - 1)] > span * 1.05:
            continue
        j = np.searchsorted(ev, times[i], side="right")
        y = 1 if (j < len(ev) and ev[j] <= times[i] + horizon) else 0
        (pos if y else neg).append(i)
    neg = (
        list(rng.choice(neg, size=min(len(neg), neg_per_pos * max(len(pos), 1)), replace=False))
        if neg
        else []
    )
    idxs = np.array(pos + neg, dtype=int)
    rng.shuffle(idxs)
    pos_set = set(pos)
    X = np.stack([ch[:, i - W + 1 : i + 1] for i in idxs]).astype("float32")
    y = np.array([1 if i in pos_set else 0 for i in idxs], dtype="float32")
    return X, y


if __name__ == "__main__":
    import sys

    yrs = [int(y) for y in sys.argv[1:]] or [2022, 2023]
    download_pretrain_goes(yrs)
