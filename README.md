# TEJAS — Aditya-L1 Solar Flare Nowcasting & Forecasting

Automated **detection, classification, fusion, and forecasting** of solar flares
from Aditya-L1's two X-ray payloads — **SoLEXS** (soft X-ray) and **HEL1OS**
(hard X-ray) — cross-validated against **GOES** ground truth, with a live
offline-capable browser **command-center** that replays nowcast and forecast alerts.

> **ISRO problem statement:** *"Forecasting and/or Nowcasting of Solar Flares
> using combined Soft and Hard X-ray data from Aditya-L1."*

---

## Headline results

Trained and evaluated on **739 observing days (~28 months) of Aditya-L1 data**
(SoLEXS `2024-02-01 → 2026-06-15`, HEL1OS `2024-07-01 → 2026-06-16`) with
**strictly causal signal processing**, **chronological out-of-sample calibration**,
and **14-day purged chronological forecast splits** (half a solar rotation gap
between train, validation, and test).

| Capability | Verified Result | Source |
|---|---|---|
| Soft + hard master catalogue | **14,364 events** (`10,093` SoLEXS + `9,384` HEL1OS; **5,113** 1-to-1 dual-confirmed, `0` duplicate matches) | `outputs/fusion/fusion_report.json` |
| Dual confirmation (mutual coverage, `n=6,977`) | **73.3% overall** · **95.8% M-class** (`598/624`) · **96.8% X-class** (`30/31`) | `outputs/fusion/fusion_report.json` |
| SoLEXS flares by class | **424 B**, **8,553 C**, **1,043 M**, **73 X** (`10,093` total; DONKI recovery **70.6%**, X **70/83**) | `outputs/catalogs/validation.json` |
| GOES letter-class agreement (**out-of-sample**) | **94.5%** OOS (`n=2,490`, broken power-law `r=0.9899`; in-sample `97.4%`) · **X recall 100.0% (`15/15`)**, M **95.6%**, C **97.2%**, B **73.6%** | `outputs/catalogs/validation.json` |
| **Neupert precursor** (unfiltered, `±20 min`) | **87.1% positive** (`1,042+/151−/3` of `1,196`), **median lead +140.0 s** (IQR `60–310 s`, Wilcoxon $p = 6.59 \times 10^{-70}$) | `outputs/fusion/fusion_report.json` |
| **QPP analysis** (AFINO red-noise + bg veto) | **8 / 6,350 flares (0.13%)** post-veto (`19` raw, `11` quiet-background artifact vetoed); median **36.1 s**, `0.0%` boundary pile-up | `eval/qpp_report.json` |
| **M+ onset models** (30-min, 14-day purged) | **L2-Logistic:** **ROC-AUC 0.847**, **PR-AUC 0.2124** (2.0× persistence), **TSS 0.558**, **BSS +0.0529** · **Multimodal 4-ch CausalTCN (`aux_dim=14`):** **ROC-AUC 0.828**, **PR-AUC 0.1896**, **Brier 0.00998**, **BSS +0.0657** (#1 calibration) · **Simplex Ensemble:** **ROC-AUC 0.839**, **PR-AUC 0.2036**, **TSS 0.519**, **BSS +0.0622** | `eval/ensemble_metrics.json`, `outputs/forecasting/model_comparison.json` |
| Warning lead time (M+, 30-min) | **25.5 min** overall median · **19.8 min** fresh-onset median (`56.1%` already active at window entry; event recall **74.0%**, `57/77`) | `eval/ensemble_metrics.json` |
| **Monotonic multi-class** (`C+/M+/X+`, 30-min) | **0 / 202,918 (0.00%)** monotonicity violations · AUC / BSS: `C+` **0.742 / +0.1164**, `M+` **0.818 / +0.0532**, `X+` **0.694 / +0.0053** | `eval/multiclass_metrics.json` |
| **SHARP multi-horizon ablation** (`log1p` L2) | Positive BSS gain at **all 4 horizons**: `30m` `+0.0024`, **`6h` `+0.0246`** (`AUC 0.767→0.775`, `PR 0.3079→0.3299`, `BSS 0.1077→0.1323`), **`12h` `+0.0221`** (`PR 0.4105→0.4221`, `BSS 0.1282→0.1503`), `24h` `+0.0143` | `eval/sharp_ablation.json` |
| **Real-time Live Now & attribution** | Live NOAA SWPC 1-min GOES X-rays, 7-day flares & Active Regions through TEJAS's trained Platt-calibrated L2-Logistic with exact top-3 linear log-odds drivers (`/api/live`, `python main.py live`) | `tejas/live.py` |
| **10–50 yr Space Climate forecast** | 500-sim Hathaway + Gleissberg Monte Carlo anchored on 277 yrs NOAA/SILSO SSN (`1749–2026`): **10-yr ~3,229 M+ / ~196 X+** · **50-yr ~13,454 M+ / ~805 X+** (Cycles 26–29) | `eval/solar_climate_forecast.json` |

> **Honesty first.** Every forecast model predicts **flare onset (`start_time`)**
> from **quiescent samples only** (in-flare intervals excluded), separated by a
> **14-day purge gap** so no active region straddles a split boundary. All models
> (including climatology and persistence baselines) share identical Platt
> calibration on `val_meta` and threshold selection on `val_thr`. See
> [The science](#the-science--why-soft--hard) for full model comparisons and
> physical limitations.

---

## Forecast benchmark & ablation summary

### 1. Head-to-head M+ onset models (30-min horizon, identical 14-day purged test set, `n = 148,566`)

Source: `outputs/forecasting/model_comparison.json` & `eval/ensemble_metrics.json` (`2026-01-18 → 2026-06-16`, climatology Brier `0.01068`).

| Model | ROC-AUC | PR-AUC | TSS | Brier | BSS | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Logistic regression (L2 + Platt)** | **0.847** | **0.2124** | **0.558** | 0.01012 | +0.0529 | #1 ROC-AUC, PR-AUC (**2.0× persistence**), TSS |
| Random forest (Platt) | 0.842 | 0.1664 | 0.552 | 0.01028 | +0.0379 | Strong nonlinear tabular baseline |
| **Simplex Ensemble (Multimodal TCN + LR)** | 0.839 | 0.2036 | 0.519 | 0.01002 | +0.0622 | NLL simplex weights: `tcn=0.638, lr=0.362, lgbm=0.0` |
| Regularized LightGBM (Platt) | 0.836 | 0.1390 | 0.507 | 0.01029 | +0.0364 | NaN-native HEL1OS + availability mask |
| **Multimodal 4-ch CausalTCN (`aux_dim=14`)** | 0.828 | 0.1896 | 0.499 | **0.00998** | **+0.0657** | **#1 Brier & BSS** (jumped from `0.803 / +0.0558` waveform-only) |
| Persistence (`log_counts + mins_since_flare`) | 0.827 | 0.1061 | 0.507 | 0.01025 | +0.0404 | Simple operational reference |
| Climatology (train base rate) | 0.500 | 0.0108 | 0.000 | 0.01182 | -0.1064 | Naive no-skill reference |

*Why multimodal conditioning worked:* fusing the 14 strictly causal flare-history
and multi-scale features (`log_counts`, `log_mean_60/360`, `accel_15`,
`flares_c/m_6h/24h`, `max_log_flux_24h`, etc.) into the `CausalTCN` readout head
lifted its ROC-AUC by **+0.025** (`0.803 → 0.828`), PR-AUC by **+0.0451**
(`0.1445 → 0.1896`), TSS by **+0.102** (`0.397 → 0.499`), and BSS by **+0.0099**
(`+0.0558 → +0.0657`, #1 overall). The convex NLL simplex optimizer on `val_meta`
automatically zeroed `lgbm` (`0.0`) and blended `tcn=0.638, logistic=0.362`.

### 2. Monotonic ordinal multi-class (`C+`, `M+`, `X+`, 30-min, `n_test = 202,918`)

Source: `eval/multiclass_metrics.json` & `eval/test_predictions.parquet` (`2025-12-08 → 2026-06-16`). Exact 3-point PAV $L_2$ projection enforces $P(C+) \ge P(M+) \ge P(X+)$ at every timestamp (`0 / 202,918` violations; `136` raw violations corrected).

| Class | ROC-AUC | PR-AUC | Brier | Brier clim | BSS | Event recall | Fresh-onset lead |
|---|---:|---:|---:|---:|---:|---:|---:|
| **C+** (low) | 0.742 | 0.3952 | 0.13918 | 0.15752 | **+0.1164** | 76.0% | 17.0 min |
| **M+** (medium) | 0.818 | 0.1798 | 0.01036 | 0.01094 | **+0.0532** | 70.4% | 15.0 min |
| **X+** (high) | 0.694 | 0.0124 | 0.00094 | 0.00095 | **+0.0053** | 62.5% | 16.4 min |

### 3. Multi-horizon SDO/HMI SHARP magnetogram ablation (`eval/sharp_ablation.json`)

Photospheric magnetic complexity (`TOTUSJH` 6 h prior to M+ onset) is **1.84×**
the quiet-Sun median (`5,118.5` vs `2,785.1`; `81.1%` above quiet baseline across
`790` flares). L2-regularized Logistic ablation with `log1p`-scaled SHARP across
four horizons (`30m`, `6h`, `12h`, `24h`) yields **positive BSS gain at every horizon**:

| Horizon | X-ray AUC | +SHARP AUC | X-ray PR-AUC | +SHARP PR-AUC | X-ray BSS | +SHARP BSS | $\Delta$BSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **30m** | 0.816 | 0.816 | 0.1764 | 0.1836 | +0.0739 | +0.0763 | **+0.0024** |
| **6h** | 0.767 | **0.775** | 0.3079 | **0.3299** | +0.1077 | **+0.1323** | **+0.0246** |
| **12h** | 0.745 | 0.742 | 0.4105 | **0.4221** | +0.1282 | **+0.1503** | **+0.0221** |
| **24h** | 0.717 | 0.705 | 0.4759 | 0.4740 | +0.1035 | **+0.1178** | **+0.0143** |

The **6h** and **12h** X-ray+SHARP probability tracks are persisted in
`outputs/forecasting/sharp_horizon_timeline.parquet` and surfaced directly in the
dashboard's two-horizon timeline switcher (`30m X-ray | 6h +SHARP | 12h +SHARP`).

### 4. Real-time `Live Now` mode, per-alert attribution & 10–50 year space climate

- **Live Now (`python main.py live` / `/api/live`):** fetches live NOAA SWPC 1-min
  GOES X-rays, 7-day flare events, and visible-disk Active Regions, maps flux
  through TEJAS's broken power-law calibration, computes the exact causal
  feature vector, and runs the trained Platt-calibrated L2-Logistic model live.
- **Per-alert feature attribution (exact linear Shapley / log-odds):** every live
  and replay alert reports the top 3 signed log-odds drivers ($\phi_j = w_j \cdot z_j$,
  e.g., `1h mean flux +0.49`, `Recent C+ flare +0.19`, `M+ flares (24h)`), zero
  extra dependencies.
- **10–50 Year Space Climate Forecast (`python main.py climate`):** 500-simulation
  Hathaway + Gleissberg Monte Carlo anchored on 277 years of NOAA/SILSO sunspot
  records (`1749–2026`) and Cycle 25 predictions (`eval/solar_climate_forecast.json`):
  - **2026–2036 (10 yr):** `~3,229` M+ flares (90% CI `2,280–4,207`) · `~196` X+ (`132–264`)
  - **2026–2076 (50 yr):** `~13,454` M+ flares (90% CI `9,860–17,352`) · `~805` X+ (`567–1,072`)
  - **Solar Cycle peaks:** SC26 `~2034.3` (SSN `182.1`), SC27 `~2045.3` (`178.8`), SC28 `~2056.3` (`157.5`), SC29 `~2067.3` (`132.2`).

---

## Technical stack

| Layer | Technology | Role |
| --- | --- | --- |
| Language and packaging | Python 3.11+, `pyproject.toml`, `venv`, YAML configuration | Reproducible analysis, packaging, lint/test config |
| Scientific data | NumPy, pandas, SciPy, Astropy, netCDF4, PyArrow | FITS/netCDF ingestion, causal signal processing, Parquet outputs |
| Machine learning | scikit-learn, LightGBM, PyTorch, joblib | Baselines, Platt calibration, gradient boosting, 4-ch causal TCN |
| Data access | requests, NOAA NCEI, NASA DONKI, ISSDC PRADAN, drms | GOES reference data, flare/AR lists, SDO/HMI SHARP |
| Verification & CI | pytest, ruff, Node.js `--check`, GitHub Actions | 29 automated causality/physics/ML/UI tests + eval parity |
| Visualisation | HTML/CSS/JavaScript, ECharts, Three.js (vendored), Streamlit/Plotly | Offline browser command center and analytical dashboard |

## Key features

- **Strictly causal X-ray flare detection:** trailing boxcar smoothing (`center=False`), causal expanding-quantile background warm-up (`background_quantile: 0.10` with analytical Poisson quantile bias correction), exact exposure-scaled Poisson S/N, and per-segment hysteresis with real elapsed gap/duration arithmetic.
- **Out-of-sample nonlinear GOES calibration:** monotone broken power-law capturing SoLEXS SDD2 high-flux compression (`100%` OOS X-class recall vs `60%` linear OOS) with full per-class confusion matrix.
- **1-to-1 soft–hard fusion & unfiltered Neupert statistics:** greedy closest-pair exclusive matching with class-adaptive windows (`600/1200/1800 s`), mutual-coverage dual-confirmation rates, and symmetric `±20 min` unfiltered Neupert leads with sign & Wilcoxon p-values.
- **Red-noise-aware QPP analysis:** AFINO-style Whittle PSD model comparison ($\Delta\text{BIC} \ge 10$, Vaughan red-noise $p < 0.01$) plus quiet-background persistence veto eliminating instrumental/sampling artifacts.
- **Leakage-free onset forecasting:** timestamp-aware backward `merge_asof` diffs (no cross-gap slopes), NaN-native HEL1OS missingness + availability mask, `log1p` 4-channel CausalTCN (no `-12` cliffs, 1:1 timestamp alignment), 14-day purged splits, Platt calibration, BSS, block-bootstrap 95% CIs, and monotonic PAV multi-class probabilities.
- **Offline-first interactive command center:** live ECharts light curves, Three.js 3D solar view with real Stonyhurst flare coordinates & Carrington rotation, DONKI active-region attribution, calibrated risk tiers, and honest replay-audit labels.

## Project presentation guide

For a five-minute technical presentation, use this sequence:

1. **Problem:** short-horizon nowcasting and forecasting of solar flares from Aditya-L1 X-ray instruments.
2. **Data and physics:** SoLEXS observes soft X-rays; HEL1OS observes hard X-rays; GOES provides the standard class reference.
3. **Implementation:** load FITS/processed time series, detect events causally, calibrate nonlinearly out-of-sample, fuse 1-to-1 with unfiltered Neupert verification, run red-noise QPP analysis, and train 14-day purged onset forecasters.
4. **Outcome:** point to the generated catalogue, out-of-sample calibration, honest baseline & PR-AUC/BSS comparison, monotonic C+/M+/X+ probabilities, and offline dashboard replay.
5. **Honest limitation:** X-rays are close to radiative onset and persistence alone achieves strong ROC-AUC; active-region-resolved magnetic (SHARP) and near-UV (SUIT) imaging are the natural next step for longer warning horizons.

For detailed preparation, read the [interview guide](docs/INTERVIEW_GUIDE.md), [domain and ML mastery guide](docs/DOMAIN_AND_ML_MASTERY.md), [architecture map](docs/ARCHITECTURE_AND_CODEMAP.md), and [revision cheat sheet](docs/INTERVIEW_CHEATSHEET.md).

> **Results provenance:** the generated reports under `outputs/` and `eval/` are the single source of truth for the current checkout. When presenting a metric, name the exact report file, target class, forecast horizon, and chronological split rather than mixing values from older notes.

---

## How each problem-statement requirement is met

| Requirement | Where |
|---|---|
| Read SoLEXS & HEL1OS time-series | [`tejas/solexs.py`](tejas/solexs.py), [`tejas/hel1os.py`](tejas/hel1os.py) |
| Detect flares independently in soft **and** hard X-rays | [`tejas/detection.py`](tejas/detection.py) (strictly causal, channel-agnostic) |
| Combine into a **master catalogue** | [`tejas/fusion.py`](tejas/fusion.py) → `outputs/fusion/master_catalog.csv` |
| Detect **low- and high-class** flares | A–X via out-of-sample nonlinear GOES calibration ([`tejas/calibrate.py`](tejas/calibrate.py)) |
| Fine temporal structure (QPPs) | [`tejas/qpp.py`](tejas/qpp.py) — AFINO Whittle red-noise + background veto |
| Forecast probability of a flare in the next N minutes | [`tejas/ensemble.py`](tejas/ensemble.py), [`tejas/multiclass.py`](tejas/multiclass.py), [`tejas/forecast.py`](tejas/forecast.py) |
| **High TPR / low False-Alarm Rate** | event-based FA/day + two val-selected operating points ([`tejas/ensemble.py`](tejas/ensemble.py)) |
| **Lead time** of predictions | overall & fresh-onset lead-time distributions + skill vs. horizon |
| Interface with light curves + visual alerts | [`app/web/`](app/web/) — offline command center with live replay |

---

## Architecture

A clean dependency DAG (no cycles); `config` is the shared leaf.

```
                 ┌────────────┐
                 │  config.py │   (config.yaml: paths + all parameters)
                 └─────┬──────┘
        ┌──────────────┼───────────────┐
   solexs.py        hel1os.py        goes.py          ← data loaders
   (soft 1 s)    (hard, 5 bands)   (GOES + DONKI)
        └──────┬───────┴────────┬───────┘
            detection.py    calibrate.py              ← detection + OOS calibration
         (causal bg +      (broken power-law
          Poisson S/N)      counts→flux→class)
                 │               │
      fusion.py / qpp.py     forecast.py              ← science layer
     (1-to-1 Neupert +      (causal gap-aware
      AFINO red-noise QPP)   features, purged CV)
                 └───────┬───────┘
         ensemble.py / multiclass.py / sharp.py       ← 4-ch TCN + LGBM, PAV, SHARP
                         │
                    pipeline.py / webexport.py        ← orchestration + UI export
                         │
                    app/web/  (offline command center)
```

`main.py run` → soft nowcast (+GOES) → hard detect + Neupert fusion → forecasting →
export `app/web/data/data.js`. `main.py ensemble` trains the 4-ch CausalTCN + LightGBM ensemble.

```
tejas/
  config.py       config loader (resolves paths, merges config.local.yaml)
  solexs.py       SoLEXS soft X-ray loader (multi-day, version dedup, QA)
  hel1os.py       HEL1OS hard X-ray loader (5 energy bands, active-detector norm)
  goes.py         GOES flux + DONKI flare/AR list; flux↔class
  detection.py    strictly causal sliding-quantile + exact Poisson detector
  calibrate.py    nonlinear broken power-law SoLEXS↔GOES calibration + OOS validation
  fusion.py       1-to-1 hard/soft matching, mutual coverage, unfiltered Neupert stats
  qpp.py          AFINO Whittle red-noise PSD QPP detector + background-artifact veto
  forecast.py     gap-aware causal features, 14-day purged splits, fresh-onset lead times
  models.py       model factory, Platt calibration, BSS, block-bootstrap 95% CIs
  tcn.py          4-ch causal residual TCN (dilations 1,2,4,8,16,32; 1:1 aligned)
  pretrain.py     log1p + availability-mask channel builder / GOES pretraining
  ensemble.py     4-ch CausalTCN + LightGBM Platt-calibrated 50/50 ensemble
  multiclass.py   monotonic ordinal C+/M+/X+ onset forecaster (exact PAV projection)
  sharp.py        multi-horizon (30m/6h/12h/24h) SDO/HMI SHARP magnetogram ablation
  live.py         live NOAA SWPC GOES + AR telemetry + TEJAS inference + attribution
  climate.py      10–50 year Hathaway + Gleissberg Monte Carlo space climate forecast
  compare.py      7-model head-to-head benchmark on identical 14-day purged test set
  pipeline.py     soft nowcasting orchestration (with processed-parquet fallback)
  webexport.py    builds compact, verified app/web/data/data.js payload
tests/            29-test pytest suite covering causality, physics, QPP, ML & UI invariants
app/web/          offline browser command center (ECharts + vendored Three.js)
tools/            evaluate.py, serve_demo.mjs, fetch_sharp.py, clean_hel1os.py
main.py           CLI: run | ensemble | multiclass | qpp | sharp | forecast | compare | live | climate | evaluate | web
```

---

## Setup, verification & run

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows  (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt pytest ruff

pytest -v                       # run full 22-test causality, physics, QPP, ML & UI suite
ruff check tejas tools tests    # static lint check
python tools/evaluate.py        # independently recompute held-out test metrics & monotonicity
```

Run the pipeline or launch the dashboard:

```bash
python main.py run              # nowcast + fusion + forecast + dashboard export
python main.py ensemble         # train multimodal 4-ch CausalTCN + LGBM + LR ensemble
python main.py live             # fetch live NOAA SWPC telemetry + TEJAS M+ forecast + top drivers
python main.py climate          # run 10–50 year Hathaway + Gleissberg Monte Carlo climate forecast
python main.py web              # serve the live command center (http://localhost:8531)
```

### Presentation demo without Python or raw data

The repository includes a pre-exported dashboard payload (`app/web/data/data.js`)
and vendored Three.js / ECharts assets for a fully offline interview demo. If
Node.js is available, run from the repository root:

```powershell
node tools/serve_demo.mjs
```

Open `http://127.0.0.1:8531/`. This replays the saved TEJAS pipeline outputs and
does not retrain models or require the multi-GB Aditya-L1 archive. See
[the live demo setup guide](docs/LIVE_DEMO_SETUP.md) for fallback ports, the full
pipeline path, and a pre-meeting checklist.

### Data

Download SoLEXS (Level-1/2) and HEL1OS (Level-1) from the ISRO **ISSDC PRADAN**
portal and place them under:

- `data/raw/solexs/` — the `AL1_SLX_L1_*` folders (`SDD2/*.lc.gz`)
- `data/raw/hel1os/` — the `HLS_*` packages (`cdte/lightcurve_cdte*.fits`)

GOES reference data is fetched automatically from NOAA NCEI / NASA DONKI. When
raw FITS folders are absent, `pipeline.py`, `fusion.py`, `qpp.py`, and the
forecasting modules seamlessly operate on the full 2-year 10-second processed
light curves in `outputs/processed/`.

The HEL1OS download is large; `tools/clean_hel1os.py` strips each package down to
just the light curves TEJAS uses (≈ 5 % of the archive).

> **Storing data elsewhere?** Create a git-ignored `config.local.yaml` to override
> paths without touching the committed config:
> ```yaml
> paths:
>   raw_solexs: D:/AdityaL1/Solex
>   raw_hel1os: D:/AdityaL1/Helios
> ```

---

## The science — why soft + hard

**The Neupert effect.** Nonthermal hard X-rays (HEL1OS, impulsive phase) track the
*time-derivative* of the soft X-ray flux (SoLEXS, gradual phase) and peak first.
Across all `1,196` flares with detected 20–60 keV peaks in a symmetric `±20 min`
window (unfiltered — retaining both positive and negative leads), hard X-rays
lead soft X-rays in **87.1%** of events with a median lead of **+140.0 s**
(IQR `60–310 s`, Wilcoxon $p = 6.59 \times 10^{-70}$). Under mutual instrument
coverage, HEL1OS confirms **95.8%** of M-class and **96.8%** of X-class flares.

**Leakage-free onset forecasting.** Samples taken while a flare is already in
progress are *excluded* as prediction points (the TCN still sees them as causal
input history), targets are **flare onsets (`start_time`)**, lag features are
timestamp-aware (yielding `NaN` across observing gaps rather than cross-gap
slopes), and chronological splits enforce a **14-day purge gap** (half a solar
rotation) so no active region straddles train/val/test boundaries.

**The ensemble & baselines.** A convex NLL simplex blend of a **multimodal 4-channel
causal residual TCN** (`log1p(soft)`, `log1p(hard)`, masked hardness, binary
`hel1os_available` + 14 causal flare-history features) and **L2-Logistic**
(weights `tcn=0.638, logistic=0.362, lgbm=0.0`) achieves **ROC-AUC 0.839**,
**PR-AUC 0.2036**, **Brier 0.01002**, and **BSS +0.0622** on the untouched
14-day-purged test set (`n = 148,566`). Standalone **L2-Logistic** leads ranking
(`0.847` ROC-AUC, `0.2124` PR-AUC — **2.0× persistence `0.1061`**, `0.558` TSS),
while the **multimodal CausalTCN** leads probability calibration (`0.00998` Brier,
**`+0.0657` BSS**). Overall median lead time is **25.5 min** (`fresh_onset_lead_min = 19.8 min`,
with `56.1%` already active at window entry).

**Honest limitations → next steps.**
1. *Radiative vs. magnetic precursors:* Once temporal leakage is removed, X-ray
   precursors sit close to radiative onset; persistence alone captures broad active-Sun
   regimes well. Log-scaled disk-max SHARP magnetograms deliver positive BSS gain
   across every horizon (`6h +0.0246`, `12h +0.0221`), pointing to **per-active-region
   magnetogram + Aditya-L1 SUIT near-UV imaging** as the next step for multi-hour lead times.
2. *HEL1OS QPP background modulation:* AFINO red-noise PSD testing eliminated the
   classical white-noise `duration/3` pile-up (`64.4% → 0.0%`) and uncovered a
   quiet-background ~32–42 s modulation in HEL1OS (vetoing 11 of 19 raw candidates,
   leaving 8/6,350 post-veto candidates). Full-cadence L1 detector-level checks
   are recommended before claiming astrophysical QPP populations.

---

## Benchmark the models — no data download needed

The raw Aditya-L1 archive is multi-GB and can't be redistributed, so the repo ships
the **trained models** and a **held-out test bundle** (predictions + ground truth)
so anyone can independently verify every test metric and monotonicity guarantee:

```bash
git lfs install          # models + eval bundle are stored via Git LFS
pip install -r requirements.txt pytest ruff
python main.py evaluate
pytest -v
```

> The trained models and `eval/` bundle are tracked with **Git LFS** — install it
> (`git lfs install`) before cloning, or run `git lfs pull` after, to fetch the real
> files instead of pointer stubs.

`python main.py evaluate` (or `python tools/evaluate.py`) independently recomputes
ROC-AUC, PR-AUC, Brier, Brier climatology, BSS, and monotonicity (`0 / 202,918`
violations) directly from `eval/test_predictions.parquet` and verifies exact
agreement with `eval/multiclass_metrics.json` and `eval/ensemble_metrics.json`.
What's committed:

- `outputs/models/ensemble.joblib`, `ensemble_tcn.pt` — trained 4-ch CausalTCN + LightGBM ensemble
- `eval/test_predictions.parquet` — held-out purged test predictions + onset labels (`2025-12-08 → 2026-06-16`)
- `eval/*.json` — verified metrics (`multiclass_metrics.json`, `ensemble_metrics.json`, `sharp_ablation.json`, `qpp_report.json`)

## For collaborators — full reproduction

To retrain or extend from raw FITS:

1. Download SoLEXS (L1/2) + HEL1OS (L1) from **ISSDC PRADAN** into `data/raw/solexs` and
   `data/raw/hel1os` — or point elsewhere via a git-ignored `config.local.yaml`.
2. `python main.py run` (nowcast → fusion → forecast → dashboard export)
3. `python main.py ensemble` · `multiclass` · `qpp` · `sharp` · `compare` (optional: `fetch_sharp.py` first)
4. `python main.py evaluate` and `pytest -v`
5. `python main.py web` (or `node tools/serve_demo.mjs`) to serve the dashboard.

---

## License

MIT — see [LICENSE](LICENSE). Built for the ISRO Aditya-L1 hackathon.
