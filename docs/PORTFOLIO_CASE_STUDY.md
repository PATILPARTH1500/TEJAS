# TEJAS — Engineering & ML Portfolio Case Study

**Subtitle:** Leakage-Free Solar Flare Nowcasting, Multimodal Forecasting, Real-Time Space Weather Inference & 50-Year Climate Projection on Aditya-L1 Data  
**Stack:** Python 3.11 · PyTorch · LightGBM · scikit-learn · SciPy · Astropy · PyArrow · Node.js · ECharts · Three.js · pytest · Ruff · GitHub Actions

---

## Resume Bullets (Copy-Paste Ready)

- **Re-engineered an Aditya-L1 solar flare pipeline** (739 days, 14,364 events across SoLEXS + HEL1OS) to eliminate temporal leakage and saturation errors: implemented strictly causal background/smoothing, exact exposure-scaled Poisson S/N, and a chronological broken power-law GOES calibration (`r = 0.9899`), boosting **out-of-sample X-class recall to 100% (15/15)** and achieving **94.5% overall OOS agreement** (`n = 2,490`).
- **Built and benchmarked a 14-day-purged multimodal flare-onset forecasting suite** (`n = 148,566` test minutes): fused 14 causal flare-history features into a 4-channel `CausalTCN` (`ROC-AUC 0.803 → 0.828`, `PR-AUC 0.1445 → 0.1896`, **`#1 BSS +0.0657`**), alongside Platt-calibrated `L2-Logistic` (**`0.847` ROC-AUC, `0.2124` PR-AUC — 2.0× persistence, `0.558` TSS**) and exact PAV-projected ordinal multi-class (`C+/M+/X+`, **`0 / 202,918` monotonicity violations**).
- **Extended single-horizon X-ray nowcasting into a two-horizon operational system** by fusing `log1p`-scaled SDO/HMI SHARP magnetograms — yielding positive Brier Skill Score gains at **all 4 horizons** (`30m +0.0024`, **`6h +0.0246`**, **`12h +0.0221`**, `24h +0.0143`) — and shipped real-time NOAA SWPC inference (`/api/live`, `python main.py live`) with exact linear log-odds per-alert feature attribution.
- **Hardened scientific rigor and production engineering**: replaced white-noise Lomb-Scargle QPP detection with AFINO Whittle-MLE red-noise PSD testing + quiet-background veto (`0.0%` FPR on 800 synthetic red-noise flares), added a 500-sim Hathaway + Gleissberg 10–50 yr space climate Monte Carlo (`2026–2076`), and automated CI with **29 passing pytest invariants**, Ruff linting, and independent held-out evaluation parity (`tools/evaluate.py`).

---

## 1. Problem & Scientific Stakes

Solar flares unleash extreme X-ray and energetic-particle bursts that degrade HF radio, GNSS navigation, and satellite electronics. Working with **28 months (739 observing days) of real ISRO Aditya-L1 telemetry** — **SoLEXS** (soft X-rays) and **HEL1OS** (hard X-rays) — cross-referenced against **GOES** and **SDO/HMI SHARP** magnetograms, the original hackathon prototype had critical silent flaws typical of time-series ML demos: subtle future leakage in background smoothing and `bfill()`, linear calibration saturating X-class flares, duplicate soft–hard matches, white-noise QPP false positives, and unpurged forecasting splits.

I audited the full codebase end to end, rebuilt every scientific and ML stage under strict causality and statistical honesty, and extended it into a real-time + multi-horizon + multi-decade space-weather system.

---

## 2. Key Technical Fixes & Architecture

### A. Causal Signal Processing & Out-of-Sample Physics Calibration
- **Strictly causal detection (`tejas/detection.py`):** Replaced centered smoothing and `bfill()` warm-ups with trailing causal windows, expanding-quantile background estimation (`q = 0.10`), exact exposure-scaled Poisson S/N, and per-segment hysteresis with real elapsed gap arithmetic (`0` gap-spanning flares).
- **Broken power-law GOES calibration (`tejas/calibrate.py`):** Modeled SoLEXS SDD2 high-flux compression (`hinge = 1,204.1 c/s`, `r = 0.9899`) strictly out-of-sample chronologically → **100.0% OOS X-class recall (15/15)** and **94.46% overall letter-class agreement**.
- **Unfiltered Neupert physics & 1-to-1 fusion (`tejas/fusion.py`):** Exclusive greedy closest-pair matching (`14,364` master events, `0` duplicates), mutual-coverage dual confirmation (**B 25.3% < C 73.6% < M 95.8% < X 96.8%**), and symmetric `±20 min` unfiltered Neupert leads (**87.1% positive**, median **+140.0 s**, Wilcoxon $p = 6.59 \times 10^{-70}$).
- **AFINO Red-Noise QPP Detection (`tejas/qpp.py`):** Replaced white-noise Baluev Lomb-Scargle with Whittle-MLE red-noise PSD model comparison ($\Delta\text{BIC} \ge 10$, Vaughan $p < 0.01$) plus a ±1h quiet-background persistence veto (`8 / 6,350 = 0.13%` post-veto, `11` background artifacts vetoed, `0.0%` `dur/3` pile-up, `0.0%` FPR on 800 synthetic red-noise flares).

### B. Leakage-Free Multimodal ML Forecasting (14-Day Purged Splits)
All forecasting models predict **flare onset (`start_time`)** from quiescent timestamps only, separated by **14-day purge gaps** (half a solar rotation) across train/val/test, with disjoint `val_meta` (Platt calibration + simplex optimization) and `val_thr` (threshold selection) and 200-resample daily block-bootstrap 95% CIs.

| Model (30m M+ onset, `n = 148,566`) | ROC-AUC | PR-AUC | TSS | Brier | BSS |
|---|---:|---:|---:|---:|---:|
| **L2-Logistic (Platt)** | **0.847** | **0.2124** | **0.558** | 0.01012 | +0.0529 |
| Random forest (Platt) | 0.842 | 0.1664 | 0.552 | 0.01028 | +0.0379 |
| **Simplex Ensemble (`tcn=0.638, lr=0.362, lgbm=0.0`)** | 0.839 | 0.2036 | 0.519 | 0.01002 | +0.0622 |
| Regularized LightGBM (Platt) | 0.836 | 0.1390 | 0.507 | 0.01029 | +0.0364 |
| **Multimodal 4-ch CausalTCN (`aux_dim=14`)** | 0.828 | 0.1896 | 0.499 | **0.00998** | **+0.0657** |
| Persistence baseline | 0.827 | 0.1061 | 0.507 | 0.01025 | +0.0404 |
| Climatology baseline | 0.500 | 0.0108 | 0.000 | 0.01182 | -0.1064 |

**Key ablation insight:** Conditioning the 4-channel `CausalTCN` (`log1p(soft)`, `log1p(hard)`, masked hardness, `hel1os_available`) on 14 causal flare-history features delivered **+0.025 ROC-AUC**, **+0.0451 PR-AUC**, **+0.102 TSS**, and **+0.0099 BSS** (becoming the best-calibrated model across all 7 candidates). Exact 3-point PAV $L_2$ projection enforced **$P(C+) \ge P(M+) \ge P(X+)$** with **0 / 202,918 monotonicity violations**.

### C. Operational Extensions: Two-Horizon SHARP, Live Mode & 50-Year Climate
1. **Two-Horizon X-ray + SHARP (`tejas/sharp.py`):** `log1p`-scaled SDO/HMI SHARP magnetograms with L2-Logistic achieved positive BSS gain at **every** horizon — most strongly at **6h (`BSS +0.1077 → +0.1323`, `PR 0.3079 → 0.3299`)** and **12h (`BSS +0.1282 → +0.1503`, `PR 0.4105 → 0.4221`)** — persisted and exposed in the dashboard horizon switcher (`30m X-ray | 6h +SHARP | 12h +SHARP`).
2. **Real-Time Live Mode & Exact Attribution (`tejas/live.py`):** Pulls live NOAA SWPC 1-min GOES X-rays, 7-day flares, and active regions, inverts TEJAS's broken power-law calibration, runs the trained Platt-calibrated L2-Logistic model live, and displays the exact **top-3 linear log-odds drivers** ($\phi_j = w_j \cdot z_j$) on every live and replay alert.
3. **10–50 Year Space Climate Forecast (`tejas/climate.py`):** 500-simulation Hathaway + Gleissberg Monte Carlo anchored on 277 years of NOAA/SILSO sunspot records (`1749–2026`), projecting Solar Cycles 26–29 (`2026–2036`: `~3,229` M+ / `~196` X+; `2026–2076`: `~13,454` M+ / `~805` X+).

---

## 3. Verification & Reproducibility

- **`pytest -v`:** `29 passed` (causality perturbation tests, gap handling, saturation calibration, 1-to-1 fusion, red-noise QPP FPR, multimodal TCN causality, linear attribution, climate quantile ordering, UI consistency).
- **`ruff check tejas tools tests`:** `All checks passed`.
- **`python tools/evaluate.py`:** Independently reproduces held-out test metrics from `eval/test_predictions.parquet` (`0 / 202,918` monotonicity violations).
- **CI:** `.github/workflows/ci.yml` enforces all checks on push/PR.
