# TEJAS Architecture and Code Map

## Repository map

| Path | Responsibility | Key inputs | Key outputs |
| --- | --- | --- | --- |
| `main.py` | CLI dispatcher | command-line argument | invokes pipelines or local web server |
| `config.yaml` | Reproducible defaults | paths and parameters | loaded by all modules |
| `config.local.yaml` | Machine-only path overrides | optional local file | merged over base configuration |
| `tejas/config.py` | Config loading and deep merge | YAML | absolute resolved paths |
| `tejas/solexs.py` | Soft-X-ray FITS ingestion | SoLEXS `.lc.gz` files | time/count table |
| `tejas/hel1os.py` | Hard-X-ray FITS ingestion | HEL1OS CdTe FITS chunks | multiband 10-second table |
| `tejas/goes.py` | NOAA GOES and DONKI access | network/cache | GOES flux and event tables |
| `tejas/detection.py` | Shared statistical event detector | any time/count series | annotated signal and event catalogue |
| `tejas/calibrate.py` | SoLEXS-to-GOES calibration | detections + GOES | flux/class labels and recovery summary |
| `tejas/pipeline.py` | Soft-X-ray nowcast orchestration | SoLEXS/GOES | catalogue, light curve, validation JSON |
| `tejas/fusion.py` | HEL1OS detection and event fusion | soft catalogue + HEL1OS | master catalogue and Neupert report |
| `tejas/forecast.py` | Baseline causal tabular forecasting | validated catalogue + both streams | metrics, model, probability timeline |
| `tejas/models.py` | Model factories/calibration/scoring | feature panels | fitted models and metrics |
| `tejas/tcn.py` | TCN architectures and GOES transfer track | time windows | TCN weights and metrics |
| `tejas/ensemble.py` | LightGBM + causal TCN stacking | one-minute panel | production ensemble artifact/metrics |
| `tejas/multiclass.py` | C+/M+/X+ probability models | one-minute panel | class probability tracks |
| `tejas/qpp.py` | QPP signal analysis | hard event segments | QPP catalogue/report |
| `tejas/sharp.py` | Magnetogram ablation | X-ray panel + SHARP CSV | ablation report |
| `tejas/webexport.py` | Browser payload builder | all saved pipeline reports | `app/web/data/data.js` |
| `app/web/` | Static browser dashboard | `window.TEJAS` payload | interactive replay UI |
| `app/dashboard.py` | Alternative Streamlit dashboard | CSV/Parquet/JSON outputs | local Streamlit app |
| `tools/evaluate.py` | Independent metric verification | committed test predictions | recomputed test metrics |

## Configuration that controls the science

`config.yaml` is not just plumbing. These settings determine the experiment:

| Setting | Default | Effect |
| --- | ---: | --- |
| SoLEXS cadence | 1 second | Detector's assumed sampling period |
| Smooth window | 15 seconds | Noise reduction before detection |
| Background window | 1,800 seconds | Local quiet baseline history |
| Open threshold | 5 sigma | Event must reach this significance |
| End threshold | 2 sigma | Hysteresis close threshold |
| Minimum duration | 60 seconds | Rejects short transients |
| Merge gap | 120 seconds | Merges closely separated bursts |
| HEL1OS bin size | 10 seconds | Common hard-X-ray cadence |
| Matching tolerance | 600 seconds | Soft-hard and GOES proximity window |
| Forecast horizons | 15, 30, 60, 120 minutes | Future target windows |
| Primary horizon | 30 minutes | Dashboard/model save target |
| Holdout fraction | 25% | Last chronological portion for tabular testing |

Changing any of these should be recorded in an experiment log. Otherwise comparisons between model runs are not reliable.

## Core data contracts

### SoLEXS loader output

```text
time       UTC datetime, timezone removed after conversion
counts     counts per second
date       source day in YYYYMMDD form
```

### HEL1OS loader output

```text
time, broad, b_5_20, b_20_30, b_30_40, b_40_60,
date, hard, soft, broad_err, hr
```

`hard = b_20_30 + b_30_40 + b_40_60` and `hr = hard / max(soft, 1)`.

### Soft flare catalogue

```text
flare_id, payload, start_time, peak_time, end_time, duration_s,
peak_counts, background_counts, peak_significance,
flux_goes, class_goes, flux_pred, class_solexs
```

### Fusion master catalogue

```text
event_id, soft_id, soft_peak, class_solexs, class_goes,
soft_peak_counts, soft_sig, hard_id, hard_peak, hard_peak_counts,
hard_sig, coincidence, neupert_lead_s, nonthermal_peak_counts,
hardness_ratio, confidence
```

### Forecast panel

The tabular forecast panel has one row per minute. It contains timestamps, soft-X-ray causal features, hard-X-ray causal features, a binary future-peak target, and is restricted to quiescent prediction points for training/evaluation.

## Algorithm trace from a single sample

At a sample time `t`:

1. The detector estimates soft-X-ray background from observations before `t`.
2. If a soft flare is active, the nowcast reports it; that minute is not a valid forecast prediction point.
3. If quiet, the forecaster computes trailing statistics from prior 5/15/30 minute windows and joins contemporaneous or prior hard-X-ray features.
4. The label during training is one only when a target flare peak appears after `t` but no later than `t + horizon`.
5. The trained model returns a probability.
6. A threshold converts that probability to an alert, and alert minutes are grouped into episodes for false-alarm accounting.

## Outputs and what they prove

| Output | Why it exists |
| --- | --- |
| `outputs/catalogs/solexs_flares.csv` | Main soft event catalogue and classes |
| `outputs/catalogs/validation.json` | Calibration, class agreement, and DONKI recovery |
| `outputs/processed/lightcurve.parquet` | Dashboard-ready soft/GOES time series |
| `outputs/catalogs/hel1os_flares.csv` | Independently detected hard events |
| `outputs/fusion/master_catalog.csv` | Soft-hard associations and confidence tags |
| `outputs/fusion/fusion_report.json` | Dual-confirmation counts and Neupert timing |
| `outputs/forecasting/forecast_metrics.json` | Baseline tabular model comparison and horizon sweep |
| `outputs/forecasting/ensemble_metrics.json` | Strict stacked-ensemble test report |
| `outputs/forecasting/multiclass_metrics.json` | C+/M+/X+ model results |
| `outputs/catalogs/qpp_report.json` | QPP detection summary |
| `outputs/forecasting/sharp_ablation.json` | X-ray-only versus X-ray-plus-SHARP comparison |
| `app/web/data/data.js` | Serialized dashboard payload, not raw observations |

## Commands

```powershell
# Create nowcast, fusion, baseline forecast, and web payload.
python main.py run

# Train/evaluate the stacked 30-minute M+ ensemble.
python main.py ensemble

# Train separate C+, M+, and X+ 30-minute probability models.
python main.py multiclass

# Analyse QPPs in hard-X-ray flare intervals.
python main.py qpp

# Compare x-ray-only and magnetic-feature model variants.
python main.py sharp

# Recompute metrics from committed held-out predictions; needs no raw archive.
python main.py evaluate

# Export current payload and open a local static web server on port 8531.
python main.py web

# Open the alternative Streamlit interface.
python main.py dashboard
```

## Reproducibility checklist

Before quoting a fresh result:

1. Record the Git commit and config file.
2. Confirm raw data range and the excluded dates.
3. State the target class and horizon.
4. State the chronological split.
5. Confirm in-flare prediction points are excluded.
6. Use a report JSON generated by that same run.
7. Keep training, validation, and final test roles separate.
8. Report uncertainty and class imbalance, especially for X-class results.

## Known implementation caveats

- Raw data are not included because the Aditya archive is large; full retraining requires local PRADAN downloads.
- Network-based GOES/DONKI acquisition can fail independently of the ML code, although downloads are cached.
- The dashboard is a replay/visualization system, not an always-on production pipeline.
- The dashboard's solar-disk coordinates are intentionally synthetic because the source light curves are Sun-as-a-star measurements.
- Some older narrative documentation and generated output reports contain different values from different runs. Cite the exact output file for a metric.
