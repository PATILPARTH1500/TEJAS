# TEJAS Technical Interview Guide

## Your 60 second explanation

TEJAS is an Aditya-L1 solar-flare nowcasting and short-horizon forecasting system. It takes soft X-ray observations from SoLEXS and hard X-ray observations from HEL1OS, detects flare events independently in both streams, calibrates the soft-X-ray detections against GOES, and combines the results into one event catalogue. On top of that catalogue, it trains models to estimate whether a C+, M+, or X+ flare peak will occur in the next 30 minutes.

The core scientific idea is that soft and hard X-rays describe different phases of a flare. Hard X-rays can trace the impulsive non-thermal phase, while soft X-rays describe the gradual thermal response. TEJAS uses that complementary signal both to cross-confirm detections and to construct forecast features. The project also has a browser dashboard that replays the data, detections, forecast risk, and validation results.

The engineering principle I would emphasize is **honest time-series evaluation**: features use only past data, splits are chronological, probabilities are calibrated, and samples during an already-active flare are excluded as prediction points. That prevents the system from calling a flare "forecast" when it is only detecting the flare after it has started.

## The problem in plain language

Solar flares are sudden releases of magnetic energy in the Sun's atmosphere. They matter because strong flares can affect radio communication, navigation, and space operations. The project addresses the Aditya-L1 task of detecting and forecasting them from the mission's X-ray payloads.

There are two related but different products:

| Product | Question answered | TEJAS output |
| --- | --- | --- |
| Nowcast | Is a flare happening now? | Detected event, time, intensity, estimated GOES class, confidence |
| Forecast | Is a flare likely to peak soon? | Calibrated probability for a future 15, 30, 60, or 120 minute window |

Do not blur these in the interview. A detector sees evidence of a present flare. A forecaster must make its prediction before that flare has begun.

## The data sources

### SoLEXS: soft X-rays

SoLEXS light curves are read from gzipped FITS files. The loader selects the newest processing version available for each observation day, removes invalid values, converts Unix timestamps to UTC datetimes, and deduplicates timestamps. The primary science detector is `SDD2`, with a one-second cadence.

Soft X-ray emission is used for the main flare light curve and for estimating flare class after calibration to GOES flux.

### HEL1OS: hard X-rays

HEL1OS data arrive as FITS light curves in chunks, typically half-day packages. The loader selects the newest package for each date/half-day, reads both CdTe detectors where present, bins irregular samples to 10-second bins, and sums the detectors.

It exposes these useful channels:

- `broad`: 1.8-90 keV broadband counts
- `soft`: 5-20 keV counts
- `hard`: the sum of 20-30, 30-40, and 40-60 keV counts
- `hr`: hardness ratio, `hard / soft`

### GOES: independent reference data

GOES XRS data are downloaded from NOAA and cached locally. The 1-8 Angstrom long channel (`xrsb_flux`) defines the standard A/B/C/M/X flare class scale. GOES is not treated as the feature source for the Aditya model; it is the reference used to calibrate and validate SoLEXS results.

NASA DONKI event records provide a second reference list for recovery checks, particularly for M- and X-class events.

### Optional SHARP magnetograms

The project also includes an SDO/HMI SHARP ablation. SHARP parameters represent photospheric magnetic complexity, which is physically closer to the cause of a flare than X-ray radiation is. They are sampled at six-hour cadence and forward-filled only within a 12-hour tolerance. Missing magnetic data stay missing; they are not silently converted into a numerical zero.

## End to end data flow

```text
SoLEXS FITS                  HEL1OS FITS                 GOES / DONKI
    |                            |                            |
    v                            v                            v
load_solexs                 load_hel1os                download/load_goes
    |                            |                            |
    v                            v                            v
sliding background          hard-channel detection     calibration + truth labels
Poisson detection                |                            |
    |                            +-------------+--------------+
    v                                          v
soft event catalogue                   fusion master catalogue
    |                                          |
    +-----------------------+------------------+
                            v
                   causal minute-level features
                            |
                chronological ML evaluation
                            |
            metrics, models, dashboard JS payload
                            |
                 offline browser command center
```

The command `python main.py run` runs the classic pipeline in this order:

1. SoLEXS detection and GOES calibration
2. HEL1OS detection and soft-hard fusion
3. Tabular forecasting
4. Export of dashboard data to `app/web/data/data.js`

`python main.py ensemble`, `multiclass`, `qpp`, and `sharp` are separate analysis/training commands. Mention this honestly: `run` does not retrain every optional model track.

## How flare detection works

The same detector in `tejas/detection.py` is used for soft and hard X-ray channels. That is a good design choice because the signal-processing logic is general, while cadence and channel name are parameters.

### 1. Smooth the counts

Counts are boxcar-smoothed over 15 seconds. This reduces high-frequency noise without changing the longer flare shape much.

### 2. Estimate a local quiet background

For each continuous observation segment, the code calculates a trailing 30-minute rolling median. A rolling median is more robust than a mean: a bright flare is an outlier, so it should not raise the estimated quiet-Sun baseline too much.

### 3. Convert excess counts into Poisson significance

The statistic is approximately:

```text
significance = (smoothed counts - background) / sqrt(background)
```

For a counting detector, Poisson noise scales approximately as the square root of the expected count. This is why a fixed raw-count threshold would be weaker: it does not adapt to background level.

### 4. Use hysteresis to create events

An event must cross 5 sigma to open. It remains active until it falls below 2 sigma. Events shorter than 60 seconds are rejected; short gaps of at most 120 seconds are merged.

The two thresholds avoid unstable on/off flickering at the boundary. The output includes start, peak, end, duration, peak counts, background counts, and peak significance.

### A strong interview answer

> I avoided one global mean-plus-standard-deviation threshold because flares themselves inflate the mean and standard deviation, hiding smaller events. The rolling robust background and Poisson significance adapt locally to the detector's count rate and drift.

## Calibration and classification

Raw SoLEXS counts are instrument-specific; an interviewer should not hear that they are directly called C/M/X classes. TEJAS learns a log-log relation from detected SoLEXS event peaks matched with GOES 1-8 Angstrom flux:

```text
log10(GOES flux) = intercept + slope * log10(SoLEXS peak counts)
```

The fitted relation converts each SoLEXS peak count into an estimated physical flux and then to an A/B/C/M/X class. The project also performs a minute-level soft-X-ray correlation check and measures agreement with GOES classes.

The checked-in `outputs/catalogs/validation.json` reports:

| Validation item | Current generated value |
| --- | ---: |
| Observation days | 739 |
| SoLEXS detections | 6,583 |
| Minute-level SoLEXS-GOES correlation | 0.849 |
| Peak-fit correlation | 0.9893 on 6,501 matched peaks |
| GOES letter-class agreement | 96.8% |
| DONKI recovery | 1,243 / 1,750 = 71.0% |

Important nuance: class agreement is measured only where a GOES flux match exists, while DONKI recovery asks whether reference events are found within the match window. They are not the same metric.

## Why soft plus hard X-rays are useful

The physical motivation is the Neupert effect: hard X-rays are associated with energetic electrons in the impulsive phase, while soft X-rays represent the heated plasma response. A simplified way to say this is that hard X-ray activity can precede the soft-X-ray peak.

TEJAS does three things with this idea:

1. Detects hard events independently using the same statistical detector.
2. Matches the nearest hard and soft event within a configurable time window (default +/- 600 seconds).
3. Looks for the 30-60 keV non-thermal peak around every soft-X-ray peak and measures the time lead when hard emission peaks first.

The master catalogue labels each event as `DUAL-CONFIRMED`, `SOFT-ONLY`, or `HARD-ONLY`. Dual confirmation is a practical confidence signal: agreement between independent instruments reduces the chance that an isolated instrument artifact is accepted.

Current generated fusion results are 6,583 soft events, 12,988 hard events, 15,459 total master-catalogue rows, and 4,123 dual-confirmed rows. For the 300 Neupert-consistent events with a measurable positive lead, the median hard-over-soft lead is 196.5 seconds.

Be careful with wording: this is an observed association in this processing pipeline, not proof that every flare obeys an identical timing rule.

## Forecasting design

### Prediction target

At every valid one-minute time point `t`, the label is one if the next target-class flare peak occurs in this interval:

```text
(t, t + horizon]
```

The default target is M+ and the primary horizon is 30 minutes. C+, M+, and X+ are cumulative targets: M+ includes M and X events; X+ means X events.

### Causal features

The feature code deliberately uses trailing windows only. Examples include:

- Current soft count, log count, excess over background, and count/background ratio
- Trailing 5, 15, and 30 minute means and standard deviations
- Five, 15, and 30 minute slopes and deltas
- Maximum detector significance over trailing windows
- Minutes since the most recent flare
- HEL1OS broadband, hard, non-thermal, and hardness-ratio features
- Hard-X-ray changes over five and 15 minutes, plus trailing maxima and slopes

No centered or future-looking rolling window is used for forecast features.

### The most important anti-leakage rule

All samples between a detected flare's start and end times are removed as **prediction points**. Otherwise, the model could see a flare already rising and receive a positive label merely because its peak is still in the future. That would be nowcasting disguised as forecasting.

The TCN still sees those minutes in its input history where needed for a continuous time window, but it is not trained or evaluated to make a forecast at an in-flare time point. This distinction is subtle and technically strong.

### Splitting and calibration

The tabular forecaster uses a chronological holdout and walk-forward cross-validation. The stacked ensemble uses a stricter three-way chronological split:

| Portion | Role |
| --- | --- |
| First 60% | Fit LightGBM and the TCN |
| Next 20% | Fit the logistic stacker, isotonic calibrator, and threshold |
| Last 20% | Final untouched test |

For the tabular models, the base model is fit on the earlier 80% of the training period and isotonic calibration is fit on the later 20%. This preserves time ordering even during calibration.

## The models

### Interpretable and tabular baselines

`tejas/models.py` provides three binary classifiers:

- Logistic regression with standardized features and balanced classes
- Random forest with 300 trees and class balancing
- LightGBM gradient-boosted trees with class balancing

These are not decorative baselines. They answer whether a more complex neural model adds value and give a useful, interpretable reference point.

### Production ensemble

The main advanced architecture is:

```text
engineered soft/hard features -> LightGBM ---\
                                               -> logistic meta-learner -> isotonic probability
120-minute 3-channel sequence -> causal TCN --/
```

The temporal convolutional network (TCN) consumes 120 minutes of three channels: log soft signal, log hard signal, and log hardness. Its residual causal convolution blocks use dilations 1, 2, 4, 8, 16, and 32. Causal padding and a last-timestep readout mean the output at time `t` cannot access time `t+1`.

The two base models see different representations: LightGBM is good at tabular interactions and missing-tolerant features; the TCN is good at temporal shape. The logistic stacker learns how to weight their separate probability estimates. Isotonic regression then maps those scores onto a probability scale using validation data.

### Why probability calibration matters

Ranking flares correctly is not enough for an alerting system. A probability such as 0.2 should mean roughly a 20% observed frequency among comparable cases. Calibration is evaluated with Brier score and a reliability table. A lower Brier score is better.

## Metrics you should know

| Metric | Meaning | Direction |
| --- | --- | --- |
| ROC-AUC | Ranking quality across thresholds | Higher is better; can look optimistic for rare events |
| PR-AUC | Precision-recall ranking quality | More informative when positives are rare |
| TSS | True positive rate minus false positive rate | 1 is perfect, 0 is no skill |
| HSS | Skill over chance from the confusion matrix | Higher is better |
| Brier | Mean squared probability error | Lower is better |
| FAR | False alerts divided by all alerts | Lower is better |
| False alarms per day | Operational count of unhelpful alert episodes | Lower is better |
| Lead time | Time between first alert and flare peak | Higher is useful, but only if alerts are credible |

The code computes false alarms as episodes, merging alerts separated by short gaps. An episode is false if no flare peak follows within the selected horizon. This is a more operational quantity than counting every alerting minute as a separate false alarm.

## Reproducible current ensemble result

Use this only as the **ensemble result from the checked-in `outputs/forecasting/ensemble_metrics.json`**:

| Test quantity for M+ at 30 minutes | Value |
| --- | ---: |
| Ensemble ROC-AUC | 0.847 |
| Ensemble PR-AUC | 0.1095 |
| Ensemble TSS | 0.541 |
| Ensemble Brier score | 0.0062 |
| Event recall at recall-first operating point | 0.747 (62/83 events) |
| Median warning lead | 29.1 minutes |
| Recall-first false alarms per day | 8.23 |
| Low-FAR operating point | 0.31 false alarms/day, 0.301 event recall |

This naturally leads to a mature answer: *the model is useful as a short-horizon risk signal, but the threshold must be chosen for the operation. High recall creates many alerts; the lower-FAR setting sacrifices recall.*

## Multiclass and optional scientific tracks

### Multiclass forecast

`python main.py multiclass` trains three separate LightGBM models for cumulative C+, M+, and X+ targets. The checked-in report gives ROC-AUC values of 0.691 for C+, 0.797 for M+, and 0.665 for X+ at 30 minutes. X is rare, so its estimate has higher uncertainty and should never be marketed as a highly stable result.

### QPP detector

Quasi-periodic pulsations are short oscillatory patterns during flare impulsive phases. For each hard-X-ray event, the project detrends the hard series with a low-order polynomial and runs a Lomb-Scargle periodogram. It flags a candidate only if the false-alarm probability is under 1% and it can contain at least roughly three cycles.

Because HEL1OS is binned to 10 seconds, the code only searches periods from 30 to 600 seconds. This is a resolution constraint, not a universal astrophysical limit. Current output: 340 QPP detections among 10,612 analysed hard flares (3.2%), with a median detected period of 330 seconds.

### SHARP ablation

The SHARP check found that the magnetic complexity indicator `TOTUSJH` was elevated 6 hours before M+ events relative to the quiet median (1.79x in the recorded output), which is a useful alignment sanity check. However, adding disk-aggregated SHARP features to this 30-minute prediction setup reduced ROC-AUC from 0.797 to 0.771. The production multiclass forecaster therefore stays X-ray-only.

This is a strength, not a failure: the project reports a negative ablation rather than keeping a physically attractive feature that did not improve the tested configuration.

## Dashboard architecture and honesty note

The web command center is a static HTML/CSS/JavaScript application using ECharts and Three.js. `tejas/webexport.py` serializes pipeline results into `app/web/data/data.js` as `window.TEJAS`; the browser reads this local payload and renders KPI cards, time series, flare lists, risk tracks, model scores, QPP information, and a 3D solar visualization.

The 3D flare positions are **illustrative**, not recovered from SoLEXS imaging. SoLEXS is a Sun-as-a-star spectrometer. The exporter intentionally seeds pseudo positions into a few synthetic active-region clusters. Say that plainly if asked; visualization should not be confused with a measured solar map.

## Limitations and improvements

These are excellent answers to "what would you do next?":

1. **Primary limitation: X-rays are close to the radiative onset.** They are excellent for nowcasting and short lead times, but not a direct measurement of the magnetic cause. Add active-region-resolved magnetic and imaging features for longer horizons.
2. **Class imbalance.** M and especially X flares are uncommon. Use event-level resampling, uncertainty intervals, and possibly focal loss or cost-sensitive objectives while preserving chronological evaluation.
3. **Fusion matching is nearest-neighbour based.** A more rigorous event-association rule could enforce one-to-one matching and reason about overlapping complex events.
4. **Detection validation.** Compare with additional independent catalogues, include precision/recall by class and operating conditions, and manually inspect a stratified set of missed and false events.
5. **Operational deployment.** Add a real ingestion service, data-quality monitoring, model versioning, threshold governance, and alert feedback from users.
6. **Test coverage.** Add unit tests for timestamp conversion, event extraction around gaps, no-future-feature guarantees, label construction, and the evaluation split.

## Likely interview questions and strong answers

### Why did you use a rolling median background?

Solar-flare counts are strongly non-stationary and flares are outliers. A rolling median estimates local quiet conditions without being pulled up as much by a flare as a global mean or rolling mean would be.

### Why use Poisson significance?

The observations are photon/count measurements, for which variance scales with expected counts. Dividing excess by the square root of background makes the detection threshold meaningful across quiet and active backgrounds.

### How do you prevent data leakage?

I use only trailing features, chronological train/validation/test partitions, calibration fitted on later training data rather than test data, and I remove minutes inside an active flare from the forecast prediction set. The final one is crucial because otherwise the model can mistake a flare already under way for a future forecast.

### What is the difference between a high ROC-AUC and a practical alert system?

ROC-AUC measures ranking over thresholds, not operational cost. This is a rare-event task, so I also inspect PR-AUC, calibration/Brier score, event recall, and false alarms per day. Threshold selection is a policy decision: a research or safety operation may prefer more recall, while an alert-fatigued operator may prefer a lower-FAR threshold.

### Why TCN instead of an LSTM?

A TCN is parallelizable, has a controlled receptive field through dilations, and is straightforward to make causal. In this project, the 120-minute input window and dilations capture multi-scale temporal shapes while guaranteeing that prediction uses no future samples.

### Why include both LightGBM and a TCN?

They see complementary forms of information. LightGBM learns interactions among engineered physics features; the TCN learns directly from sequence shape. A validation-only logistic stacker combines their probabilities rather than assuming one representation is always best.

### What did the SHARP experiment teach you?

The magnetic signal looked physically meaningful in the pre-flare validation, but disk-aggregated SHARP features did not improve the tested 30-minute model and slightly reduced AUC. That suggests the representation or alignment is not yet appropriate for this short horizon, not that magnetism is irrelevant. I would next use active-region association and longer forecast horizons.

### Is the dashboard real-time?

It is a local browser command center and data-replay interface. It can export fresh pipeline results and serve them locally, but it is not yet a continuously deployed streaming service. Calling it a real-time-ready visualization is accurate; calling it a live operational service would overstate the current code.

### What did you personally learn or own if you used AI assistance?

I would say: "I used AI as an implementation accelerator, but I have audited the design and can explain every data source, the detector, the leakage controls, the models, metrics, limitations, and trade-offs. I would not claim a result I cannot trace to code or generated output." Then walk through this guide's data flow.

## A short demo plan

1. Start with the problem and the 60-second explanation.
2. Open the dashboard with `python main.py web` and point out the separate nowcast and forecast views.
3. Show a flare in the timeline and explain the rolling-background detector.
4. Show the GOES calibration/validation view and explain why raw counts are not classes.
5. Explain the soft-hard fusion and the Neupert timing motivation.
6. Show the forecast panel and explain the 30-minute horizon, calibrated probability, and two operating points.
7. End with limitations: short X-ray lead time, rare X flares, and the next step of active-region-resolved imaging/magnetograms.

## Results provenance: what to say if numbers conflict

The repository has older narrative numbers in `README.md` and `HANDOFF.md` alongside generated JSON files from the current checkout. Do not mix metrics across runs. In a presentation, make one small "experiment provenance" slide stating:

- exact command and commit used,
- data coverage and date range,
- target class and horizon,
- chronological split boundaries,
- whether in-flare samples were excluded,
- the JSON/Parquet report from which each displayed metric was taken.

For the current checkout, treat the files in `outputs/` and the reproducible held-out bundle in `eval/` as the source for a claimed result, and rerun the relevant command before finalizing a slide. That is the most defensible scientific position.
