# TEJAS Domain and ML Mastery Guide

## What expertise actually sounds like

You do not need to pretend you invented solar physics or every line of code. An expert interview answer has four qualities:

1. It defines the problem precisely.
2. It separates an observed result from an interpretation.
3. It names the trade-off and the failure mode.
4. It can trace a claim to data, code, and an evaluation method.

Use this guide to understand TEJAS from first principles. Do not memorize every sentence. Learn the reasoning chain so that you can explain it in your own words.

---

## Part 1: The solar-physics foundation

## 1. What is a solar flare?

A solar flare is a rapid release of stored magnetic energy in the solar atmosphere. Magnetic fields in and around an active region can reconnect into a lower-energy configuration. That process can accelerate particles and heat plasma to very high temperatures. The result is electromagnetic emission across the spectrum, including ultraviolet, extreme ultraviolet, soft X-rays, and hard X-rays.

The safe explanation is not "the Sun explodes" and definitely not "nuclear fission." The Sun's core produces energy by nuclear fusion, but the immediate energy-release process in a flare is magnetic reconnection in the corona and chromosphere.

### The flare timeline

```text
Magnetic free energy
       |
       v
magnetic reconnection and particle acceleration
       |
       +--> energetic electrons -> hard X-ray bremsstrahlung
       |
       +--> plasma heating and evaporation -> soft X-ray emission
       |
       v
hot plasma cools and the flare decays
```

This is a deliberately simplified physical picture. A real event can have multiple loops, multiple bursts, different transport mechanisms, and complicated geometry.

## 2. Soft versus hard X-rays

Soft and hard are energy descriptions, not value judgments.

| Term | In TEJAS | Physical intuition | What it is useful for |
| --- | --- | --- | --- |
| Soft X-rays | SoLEXS, and GOES reference flux | Thermal emission from hot flare plasma | Main flare light curve and standard class estimate |
| Hard X-rays | HEL1OS, especially the higher energy channels | Often associated with non-thermal accelerated electrons | Impulsive-phase timing and short-term precursor features |

Hard X-rays arise when energetic electrons lose energy through bremsstrahlung as they interact with denser plasma. Soft X-rays come from very hot, thermally emitting plasma. The distinction is useful because one physical process can precede another, but it is not an absolute rule that every hard-X-ray peak has the same relation to every soft-X-ray peak.

ISRO describes SoLEXS as a soft-X-ray Sun-as-a-star spectrometer and HEL1OS as a hard-X-ray Sun-as-a-star spectrometer. "Sun-as-a-star" means their light curves measure the integrated solar signal rather than directly locating the flare on the disk. That is why TEJAS can make a timing/classification catalogue but cannot truthfully infer a measured active-region location from these light curves alone. [ISRO Aditya-L1 payload overview](https://www.isro.gov.in/Aditya_L1.html)

## 3. The Neupert effect, correctly explained

The empirical Neupert effect says that, in many flares, the time integral of hard-X-ray emission resembles the soft-X-ray light curve. Equivalently, the time derivative of the soft-X-ray light curve can resemble the hard-X-ray profile.

```text
Hard X-ray  ~  d(Soft X-ray) / dt
Integrated hard X-ray  ~  Soft X-ray
```

The physical interpretation is that electron-driven energy deposition heats plasma; the plasma then produces soft X-rays. In TEJAS, this motivates measuring whether a non-thermal hard-X-ray peak occurs before a nearby soft-X-ray peak. It supports short-lead alerting and adds a physically interpretable feature.

Never say the Neupert effect "proves" one exact mechanism for every flare. It is an observed relationship that holds for many events, with exceptions and complex timing. NASA's technical literature explicitly describes it as a correlation in many flares and notes that the relation is not exact. [NASA NTRS on the Neupert effect](https://ntrs.nasa.gov/citations/19930062374)

## 4. GOES flare classes

The standard A/B/C/M/X label is based on the **peak full-Sun X-ray flux** in GOES's 0.1-0.8 nm (1-8 Å) channel. Each letter is roughly a factor-of-ten band:

| Class | Peak flux range in W/m² |
| --- | ---: |
| A | 10^-8 to 10^-7 |
| B | 10^-7 to 10^-6 |
| C | 10^-6 to 10^-5 |
| M | 10^-5 to 10^-4 |
| X | 10^-4 and above |

The number is the multiplier inside the band. For example, M2.3 is 2.3 × 10^-5 W/m²; X1.0 is 1.0 × 10^-4 W/m². A C3.2 flare is not three times an M-class flare; the letter itself changes the order of magnitude.

NOAA's definition is important because it explains why TEJAS calibrates raw SoLEXS counts to GOES flux before assigning a physically meaningful class. [NOAA SWPC user guide](https://www.swpc.noaa.gov/sites/default/files/images/u2/Usr_guide.pdf)

## 5. Why flare prediction is difficult

The difficult question is not "can I see a flare after it begins?" It is "can I infer that a flare will occur before radiative onset?"

X-rays are very good for detecting and characterizing emission once a flare begins. But the root cause is the magnetic configuration and its evolution, much of which is not directly encoded in a disk-integrated X-ray light curve. This makes short-horizon prediction possible only to a limited degree and makes long-horizon prediction harder.

That is why an active-region-resolved magnetogram or imaging data is a logical future direction. It is also why the SHARP ablation in this project is useful: it tests the intuition against data instead of assuming that physically relevant features must improve a particular model configuration.

---

## Part 2: Data engineering and signal processing

## 6. FITS, cadence, and time alignment

FITS is the Flexible Image Transport System, a common astronomy data format. It contains headers with metadata and one or more HDUs (Header/Data Units). TEJAS reads table HDUs with timestamp and count columns rather than image arrays.

### What the loaders must get right

- Discover data files without hard-coding dates.
- Retain the highest processing version when a day's data occurs more than once.
- Convert time representations correctly: SoLEXS uses Unix seconds; HEL1OS uses Modified Julian Date; GOES uses an epoch offset in netCDF.
- Remove non-finite values and duplicate timestamps.
- Split or resample data carefully while preserving physical interpretation.
- Avoid joining data from different instruments with inconsistent time bases.

### Why cadence matters

SoLEXS is processed at one-second cadence for detection. HEL1OS is binned to 10 seconds because its raw samples are irregular and the pipeline needs a stable grid. The forecasting panel is one-minute resolution, a trade-off that reduces computational cost and makes soft/hard alignment easier, but loses sub-minute structure.

If asked whether binning loses information, say yes. It lowers noise and makes a stable feature table, but it can suppress very rapid temporal structure. That is especially relevant to QPP analysis; a 10-second bin means this implementation only searches periods of 30-600 seconds.

## 7. The detector as a statistical hypothesis test

At each time point, the detector asks a simplified question:

> Is the observed count rate significantly above the estimated quiet-Sun background?

The pipeline smooths the raw counts, estimates a trailing rolling-median background, then computes:

```text
z(t) = [smooth(t) - background(t)] / sqrt(background(t))
```

This uses the Poisson approximation: if the expected number of counts is `lambda`, the standard deviation is approximately `sqrt(lambda)`. A five-sigma threshold means the signal is strongly above the background under that model.

### Why not a global threshold?

A global mean and standard deviation are weak because:

- Solar background changes through the day and across activity conditions.
- Bright flares inflate the estimated mean and standard deviation.
- A count excess should be judged relative to local noise, not a single campaign-wide level.

### Hysteresis

TEJAS opens an event at 5 sigma and closes it below 2 sigma. This is hysteresis: a state transition uses different entry and exit thresholds. It avoids rapid switching when noisy data sits near the detection boundary.

### Important caveat

The code uses a centered smoothing window in detection. That is reasonable for an offline catalogue and dashboard replay, but it is not strictly causal at the individual-second level. The forecaster itself uses trailing features and excludes in-flare prediction points. If asked about an operational streaming system, say you would replace centered smoothing with a trailing filter or explicitly account for its small latency before calling the detector fully real-time.

That is the kind of answer that demonstrates you actually inspected the code.

## 8. Calibration is not classification by threshold

TEJAS fits a log-log calibration between detected SoLEXS peak counts and GOES peak flux:

```text
log10(flux) = intercept + slope * log10(peak counts)
```

Why logarithms?

- Both count values and flux span several orders of magnitude.
- The relationship is closer to multiplicative/power-law behavior than additive linear behavior.
- A log transform makes the fit and residuals more manageable.

The fitted flux is then mapped to A/B/C/M/X boundaries. This is a supervised empirical conversion, not an absolute instrument law. It can shift with calibration quality, observing conditions, data processing, and the matching strategy.

### Two validation questions that are often confused

| Question | TEJAS method |
| --- | --- |
| Does SoLEXS track GOES behavior at matched time samples? | Minute-level correlation |
| Does the event's estimated class agree with GOES at the event peak? | Letter-class agreement |
| Does the detector recover known reference events? | DONKI recovery within a time tolerance |

They are complementary, not interchangeable. High class agreement does not automatically imply high recall, because missed reference events are not included in the agreement denominator.

---

## Part 3: Machine learning from first principles

## 9. Define the ML task before discussing models

For a target class and horizon, TEJAS asks:

> Given all allowed observations up to minute `t`, what is the probability that a target flare peak occurs in `(t, t + H]`?

For example, with `H = 30 minutes` and target M+, the label is 1 if an M- or X-class flare peaks in the next 30 minutes, otherwise 0.

This is a **binary, supervised, time-series classification** task. It is not regression, because the output is a class/probability rather than a continuous peak-flux value. The multiclass script implements three binary cumulative classifiers (C+, M+, X+); it is not a single mutually exclusive three-way softmax classifier.

## 10. Feature engineering

A feature is a numerical summary available at prediction time. In TEJAS, useful families are:

| Feature family | Example | Why it can help |
| --- | --- | --- |
| Level | current count, log count | Baseline activity level |
| Excess | count minus background | Activity above quiet conditions |
| Relative excess | count/background | Normalizes for background scale |
| Trend | 5/15/30 minute slope | Rapid rise can precede an event peak |
| Variability | rolling standard deviation | Distinguishes stable from changing conditions |
| Recent activity | minutes since flare | Captures temporal clustering/recovery state |
| Hard-X-ray energy | hard counts, non-thermal counts | Impulsive energetic-electron information |
| Spectral shape | hard/soft ratio | Relative high-energy content |

The code uses rolling values and differences that look backward in time. The central rule is: **a feature at `t` must be computable using data available at `t`.**

## 11. Leakage: the question interviewers love

Data leakage is using information during training or evaluation that would not be available in the real decision situation. It creates scores that look excellent but will fail in deployment.

### Four leakage risks in this project

1. **Random splitting of a time series.** Adjacent minutes are highly correlated. Randomly placing 10:00 in train and 10:01 in test lets the model effectively recognize the same event.
2. **Future-looking features.** Centered windows or a statistic computed over the whole day can accidentally include future signal.
3. **In-flare samples.** If the flare is already rising at `t`, predicting its peak in the next 30 minutes is closer to nowcasting than genuine pre-onset forecasting.
4. **Calibration/threshold fitted on test data.** If test labels choose the probability mapping or alert threshold, the final score is biased.

### What TEJAS does

- Uses chronological splits.
- Builds forecasting features with trailing windows and shifts.
- Excludes detected start-to-end flare intervals as forecast prediction points.
- Fits the ensemble base models on the earliest partition, stacker/calibrator/threshold on the next partition, and scores once on the last untouched partition.

### An excellent answer

> The subtle leakage I guard against is not only future columns. If a model makes a prediction during a flare's rise, it can use evidence that the flare already exists and still get a positive label because the peak is 10 minutes away. I exclude those minutes from the prediction set. That lowers apparent performance, but makes the claim genuinely pre-onset.

## 12. Class imbalance

Most one-minute samples do not precede an M+ or X+ flare. This means the positive class is rare.

If only 1% of samples are positive, a useless model that always predicts "no flare" is 99% accurate. That is why raw accuracy is not meaningful here.

TEJAS uses `class_weight="balanced"` in its models and metrics that are less misleading for rare events. The TCN loss also uses a positive-class weight derived from the negative/positive ratio. These techniques make a false negative on the rare class matter more during training.

But balancing does not create new information. It can increase sensitivity while increasing false alerts. Evaluation must still use an untouched chronological test period with the natural class frequency.

## 13. Train, validation, and test: separate jobs

| Split | Question it answers | In TEJAS ensemble |
| --- | --- | --- |
| Training | What patterns should the base models learn? | First 60% of time |
| Validation | How should models be combined, calibrated, and thresholded? | Next 20% |
| Test | How well does the entire frozen workflow generalize? | Final 20% |

The test set is not a tuning resource. The moment you repeatedly choose architecture, threshold, or feature set using test performance, it becomes partly validation data. Then report it as such or reserve a new final period.

## 14. The baseline models

### Logistic regression

Logistic regression models the log odds as a linear combination of features:

```text
log[p / (1-p)] = beta0 + beta1*x1 + ... + betak*xk
```

It is fast, stable, and relatively interpretable. It can be a strong baseline, especially when engineered features contain most of the useful signal.

### Random forest

A random forest averages many decision trees trained with randomness in rows/features. It captures non-linear thresholds and interactions, but can be less calibrated and can struggle with time drift if not evaluated carefully.

### LightGBM

LightGBM is gradient boosting: it adds many shallow trees sequentially, with each new tree focusing on the residual error of the current ensemble. It works well on structured/tabular data, captures non-linear interactions, and handles missing values naturally.

The project uses it for engineered features such as level, slope, hardness, and recent history. Do not claim it "understands physics"; it learns statistical relationships in representations designed with physical intuition.

## 15. The temporal convolutional network

A TCN is a 1D convolutional neural network for sequences. TEJAS gives it a 120-minute input window with three channels:

```text
[log soft X-ray, log hard X-ray, log hardness]
```

### Causality

A causal convolution gives output at time `t` using only input at times `<= t`. This is essential for forecasting. The code achieves it through padding and "chomping" the right-side overhang, then predicts from the final time position.

### Dilated convolutions

A dilation skips positions inside the convolution's receptive field. With kernel size 3, dilation 1 looks nearby, dilation 2 looks farther apart, then 4, 8, 16, and 32. Stacking them gives a large receptive field efficiently.

```text
dilation 1:  [t-2, t-1, t]
dilation 2:  [t-4, t-2, t]
dilation 4:  [t-8, t-4, t]
...
```

Residual blocks add the input to the transformed output. This helps gradients travel through a deeper network and makes training more stable.

### Training details in this implementation

- Binary cross-entropy with logits is the loss.
- Positive examples receive a larger weight because flares are rare.
- The training window selection requires contiguous history, so the TCN does not silently treat a multi-hour gap as normal 120-minute sequence data.
- Negative windows are subsampled during TCN training to control imbalance and computation.
- Early stopping selects the epoch with the best chronological validation AUC from the tail of the training interval.

## 16. Why stack models?

The ensemble combines LightGBM and the TCN, not because two models automatically guarantee improvement, but because they see different representations:

| Component | Sees | Strength |
| --- | --- | --- |
| LightGBM | Engineered features at one time point | Non-linear feature interactions, usable feature importance |
| Causal TCN | Entire 120-minute multichannel shape | Temporal pattern/shape |
| Logistic meta-learner | Both predicted probabilities | Learns a simple combination on held-out validation data |
| Isotonic calibrator | Meta-learner score | Maps score to empirical probability scale |

The stacker is trained only on validation predictions from base models that were not trained on the validation period. That preserves the out-of-sample nature of the meta features.

## 17. Probability calibration and Brier score

A classifier can rank examples well but output poor probabilities. Suppose all events with a predicted probability near 0.80 occur only 40% of the time. The ranking may still be decent, but an operator would be misled.

Isotonic regression learns a non-decreasing mapping from raw scores to observed frequency. It is flexible, which is useful with enough validation data, but it can overfit if there are too few positive examples.

The Brier score is:

```text
Brier = mean((predicted probability - true label)^2)
```

Lower is better. It rewards probabilities that are both sharp and correct. A low Brier score is not sufficient by itself; a model that predicts an always-low base rate can be calibrated yet have poor discrimination. Read it with ROC-AUC/PR-AUC and reliability bins.

## 18. Metrics in depth

Let TP, FP, TN, and FN be true positives, false positives, true negatives, and false negatives at one threshold.

```text
Recall / TPR = TP / (TP + FN)
FPR          = FP / (FP + TN)
Precision    = TP / (TP + FP)
FAR          = FP / (TP + FP) = 1 - precision
TSS          = TPR - FPR
```

### ROC-AUC

ROC-AUC measures whether a random positive tends to be ranked above a random negative. It is threshold-free, but because true negatives are abundant, a high ROC-AUC can coexist with poor precision in rare-event work.

### PR-AUC

PR-AUC focuses on precision and recall. It is often more revealing for M+/X+ forecasts because it directly reflects how many alerts are useful among positives flagged.

### Event-based evaluation

Minute-wise metrics can be misleading because one flare generates many nearby positive minutes. TEJAS also asks whether an event was caught by any alert in the allowed lead window, then groups contiguous/nearby alert minutes into episodes. A false-alarm episode is one not followed by a relevant flare within the horizon. This gives false alarms per day, which is closer to an operator's lived experience.

## 19. Thresholds are policy, not a universal scientific constant

The code's default threshold maximizes TSS on validation data. It also finds a more conservative validation threshold that targets at most one false alarm per day, then evaluates it on the untouched test period.

There is no universally "correct" threshold. Choose it according to operational cost:

| Context | Prefer | Consequence |
| --- | --- | --- |
| Scientific monitoring | Higher recall | More false alerts accepted |
| Expensive manual follow-up | Low false-alarm rate | More missed events accepted |
| Critical infrastructure | Explicit cost/risk analysis | Threshold governed by harm trade-off |

An interviewer should hear that you understand the threshold is an operational decision after model training, not a magic property learned once and for all.

---

## Part 4: Advanced project topics

## 20. QPP detection

Quasi-periodic pulsations are oscillatory intensity variations during a flare, often on timescales of seconds to minutes. TEJAS performs this sequence:

1. Select the hard-X-ray segment during each detected hard flare.
2. Fit and subtract a low-order polynomial trend to remove the broad flare envelope.
3. Compute a Lomb-Scargle periodogram on residuals across an allowed frequency range.
4. Select the strongest periodogram peak.
5. Mark it as a candidate only when its estimated false-alarm probability is below 1% and enough duration exists for roughly three cycles.

Lomb-Scargle is a periodogram method useful for unevenly sampled astronomical data. Here the signal has been resampled, but the method remains a familiar spectral tool. The code's credibility checks are important: without detrending and multi-cycle requirements, broad flare shape or the sampling limit can masquerade as periodicity.

## 21. SHARP ablation

An ablation is a controlled comparison that asks: does this feature family improve the same model task, data split, and metrics?

TEJAS compares:

```text
X-ray causal features
vs.
X-ray causal features + aggregated SHARP magnetic-complexity features
```

The output showed a physically sensible pre-flare complexity elevation but worse ROC-AUC in the tested short-horizon, disk-aggregated setup. Good possible reasons include coarse six-hour cadence, loss of active-region association by aggregation, limited coverage, rare-event variance, and mismatch between the magnetic timescale and a 30-minute target. These are hypotheses, not conclusions unless separately tested.

## 22. How to discuss model uncertainty

Avoid saying an AUC is "the accuracy." A single held-out period is one estimate. For more rigorous claims, add:

- Multiple chronological folds and their mean/standard deviation.
- Confidence intervals by resampling at the **event/day** level, not arbitrary individual minutes.
- Performance by solar-activity phase, class, cadence, and data quality.
- An external or later-time test period.
- Error analysis of false positives and false negatives.

The existing walk-forward cross-validation is a good first step. The next level is reporting uncertainty around every critical outcome.

---

## Part 5: Cross-examination practice

## 23. Deep questions with model answers

### Q: Why are you predicting the peak rather than the start?

**Answer:** The current label is a target peak within a future horizon because peak times are stable points in the event catalogue and align naturally with GOES class, which is peak-flux based. But the operational intent is pre-onset warning, so I explicitly exclude in-flare prediction points. A future refinement would label onset directly and measure time-to-onset; that would be even more operationally direct.

### Q: Does excluding active flares introduce another bias?

**Answer:** It changes the task definition intentionally. The model is no longer evaluated on how well it recognizes a flare that is already underway; it is evaluated only in quiet periods. It reduces the number of available samples and can lower apparent skill, but it makes the prediction claim better defined.

### Q: Why is the hard channel zero-filled after merge in the tabular panel?

**Answer:** A missing HEL1OS minute in this code becomes zero in the hard feature columns, which simplifies alignment but conflates no recorded hard counts with unavailable hard data. For a production-quality model I would add an explicit availability mask and distinguish genuine zero counts from data gaps, as is already done more carefully for missing SHARP data.

### Q: Your detector uses a rolling median. What happens when a flare lasts a large fraction of the 30-minute background window?

**Answer:** The background can rise toward the flare level and reduce significance, especially for long or overlapping events. The median is robust when the flare occupies less than half the window, but not invulnerable. I would test sensitivity to window length, use a pre-event baseline or robust asymmetric estimator, and inspect long-duration cases separately.

### Q: Why use a 600-second fusion/match window?

**Answer:** It is a configurable temporal-association tolerance chosen to accommodate cadence differences and soft-hard phase offsets. It is not a physical law. I would validate it with a sweep over windows, study match-rate stability, and enforce one-to-one matching for complex nearby events.

### Q: Explain the difference between isotonic calibration and logistic stacking.

**Answer:** Logistic stacking combines the base-model probability features into one score using a parametric linear log-odds model. Isotonic regression then performs a non-parametric monotonic remapping of that score to improve probability calibration. One combines models; the other calibrates the final score.

### Q: Why not train a giant transformer?

**Answer:** The data are a modest number of independent rare events, not a web-scale sequence corpus. A larger model raises the risk of overfitting and makes honest validation harder. A causal TCN is computationally lighter, has a controlled receptive field, and matches the local temporal-pattern problem. I would only scale up after demonstrating sufficient event count, robust external validation, and a clear gain over the baseline.

### Q: Why did the ensemble AUC improve only slightly over LightGBM?

**Answer:** A small improvement means the two models contain partially overlapping information. That is still useful if calibration, robustness, or a particular operating point improves, but it should not be oversold. I would quantify uncertainty, compare per-event errors, and keep the simpler model if the ensemble's operational benefit is not stable.

### Q: Could your model be learning the solar cycle or data collection patterns rather than flare precursors?

**Answer:** Yes, time drift and observing-system artifacts are plausible confounders. Chronological evaluation protects against near-duplicate leakage but does not eliminate all distribution shifts. I would audit features against coverage, time-of-day, detector gaps, solar-cycle phase, and event-source metadata, then test on later independent periods.

### Q: How would you deploy this safely?

**Answer:** Separate ingestion, quality control, inference, alert policy, logging, and human feedback. Version the model and configuration; monitor missingness and calibration drift; issue probabilistic risk with a clear threshold policy; retain a human override path; and evaluate prospectively before claiming operational reliability.

## 24. Red-team yourself before they do

Say these weaknesses proactively if the topic comes up:

- The raw Aditya archive is not versioned in the repository, so exact full retraining requires the external data source and local path configuration.
- The dashboard is a local replay/visualization, not a continuously running operational service.
- The dashboard's spatial flare positions are synthetic visual aids.
- Metrics from different outputs may belong to different historical runs; report provenance rather than mixing headline values.
- No comprehensive automated test suite is present yet.
- The task is rare-event forecasting, so threshold and data-distribution choices strongly affect apparent utility.

This does not make the project weak. It makes you credible.

---

## Part 6: How to prepare in five focused sessions

| Session | Time | Outcome |
| --- | ---: | --- |
| 1. Story and science | 60-90 min | Explain flare physics, instruments, GOES classes, and Neupert effect without notes |
| 2. Pipeline trace | 60 min | Start in `main.py`, then trace loader -> detector -> calibration -> fusion -> export |
| 3. ML trace | 90 min | Explain labels, features, leakage, splits, LightGBM, TCN, stacking, calibration |
| 4. Metrics and limitations | 60 min | Explain each metric, two operating points, metrics provenance, and caveats |
| 5. Mock defense | 60 min | Answer every question in Part 5 aloud; never bluff a missing detail |

## 25. The best way to answer if you do not know

Use this structure:

> "My current implementation does X because Y. I would not claim Z without verifying it. The check I would run is A, and the likely trade-off is B."

Example:

> "The project uses a 600-second association tolerance to match soft and hard events because their peak times can differ and cadences differ. I would not claim it is optimal without a sensitivity analysis. I would sweep the tolerance, require one-to-one matches, and compare match stability and downstream Neupert statistics."

That is significantly stronger than guessing.

## Primary references for your own study

- [ISRO Aditya-L1 payload overview](https://www.isro.gov.in/Aditya_L1.html)
- [ISRO note on multi-wavelength flare observations](https://www.isro.gov.in/ISRO_EN/SUIT_Aditya-L1_Captures_SolarFlare.html)
- [NOAA SWPC flare-classification guide](https://www.swpc.noaa.gov/sites/default/files/images/u2/Usr_guide.pdf)
- [NASA technical report on the Neupert effect](https://ntrs.nasa.gov/citations/19930062374)
- [scikit-learn probability calibration documentation](https://scikit-learn.org/stable/modules/calibration.html)
- [scikit-learn time-series split documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
