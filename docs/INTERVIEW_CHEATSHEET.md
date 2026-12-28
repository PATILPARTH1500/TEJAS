# TEJAS Interview Cheat Sheet

## Five lines to memorize

1. TEJAS combines Aditya-L1 soft X-ray data from SoLEXS and hard X-ray data from HEL1OS for solar-flare nowcasting and short-horizon forecasting.
2. Detection uses a local rolling-median background, Poisson significance, and hysteresis, rather than one global raw-count threshold.
3. GOES provides the physical A/B/C/M/X reference scale used to calibrate and validate SoLEXS detections.
4. Forecast features are causal and evaluation is chronological; active-flare minutes are excluded as prediction points to avoid leakage.
5. The main model is a calibrated LightGBM plus causal-TCN stack, evaluated with discrimination, calibration, alert burden, and lead-time metrics.

## The interviewer's likely follow-up

| If they ask | Answer with |
| --- | --- |
| Why two instruments? | They observe complementary thermal/soft and impulsive/hard X-ray behavior; agreement raises detection confidence and hard-X-ray dynamics add short-lead signal. |
| What is Neupert effect here? | Hard non-thermal emission can peak before soft thermal emission; the code measures this timing around matched events. |
| What makes this forecasting, not detection? | The prediction point must be outside any active flare, and all features look backward only. |
| Why not accuracy? | Positive flares are rare, so a trivial always-negative model has high accuracy. I use PR-AUC, TSS, Brier, recall, FAR/day, and lead time. |
| Why calibrated probabilities? | Operators need a probability that supports threshold decisions, not merely a ranking score. |
| Why did SHARP not enter production? | It was physically validated but did not improve this disk-aggregated 30-minute ablation, so keeping it would be overclaiming. |
| What would you improve? | Active-region-resolved magnetic/imaging data, stronger event matching, test coverage, uncertainty estimates, and a streaming deployment layer. |

## Numbers: say their source

Do not recite every number. For a technical discussion, state that the current generated reports show:

- 739 observation days and 6,583 soft-X-ray detections in `outputs/catalogs/validation.json`.
- 96.8% GOES letter-class agreement on matched events.
- 4,123 soft-hard dual-confirmed events in `outputs/fusion/fusion_report.json`.
- M+ 30-minute stacked ensemble ROC-AUC 0.847 and Brier 0.0062 in `outputs/forecasting/ensemble_metrics.json`.
- A low-false-alarm operating point of 0.31 false alarms/day, with lower event recall than the recall-first setting.

## Do not say these things

- Do not call a high ROC-AUC proof of operational usefulness without discussing false alarms and calibration.
- Do not say the dashboard finds the true spatial location of each flare; its 3D positions are illustrative.
- Do not say the system is a deployed real-time service; it is a local pipeline and replay dashboard.
- Do not say every hard X-ray event is a precursor, or that the Neupert relation holds identically for every flare.
- Do not mix older README/HANDOFF headline numbers with newly generated metrics without naming the exact experiment report.

## A good closing statement

"The project is strongest as an honest short-horizon X-ray risk system: it combines independent payloads, validates against GOES, and makes the leakage controls and operational trade-offs explicit. The next scientific step is to add active-region-resolved magnetic or imaging precursors for a longer warning horizon."
