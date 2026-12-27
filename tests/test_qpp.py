"""Unit tests for tejas.qpp: red-noise false-positive rejection and coherent QPP detection."""

from __future__ import annotations

import numpy as np

from tejas.qpp import _analyse_flare


def _synthetic_red_noise(n: int, dt: float, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Generate a synthetic red-noise time series with PSD P(f) ~ f^(-alpha)."""
    freqs = np.fft.rfftfreq(n, d=dt)
    amps = np.zeros_like(freqs)
    amps[1:] = freqs[1:] ** (-alpha / 2.0)
    re = rng.normal(0.0, 1.0, size=len(freqs))
    im = rng.normal(0.0, 1.0, size=len(freqs))
    spec = (re + 1j * im) * amps
    spec[0] = 0.0
    if n % 2 == 0:
        spec[-1] = spec[-1].real
    y = np.fft.irfft(spec, n=n)
    y = (y - y.mean()) / (y.std() + 1e-12)
    return y


def _synthetic_flare_envelope(t_s: np.ndarray) -> np.ndarray:
    """Smooth fast-rise exponential-decay (FRED) flare profile."""
    tau_r = 60.0
    tau_d = 240.0
    t_eff = np.clip(t_s, 1.0, None)
    env = np.exp(-tau_r / t_eff - t_eff / tau_d)
    return env / (env.max() + 1e-12)


def test_pure_red_noise_low_false_positive_rate():
    """Pure f^(-2.5) red-noise flare envelopes must yield a low false-positive rate without dur/3 pile-up."""
    rng = np.random.default_rng(2026)
    dt = 10.0
    n_pts = 80  # 790 s duration
    t_s = np.arange(n_pts, dtype="float64") * dt
    env = _synthetic_flare_envelope(t_s)

    n_trials = 50
    n_detected = 0
    near_boundary = 0
    dur_third = (t_s[-1] - t_s[0]) / 3.0

    for _ in range(n_trials):
        red = _synthetic_red_noise(n_pts, dt, alpha=2.5, rng=rng)
        white = rng.normal(0.0, 0.25, size=n_pts)
        # Realistic positive flare counts = smooth envelope + red noise + white noise floor
        y = np.clip(500.0 + 1500.0 * env + 180.0 * red + 40.0 * white, 1.0, None)
        res = _analyse_flare(t_s, y)
        if res is not None and res.get("qpp_detected"):
            n_detected += 1
            if res["qpp_period_s"] / dur_third > 0.90:
                near_boundary += 1

    fpr = n_detected / n_trials
    assert fpr <= 0.08, (
        f"False-positive rate on pure f^-2.5 red noise is too high: {n_detected}/{n_trials} ({fpr:.1%})"
    )
    assert near_boundary <= 1, (
        f"Detected periods piled up at duration/3 boundary ({near_boundary}/{n_trials})"
    )


def test_coherent_90s_qpp_detected_above_red_noise():
    """Red-noise flare + strong coherent 90s pulsation MUST be detected with delta_bic >= 10."""
    rng = np.random.default_rng(42)
    dt = 10.0
    n_pts = 100  # 990 s duration (~11 cycles of 90s)
    t_s = np.arange(n_pts, dtype="float64") * dt
    env = _synthetic_flare_envelope(t_s)
    red = _synthetic_red_noise(n_pts, dt, alpha=2.5, rng=rng)

    # Inject a strong 90-second coherent pulsation modulated by the flare
    qpp_signal = 350.0 * (0.4 + 0.6 * env) * np.sin(2.0 * np.pi * t_s / 90.0)
    y = np.clip(600.0 + 1000.0 * env + 70.0 * red + qpp_signal, 1.0, None)

    res = _analyse_flare(t_s, y)
    assert res is not None, "_analyse_flare returned None on valid 990s flare"
    assert res["qpp_detected"] is True, f"Failed to detect strong 90s QPP: {res}"
    assert "delta_bic" in res, f"Expected delta_bic in QPP output, got keys {list(res.keys())}"
    assert res["delta_bic"] >= 10.0, f"Expected delta_bic >= 10, got {res['delta_bic']}"
    assert abs(res["qpp_period_s"] - 90.0) <= 15.0, (
        f"Expected period ~90s, recovered {res['qpp_period_s']}s"
    )
