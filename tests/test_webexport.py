"""Unit tests for app/web HTML, JS, CSS consistency and data.js single-source-of-truth parity."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "app" / "web" / "index.html"
CSS_PATH = REPO / "app" / "web" / "css" / "style.css"
JS_PATH = REPO / "app" / "web" / "js" / "dashboard.js"
DATA_JS_PATH = REPO / "app" / "web" / "data" / "data.js"


def test_index_html_no_duplicate_ids_or_stale_copy():
    """index.html must have unique IDs and zero hardcoded stale demo claims."""
    html = HTML_PATH.read_text(encoding="utf-8")

    ids = re.findall(r'\bid="([^"]+)"', html)
    dups = {k: v for k, v in Counter(ids).items() if v > 1}
    assert not dups, f"Duplicate HTML element IDs found in index.html: {dups}"
    assert "viewGraphBtn" not in dups and "viewPieBtn" not in dups

    # Banned hardcoded/stale text from audit
    banned = [
        "AR 13664",
        "325 aligned",
        "Logistic regression remains the production choice",
        "37 observing days",
        "Blue = SoLEXS",
        "Green = HEL1OS",
        "Yellow = GOES",
        "Red = TEJAS Forecast Risk",
    ]
    for phrase in banned:
        assert phrase not in html, f"Stale/hardcoded phrase still present in index.html: {phrase!r}"

    # Must not rely on remote CDN for three.min.js when vendored locally
    assert "cdnjs.cloudflare.com/ajax/libs/three.js" not in html, (
        "index.html should load local vendor/three.min.js instead of CDN"
    )


def test_legend_colors_match_dashboard_js():
    """Chart Reading Guide legend bullet colors in style.css must match ECharts series in dashboard.js."""
    css = CSS_PATH.read_text(encoding="utf-8")
    js = JS_PATH.read_text(encoding="utf-8")

    # Verify the actual ECharts colors in dashboard.js appear in style.css for the guide bullets
    expected_series_colors = {
        "solexs": "#f7f4ea",
        "hel1os": "#c98265",
        "goes": "#a8b49c",
        "forecast": "#b28a4a",
    }
    for name, hex_color in expected_series_colors.items():
        assert hex_color.lower() in js.lower(), f"Expected series color {hex_color} for {name} in dashboard.js"
        # Check that .bullet-<name> in style.css uses that exact color
        m = re.search(rf"\.bullet-{name}\s*\{{[^}}]*\}}", css, re.IGNORECASE | re.DOTALL)
        assert m is not None, f"Missing .bullet-{name} rule in style.css"
        assert hex_color.lower() in m.group(0).lower(), (
            f".bullet-{name} color in style.css ({m.group(0)!r}) does not match dashboard.js ({hex_color})"
        )


def test_data_js_parses_and_matches_regenerated_metrics():
    """app/web/data/data.js must parse cleanly and match eval/ensemble_metrics.json & validation.json."""
    if not DATA_JS_PATH.exists():
        pytest.skip("app/web/data/data.js not present")

    raw = DATA_JS_PATH.read_text(encoding="utf-8").strip()
    assert raw.startswith("window.TEJAS = "), "data.js must begin with 'window.TEJAS = '"
    payload_str = raw[len("window.TEJAS = ") :].rstrip(";")
    data = json.loads(payload_str)

    for key in ("meta", "kpis", "flares", "light", "dist", "calib", "fusion", "ensemble", "multiclass", "qpp"):
        assert key in data and data[key] is not None, f"Missing top-level key '{key}' in data.js"

    val_path = REPO / "outputs" / "catalogs" / "validation.json"
    if val_path.exists():
        val = json.loads(val_path.read_text(encoding="utf-8"))
        assert data["kpis"]["nFlares"] == val["n_flares"]
        assert data["calib"]["n"] == val["peak_calibration"]["n"]
        assert data["calib"]["r"] == pytest.approx(val["peak_calibration"]["r"], abs=1e-4)

    ens_path = REPO / "eval" / "ensemble_metrics.json"
    if not ens_path.exists():
        ens_path = REPO / "outputs" / "forecasting" / "ensemble_metrics.json"
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        em = ens["test_metrics"]["ensemble"]
        assert data["ensemble"]["auc"] == pytest.approx(em["ROC_AUC"], abs=1e-4)
        assert data["ensemble"]["brier"] == pytest.approx(em["Brier"], abs=1e-4)
        if "PR_AUC" in em and data["ensemble"].get("prAuc") is not None:
            assert data["ensemble"]["prAuc"] == pytest.approx(em["PR_AUC"], abs=1e-4)

    qpp_path = REPO / "eval" / "qpp_report.json"
    if not qpp_path.exists():
        qpp_path = REPO / "outputs" / "catalogs" / "qpp_report.json"
    if qpp_path.exists():
        qpp = json.loads(qpp_path.read_text(encoding="utf-8"))
        assert data["qpp"]["nDetected"] == qpp["n_qpp_detected"]
        assert data["qpp"]["nAnalysed"] == qpp["n_flares_analysed"]
