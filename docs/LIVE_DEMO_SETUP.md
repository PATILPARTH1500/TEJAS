# TEJAS Live Demo Setup

## Recommended presentation command

From the repository root, run:

```powershell
node tools/serve_demo.mjs
```

Then open:

```text
http://127.0.0.1:8531/
```

Press `Ctrl+C` in the terminal when you are done.

This is the recommended interview command because it needs only Node.js and serves the already exported dashboard payload in `app/web/data/data.js`. It does **not** require the multi-GB raw Aditya-L1 archive, retraining, a Python installation, or venue Wi-Fi. The demo server swaps the dashboard's CDN-only enhancements for checked-in Three.js and native date-time controls while it serves the page.

If port 8531 is already busy:

```powershell
node tools/serve_demo.mjs --port 8532
```

Then open `http://127.0.0.1:8532/`.

## Full pipeline command

On a machine with Python 3.11+, dependencies installed, and raw SoLEXS/HEL1OS data configured in `config.local.yaml`, use:

```powershell
python main.py run
python main.py web
```

The first command rebuilds nowcasting, fusion, baseline forecasting, and dashboard data. The second command exports the latest dashboard payload and starts a local server.

Do not run the full pipeline for the first time immediately before an interview; it depends on local raw data and may take a long time. Rehearse with the presentation command above.

## Pre-meeting checklist

1. In the meeting room or with Wi-Fi disabled, run `node tools/serve_demo.mjs` once.
2. Open the URL in the browser you will use for the interview.
3. Wait for the 3D solar view and charts to render before screen sharing.
4. Keep the terminal visible behind the browser; it proves the local demo server is running.
5. Start from the overview, then move to observations, forecast, and model comparison.
6. Do not claim a live satellite connection: this is a local replay of exported pipeline outputs.

## What to say when launching it

> "This local command center renders the output of the TEJAS pipeline. It replays the processed SoLEXS, HEL1OS, GOES, detection, fusion, and forecast results, so I can demonstrate the complete product without relying on a network connection during the interview."

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `node` is not recognized | Install Node.js LTS, reopen PowerShell, and run `node --version`. |
| Browser shows 404 | Confirm the terminal is opened in the repository root, then run the command again. |
| Port already in use | Use `--port 8532` and open that exact URL. |
| 3D Sun does not appear | Check that browser hardware acceleration/WebGL is enabled; the charts and project explanation remain usable. |
| Date picker looks native | Expected in presentation mode. The server uses a native date-time fallback so the demo remains offline. |
