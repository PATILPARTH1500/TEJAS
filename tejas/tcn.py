"""Causal Temporal Convolutional Network (CausalTCN) for flare onset forecasting.

Reads a strictly causal 120-minute window of 4 smooth physical channels:
    ch0 = log1p(soft)
    ch1 = log1p(hard)               (0 when HEL1OS missing)
    ch2 = log1p(hard) - log1p(soft) (0 when HEL1OS missing)
    ch3 = hel1os_available          (binary 0/1 mask)

Each convolution left-pads by ``(k - 1) * dilation`` and chomps the right overhang,
so position ``t`` never sees ``t + 1``. Windows ending at index ``i`` slice
``ch[:, i - W + 1 : i + 1]``, aligning 1:1 with tabular features at timestamp ``i``.

Evaluated on the same 14-day-purged, quiescent-only (in-flare excluded), onset
(``start_time``) chronological split as the ensemble and tabular baselines.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from . import forecast as F
from . import models
from . import pretrain as P
from .config import Config, load_config

W, H, CADENCE = 120, 30, 60          # window mins, horizon mins, seconds/bin
DILATIONS = (1, 2, 4, 8, 16, 32)
torch.manual_seed(42)


class Chomp1d(nn.Module):
    """Drop the right overhang created by causal left-padding."""

    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = chomp

    def forward(self, x):
        return x[:, :, :-self.chomp].contiguous() if self.chomp else x


class CausalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int, p: float):
        super().__init__()
        pad = (k - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Dropout(p),
        )
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return self.relu(out + res)


class CausalTCN(nn.Module):
    def __init__(
        self,
        in_ch: int = 4,
        hidden: int = 32,
        dilations: tuple[int, ...] = DILATIONS,
        k: int = 3,
        p: float = 0.2,
        aux_dim: int = 0,
    ):
        super().__init__()
        self.aux_dim = int(aux_dim)
        layers, ch = [], in_ch
        for d in dilations:
            layers.append(CausalBlock(ch, hidden, k, d, p))
            ch = hidden
        self.body = nn.Sequential(*layers)
        if self.aux_dim > 0:
            self.aux_net = nn.Sequential(
                nn.Linear(self.aux_dim, 24),
                nn.BatchNorm1d(24),
                nn.ReLU(),
                nn.Dropout(0.25),
            )
            self.head = nn.Linear(hidden + 24, 1)
        else:
            self.aux_net = None
            self.head = nn.Linear(hidden, 1)

    def forward(self, x, aux=None):
        h = self.body(x)        # (B, hidden, W)
        h = h[:, :, -1]         # causal readout: last step has seen the full window
        if self.aux_net is not None:
            if aux is None:
                raise ValueError("aux features required when aux_dim > 0")
            h = torch.cat([h, self.aux_net(aux)], dim=-1)
        return self.head(h).squeeze(-1)


# Backward-compatible alias pointing to the strictly causal architecture.
TCNNet = CausalTCN


def contiguous_idx(
    times: np.ndarray,
    mask: np.ndarray,
    window: int = W,
    cadence_s: int = CADENCE,
) -> np.ndarray:
    """Row positions ``i`` in ``mask`` with a contiguous ``window``-minute history ending at ``i``.

    Window ``i`` covers indices ``[i - window + 1, ..., i]`` (length ``window``),
    matching tabular features evaluated at timestamp ``times[i]`` with zero lookahead.
    """
    times = np.asarray(times, dtype="datetime64[ns]")
    mask = np.asarray(mask, dtype=bool)
    n = len(times)
    if n < window:
        return np.array([], dtype=int)
    span = np.timedelta64((window - 1) * cadence_s, "s") * 1.05
    cand = np.arange(window - 1, n)
    gap_ok = (times[cand] - times[cand - (window - 1)]) <= span
    keep = gap_ok & mask[cand]
    return cand[keep]


def stack_windows(ch: np.ndarray, idxs: np.ndarray, window: int = W) -> np.ndarray:
    """Extract aligned ``(B, C, W)`` windows ending at exact timestamp ``i`` (inclusive)."""
    if len(idxs) == 0:
        return np.empty((0, ch.shape[0], window), dtype="float32")
    return np.stack([ch[:, i - window + 1 : i + 1] for i in idxs]).astype("float32")


def predict_dense(
    model: nn.Module,
    ch: np.ndarray,
    idxs: np.ndarray,
    window: int = W,
    bs: int = 4096,
    aux: np.ndarray | None = None,
) -> np.ndarray:
    """Per-window flare probability, evaluated batch-by-batch to bound memory."""
    model.eval()
    out = np.empty(len(idxs), dtype="float32")
    with torch.no_grad():
        for s in range(0, len(idxs), bs):
            b = idxs[s : s + bs]
            xb = torch.tensor(stack_windows(ch, b, window))
            if aux is not None:
                ab = torch.tensor(aux[b], dtype=torch.float32)
                logits = model(xb, ab)
            else:
                logits = model(xb)
            out[s : s + len(b)] = torch.sigmoid(logits).numpy()
    return out


def _train(
    model: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    epochs: int = 25,
    lr: float = 1e-3,
    bs: int = 256,
    use_pos_weight: bool = False,
    patience: int = 6,
    verbose: bool = False,
    Auxtr: np.ndarray | None = None,
    Auxva: np.ndarray | None = None,
) -> float:
    """Train CausalTCN with single clean weighting (no double-weighting with subsampling)."""
    torch.manual_seed(42)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Auxtr_t = torch.tensor(Auxtr, dtype=torch.float32) if Auxtr is not None else None
    yva_np = np.asarray(yva, dtype="float32")

    if use_pos_weight:
        pos = float(ytr_t.sum())
        neg = float(len(ytr_t) - pos)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)]))
    else:
        lossf = nn.BCEWithLogitsLoss()

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_auc, best_state, stale = -1.0, None, 0
    n = len(Xtr_t)
    val_bs = 4096

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            if Auxtr_t is not None:
                logits = model(Xtr_t[idx], Auxtr_t[idx])
            else:
                logits = model(Xtr_t[idx])
            loss = lossf(logits, ytr_t[idx])
            loss.backward()
            opt.step()

        model.eval()
        pv_parts = []
        with torch.no_grad():
            for i in range(0, len(Xva), val_bs):
                xb = torch.tensor(Xva[i : i + val_bs], dtype=torch.float32)
                if Auxva is not None:
                    ab = torch.tensor(Auxva[i : i + val_bs], dtype=torch.float32)
                    logits = model(xb, ab)
                else:
                    logits = model(xb)
                pv_parts.append(torch.sigmoid(logits).numpy())
        pv = np.concatenate(pv_parts) if pv_parts else np.array([], dtype="float32")
        auc = roc_auc_score(yva_np, pv) if len(np.unique(yva_np)) > 1 else 0.5
        if auc > best_auc + 1e-4:
            best_auc = float(auc)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if verbose:
            print(f"  epoch {ep+1:02d}  val_AUC={auc:.3f}", flush=True)
        if stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_auc


def run(cfg: Config | None = None, verbose: bool = True) -> dict:
    """Train & evaluate standalone 4-channel CausalTCN on the 14-day-purged onset split."""
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    rng = np.random.default_rng(42)

    horizon = int(cfg.forecast.get("primary_horizon_min", H))
    target_class = cfg.forecast.get("target_class", "M")
    train_frac = float(cfg.forecast.get("train_fraction", 0.60))
    val_frac = float(cfg.forecast.get("val_fraction", 0.20))
    purge_days = int(cfg.forecast.get("purge_days", F.DEFAULT_PURGE_DAYS))

    onsets = F.target_onsets(cfg, target_class)
    m, valid = F.build_panel(cfg, recency_class="C", drop_in_flare=False)
    m["target"] = F.make_labels(m, onsets, horizon)

    train_mask, val_mask, test_mask, split_info = F.purged_three_way_split(
        m["time"], train_frac=train_frac, val_frac=val_frac, purge_days=purge_days
    )

    times = m["time"].to_numpy()
    y = m["target"].to_numpy()

    ch_raw = P.to_channels(m["counts"], m["h_hard"], m["hel1os_available"])
    _, stats = P.standardize(ch_raw[:, train_mask])
    ch, _ = P.standardize(ch_raw, stats)

    # Quiescent contiguous training windows (early-stop slice carved from tail of train)
    tr_idx = contiguous_idx(times, train_mask & valid)
    cut = int(len(tr_idx) * 0.85)
    fit_idx, es_idx = tr_idx[:cut], tr_idx[cut:]
    if len(fit_idx) > 100_000:
        fit_idx = fit_idx[::2]

    pos = fit_idx[y[fit_idx] == 1]
    neg = fit_idx[y[fit_idx] == 0]
    neg_sel = rng.choice(neg, size=min(len(neg), 3 * max(len(pos), 1)), replace=False)
    fit_sel = np.concatenate([pos, neg_sel])
    rng.shuffle(fit_sel)

    es_sel = es_idx[::5] if len(es_idx) > 15000 else es_idx
    model = CausalTCN(in_ch=4, dilations=DILATIONS)
    es_auc = _train(
        model,
        stack_windows(ch, fit_sel),
        y[fit_sel].astype("float32"),
        stack_windows(ch, es_sel),
        y[es_sel].astype("float32"),
        epochs=15,
        lr=1.5e-3,
        bs=512,
        use_pos_weight=False,
        patience=4,
        verbose=verbose,
    )

    val_idx = contiguous_idx(times, val_mask & valid)
    test_idx = contiguous_idx(times, test_mask & valid)
    pv_raw = predict_dense(model, ch, val_idx)
    pt_raw = predict_dense(model, ch, test_idx)

    # Split val chronologically: first half fits Platt calibrator, second half selects threshold.
    mid = len(val_idx) // 2
    cal = models.fit_platt(pv_raw[:mid], y[val_idx[:mid]])
    pv_thr = models.apply_platt(cal, pv_raw[mid:])
    thr, _ = models.best_threshold(y[val_idx[mid:]], pv_thr)

    pt_cal = models.apply_platt(cal, pt_raw)
    metrics = models.score(
        y[test_idx], pt_cal, thr, times=times[test_idx], n_bootstrap=200
    )

    report = {
        "model": "causal_tcn_4ch",
        "target_class": f"{target_class}+",
        "target_event": "start_time",
        "in_channels": 4,
        "dilations": list(DILATIONS),
        "horizon_min": horizon,
        "window_min": W,
        "purge_days": purge_days,
        "split": split_info,
        "earlystop_auc": round(float(es_auc), 3),
        "n_train_windows": int(len(tr_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "test_positive_rate": round(float(y[test_idx].mean()), 5),
        "threshold": round(float(thr), 4),
        "metrics_test": metrics,
    }
    (cfg.paths["forecasting"] / "tcn_metrics.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print("\n=== CausalTCN (4-ch, 14-day purged, onset target) TEST METRICS ===")
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
