#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vesicle recovery time constant (tau_rec) sets the burst periodicity of the
excitatory-only LIF network.

The representative E-only LIF network (the Standard condition of
representative_network_and_sweeps.ipynb) is simulated with the release
probability fixed at U = 0.04 while the vesicle recovery time constant of the
recurrent E->E synapses is swept over tau_rec = 400, 800, ..., 2800 ms. All
other parameters are taken from the condition file.

Model summary (same network as in representative_network_and_sweeps.ipynb)
---------------------------------------------------------------------------
* 80 excitatory conductance-based LIF neurons (E_L = V_reset = -65 mV,
  V_th = -55 mV, tau_m = 20 ms, refractory period 2 ms), forward Euler with
  dt = 0.1 ms, 11.5 s per run; metrics use 1.5-11.5 s.
* Fixed random E->E connectivity, p = 0.2, no autapses (generator seed 3).
* Tsodyks-Markram short-term depression on every connection: at a presynaptic
  spike, s += U * r and r -> r * (1 - U); r recovers to 1 with tau_rec;
  s decays with tau_s = 3 ms; synaptic current g_E * s * (E_E - V), E_E = 0 mV.
* External Poisson input (rate ext_rate per neuron); each external spike adds
  the current g_E * (0.5 * U) * (E_E - V) for one time step.
* Background excitatory and inhibitory conductances follow independent
  Ornstein-Uhlenbeck processes (tau = 5 ms and 10 ms; mean bg_mu, s.d. bg_std;
  clipped at 0; reversal potentials 0 mV and -70 mV).
* The random-number generator is seeded from the ORIGINAL condition-file values
  (including the original tau_rec_E), so every tau_rec value receives exactly
  the same external and background noise realization.

Metrics (evaluation window 1.5-11.5 s)
--------------------------------------
* Bursts: 10-ms windows moved in 5-ms steps; a window with more than 80 network
  spikes is a burst candidate; overlapping/adjacent candidates are merged,
  merged events longer than 250 ms are discarded, and a burst is kept if its
  centre lies in the evaluation window.
* mean_burst_to_burst_interval: mean interval between consecutive burst
  centres (ms).
* mean_burst_frequency: number of bursts / 10 s (Hz).
* CV: coefficient of variation of the network spike count in
  non-overlapping 50-ms windows.
* Also stored in the CSV: mean burst duration, peak 100-ms network rate per
  neuron, firing rate within bursts, zero-lag spike correlation (5-ms bins),
  mean firing rate and the number of bursts.

Inputs
------
    ../parameters/lif_e_only_representative_sample000145.json

Outputs (default folder: outputs/tau_rec_sweep/ next to this file)
------------------------------------------------------------------
    metrics_vs_tau_rec_U0.04.csv                         all metrics for every tau_rec
    raster_rate_r_by_tau_rec_U0.04.svg                   raster (left) and population rate +
                                                         resource r(t) of one synapse (right);
                                                         one row per tau_rec in --raster_tau_rec_ms
    mean_burst_to_burst_interval_vs_tau_rec_U0.04.svg
    burst_frequency_vs_tau_rec_U0.04.svg
    CV_vs_tau_rec_U0.04.svg

By default the raster figure shows the rows for tau_rec = 800, 1600 and
2400 ms (--raster_tau_rec_ms). The original script drew all seven tau_rec
values in one figure; the rows are identical.

Usage
-----
    python tau_rec_sweep.py
    python tau_rec_sweep.py --n_jobs 7
    python tau_rec_sweep.py --raster_tau_rec_ms 400 800 1200 1600 2000 2400 2800

Runtime: about 15 s per tau_rec value on one CPU core (about 2 min in total
with --n_jobs 1, about 20 s with --n_jobs 7). Results do not depend on
--n_jobs. Memory: < 0.5 GB per process.
Dependencies: numpy, pandas, matplotlib.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
import numpy as np
import pandas as pd


# ============================================================
# Model constants
# ============================================================
SEED = 10000                # base seed combined with the condition values

N = 80                      # number of excitatory neurons
N0 = 80                     # reference network size for conductance scaling

T_ms = 11500.0              # simulated time (ms)
dt = 0.1                    # time step (ms)
T_steps = int(round(T_ms / dt))

t_start_ms = 1500.0         # evaluation window (ms)
t_end_ms = T_ms
cv_w = 50.0                 # CV window (ms)
moving = 50.0               # CV window step (ms)

p_conn = 0.20               # E->E connection probability
CONNECTIVITY_SEED = 3

# LIF neuron
EL = -65.0
Vreset = -65.0
tau_m = 20.0
refrac_ms = 2.0
Vth = -55.0

# Recurrent excitatory synapse
tau_s_E = 3.0
Erev_E = 0.0

# Background conductances (Ornstein-Uhlenbeck processes)
Erev_I_bg = -70.0
BG_EXC_SCALE = 1.0
BG_INH_SCALE = 1.0
BG_TAU_GE_MS = 5.0
BG_TAU_GI_MS = 10.0

# Zero-lag spike correlation
SYNC_BIN_MS = 5.0
SYNC_BINARY = True

# Burst detection
BURST_WINDOW_MS = 10.0
BURST_STEP_MS = 5.0
BURST_THRESHOLD_SPIKES = 80
BURST_MAX_DURATION_MS = 250.0

# Recording of the vesicle resource r(t)
N_TRACK_SYNAPSES = 5
TRACK_SYNAPSE_SEED = 0
R_RECORD_EVERY = 10          # record every 10 steps (1 ms)
REPRESENTATIVE_SYNAPSE_INDEX = 0

# Sweep settings
U_FIXED = 0.04
TAU_REC_E_LIST_MS = [400, 800, 1200, 1600, 2000, 2400, 2800]
RASTER_TAU_REC_MS = [800, 1600, 2400]   # rows shown in the raster figure

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONDITION_JSON = (
    SCRIPT_DIR.parent / "parameters" / "lif_e_only_representative_sample000145.json"
)
DEFAULT_OUT_DIR = SCRIPT_DIR / "outputs" / "tau_rec_sweep"


# ============================================================
# Condition and network
# ============================================================
@dataclass(frozen=True)
class Cond:
    """Network parameters of one random-search sample (condition file "params")."""

    sample_id: int
    g_E_base: float
    tau_rec_E: float
    ext_rate: float
    bg_mu: float
    bg_std: float


def _seed_from_cond(cond: Cond, base_seed: int = SEED) -> int:
    """Deterministic 32-bit seed derived from the condition values."""
    def q(x: float, scale: int) -> int:
        return int(round(float(x) * scale))

    vals = [
        int(base_seed),
        int(cond.sample_id),
        q(cond.g_E_base, 10**6),
        q(cond.tau_rec_E, 10**2),
        q(cond.ext_rate, 10**3),
        q(cond.bg_mu, 10**7),
        q(cond.bg_std, 10**7),
    ]

    x = 0
    for v in vals:
        x = (x * 1664525 + (v & 0xFFFFFFFF) + 1013904223) & 0xFFFFFFFF

    return int(x)


def load_condition_json(condition_json_path: str | Path) -> Cond:
    """Read the "params" block of a condition file."""
    with open(condition_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    p = data["params"]

    return Cond(
        sample_id=int(p["sample_id"]),
        g_E_base=float(p["g_E_base"]),
        tau_rec_E=float(p["tau_rec_E"]),
        ext_rate=float(p["ext_rate"]),
        bg_mu=float(p["bg_mu"]),
        bg_std=float(p["bg_std"]),
    )


def build_fixed_network() -> Tuple[np.ndarray, List[np.ndarray]]:
    """Fixed random connectivity. W[post, pre] is True if pre -> post exists."""
    rng_net = np.random.default_rng(CONNECTIVITY_SEED)
    W = rng_net.random((N, N)) < p_conn
    np.fill_diagonal(W, False)

    posts_of = [np.flatnonzero(W[:, j]) for j in range(N)]

    return W, posts_of


def choose_tracked_synapses(
    W: np.ndarray,
    n_track: int = N_TRACK_SYNAPSES,
    seed: int = TRACK_SYNAPSE_SEED,
) -> np.ndarray:
    """Pick n_track existing synapses whose resource r(t) is recorded.

    Returns an array of shape (n_track, 2); each row is [post, pre].
    """
    connected = np.argwhere(W)

    if connected.shape[0] == 0:
        raise RuntimeError("No connected synapses found in W.")

    k = min(int(n_track), int(connected.shape[0]))

    rng = np.random.default_rng(seed)
    sel = rng.choice(connected.shape[0], size=k, replace=False)

    tracked = connected[sel]
    tracked = tracked[np.lexsort((tracked[:, 1], tracked[:, 0]))]

    return tracked


# ============================================================
# Analysis functions
# ============================================================
def spike_times_to_binary(spike_times, T_ms: float, dt_ms: float) -> np.ndarray:
    """Convert per-neuron spike-time lists (ms) to a binary (N, T) uint8 matrix."""
    Nn = len(spike_times)
    n_bins = int(np.floor(T_ms / dt_ms))

    out = np.zeros((Nn, n_bins), dtype=np.uint8)

    for i, times in enumerate(spike_times):
        if times is None or len(times) == 0:
            continue

        t = np.asarray(times, dtype=float)
        mask = (t >= 0.0) & (t < T_ms)

        if not np.any(mask):
            continue

        idx = np.rint(t[mask] / dt_ms).astype(int)
        idx = np.clip(idx, 0, n_bins - 1)
        idx = np.unique(idx)

        out[i, idx] = 1

    return out


def evaluate_population_cv_from_spts(
    spts: np.ndarray,
    *,
    N_sel: int,
    dt_ms: float,
    t_start_ms: float,
    t_end_ms: float,
    cv_w_ms: float,
    moving_ms: float,
) -> Tuple[float, float]:
    """CV of the network spike count in sliding windows, and the mean firing rate.

    mean firing rate = total spikes / duration / N_sel (Hz per neuron).
    """
    spts = np.asarray(spts)

    if spts.ndim != 2:
        raise ValueError("spts must be 2D (N,T)")

    if N_sel <= 0 or N_sel > spts.shape[0]:
        return np.nan, 0.0

    start = int(round(t_start_ms / dt_ms))
    end = int(round(t_end_ms / dt_ms))

    start = max(0, min(spts.shape[1], start))
    end = max(0, min(spts.shape[1], end))

    if end <= start:
        return np.nan, 0.0

    pop = spts[:N_sel, start:end].sum(axis=0).astype(np.float64)

    dur_s = (end - start) * dt_ms * 1e-3
    if dur_s <= 0.0:
        return np.nan, 0.0

    total_spikes = float(pop.sum())
    rate_hz = total_spikes / (dur_s * float(N_sel))

    win = int(round(cv_w_ms / dt_ms))
    step = int(round(moving_ms / dt_ms))

    if win <= 0 or step <= 0 or pop.size < win:
        return np.nan, rate_hz

    starts = np.arange(0, pop.size - win + 1, step, dtype=int)

    if starts.size < 2:
        return np.nan, rate_hz

    csum = np.concatenate(([0.0], np.cumsum(pop)))
    win_sums = csum[starts + win] - csum[starts]

    m = float(win_sums.mean())

    if m <= 0.0:
        cv = 0.0
    else:
        cv = float(win_sums.std(ddof=0) / m)

    return cv, float(rate_hz)


def build_binned_spike_matrix(
    spk_times,
    neuron_indices,
    t_start_ms,
    t_end_ms,
    bin_ms: float = 5.0,
    binary: bool = True,
):
    """Spike counts (or binary occupancy) of each neuron in bins of bin_ms."""
    neuron_indices = np.asarray(neuron_indices, dtype=int)

    if t_end_ms <= t_start_ms or bin_ms <= 0:
        return np.empty((0, 0), dtype=float), np.empty(0), np.empty(0)

    edges = np.arange(t_start_ms, t_end_ms + bin_ms, bin_ms, dtype=float)

    if edges.size < 2:
        edges = np.array([t_start_ms, t_end_ms], dtype=float)

    if edges[-1] < t_end_ms:
        edges = np.append(edges, t_end_ms)

    nbins = len(edges) - 1
    X = np.zeros((len(neuron_indices), nbins), dtype=float)

    for row, idx in enumerate(neuron_indices):
        ts = np.asarray(spk_times[idx], dtype=float)

        if ts.size == 0:
            continue

        ts = ts[(ts >= t_start_ms) & (ts < t_end_ms)]

        if ts.size == 0:
            continue

        counts, _ = np.histogram(ts, bins=edges)

        if binary:
            X[row, :] = (counts > 0).astype(float)
        else:
            X[row, :] = counts.astype(float)

    centers = 0.5 * (edges[:-1] + edges[1:])

    return X, edges, centers


def mean_pairwise_zero_lag_corr(X):
    """Mean Pearson correlation over all pairs of non-silent rows of X."""
    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        return np.nan, 0

    keep = np.std(X, axis=1) > 0
    Xk = X[keep]

    if Xk.shape[0] < 2:
        return np.nan, int(Xk.shape[0])

    C = np.corrcoef(Xk)
    iu = np.triu_indices(C.shape[0], k=1)

    if len(iu[0]) == 0:
        return np.nan, int(Xk.shape[0])

    return float(np.nanmean(C[iu])), int(Xk.shape[0])


def detect_bursts(
    spikes,
    dt_ms: float = 0.1,
    window_ms: float = BURST_WINDOW_MS,
    moving_ms: float = BURST_STEP_MS,
    threshold: int = BURST_THRESHOLD_SPIKES,
    max_duration_ms: float | None = BURST_MAX_DURATION_MS,
):
    """Detect network bursts from the binary spike matrix.

    A window of window_ms (moved in steps of moving_ms) is a burst candidate if
    it contains more than `threshold` spikes of the whole network. Overlapping
    or adjacent candidates are merged, and merged events longer than
    max_duration_ms are discarded. Returns [[start_ms, end_ms], ...].
    """
    spikes = np.asarray(spikes, dtype=np.uint8)

    if spikes.ndim != 2:
        raise ValueError("spikes must be 2D (N,T).")

    _, Tn = spikes.shape

    win_bins = int(round(window_ms / dt_ms))
    step_bins = int(round(moving_ms / dt_ms))

    if win_bins <= 0 or step_bins <= 0:
        raise ValueError("window_ms and moving_ms must be > 0.")

    pop = spikes.sum(axis=0)

    raw = []

    for start in range(0, Tn - win_bins + 1, step_bins):
        end = start + win_bins

        if int(pop[start:end].sum()) > int(threshold):
            raw.append([start * dt_ms, end * dt_ms])

    if not raw:
        return []

    merged = [raw[0][:]]

    for s_ms, e_ms in raw[1:]:
        _, pe_ms = merged[-1]

        if s_ms <= pe_ms:
            merged[-1][1] = max(pe_ms, e_ms)
        else:
            merged.append([s_ms, e_ms])

    if max_duration_ms is not None:
        merged = [b for b in merged if (b[1] - b[0]) <= max_duration_ms]

    return merged


def filter_bursts_by_window(bursts, t_start_ms: float, t_end_ms: float):
    """Keep bursts whose centre lies in [t_start_ms, t_end_ms)."""
    if bursts is None or len(bursts) == 0:
        return []

    selected = []

    for b in bursts:
        s_ms, e_ms = float(b[0]), float(b[1])
        c_ms = 0.5 * (s_ms + e_ms)

        if (c_ms >= t_start_ms) and (c_ms < t_end_ms):
            selected.append([s_ms, e_ms])

    return selected


def burst_rate_frequency(bursts, t_start_ms: float, t_end_ms: float) -> float:
    """Burst occurrence rate (Hz) = number of bursts / evaluation duration."""
    dur_s = (float(t_end_ms) - float(t_start_ms)) * 1e-3

    if dur_s <= 0.0:
        return 0.0

    if bursts is None:
        return 0.0

    return float(len(bursts) / dur_s)


def mean_burst_to_burst_interval_ms(bursts) -> float:
    """Mean interval between consecutive burst centres (ms); NaN if < 2 bursts."""
    if bursts is None or len(bursts) < 2:
        return np.nan

    centers_ms = np.asarray(
        [0.5 * (float(b[0]) + float(b[1])) for b in bursts],
        dtype=float,
    )
    centers_ms.sort()

    intervals_ms = np.diff(centers_ms)
    intervals_ms = intervals_ms[np.isfinite(intervals_ms) & (intervals_ms > 0.0)]

    if intervals_ms.size == 0:
        return np.nan

    return float(np.mean(intervals_ms))


def burst_dur_freq(bursts, spts, dt_ms):
    """Mean burst duration (ms) and mean firing rate within bursts (Hz per active neuron).

    The second value is the firing rate inside bursts, not the burst
    occurrence rate; it is stored in the CSV for reference only.
    """
    if bursts is None or len(bursts) == 0:
        return 0.0, 0.0

    burst_durs = []
    burst_internal_firing_rates = []

    for burst in bursts:
        start_ms, end_ms = float(burst[0]), float(burst[1])

        start = int(round(start_ms / dt_ms))
        end = int(round(end_ms / dt_ms))

        if end <= start:
            continue

        dur_s = (end_ms - start_ms) * 1e-3

        if dur_s <= 0.0:
            continue

        burst_durs.append(end_ms - start_ms)

        burst_sps = np.sum(spts[:, start:end], axis=1)
        burst_N_active = int(np.sum(burst_sps > 0))

        if burst_N_active > 0:
            burst_internal_firing_rates.append(
                float(np.sum(burst_sps) / dur_s / burst_N_active)
            )

    if len(burst_durs) == 0:
        return 0.0, 0.0

    m_burst_dur = float(np.mean(burst_durs))

    if len(burst_internal_firing_rates) > 0:
        m_burst_internal_firing_rate = float(np.mean(burst_internal_firing_rates))
    else:
        m_burst_internal_firing_rate = 0.0

    return m_burst_dur, m_burst_internal_firing_rate


def max_population_rate(
    spts,
    dt_ms,
    window_ms: float = 100.0,
    step_ms: float = 1.0,
    t_start_ms: float = 0.0,
    t_end_ms=None,
) -> float:
    """Peak network spike rate (spikes/s, not divided by N) in sliding windows."""
    spts = np.asarray(spts)
    if spts.ndim != 2:
        raise ValueError(f"spts must be 2D. got shape={spts.shape}")

    _, Tn = spts.shape

    start_idx = int(round(t_start_ms / dt_ms))
    end_idx = int(round(t_end_ms / dt_ms)) if t_end_ms is not None else Tn

    start_idx = max(0, min(Tn, start_idx))
    end_idx = max(0, min(Tn, end_idx))

    if end_idx <= start_idx:
        raise ValueError("t_end_ms must be > t_start_ms.")

    w = int(round(window_ms / dt_ms))
    step = int(round(step_ms / dt_ms))

    if w <= 0 or step <= 0:
        raise ValueError("window_ms/step_ms too small.")

    pop_spikes = spts[:, start_idx:end_idx].sum(axis=0).astype(np.int64)
    L = pop_spikes.size

    if L < w:
        raise ValueError(f"segment too short: L={L}, window={w}")

    cs = np.concatenate(([0], np.cumsum(pop_spikes, dtype=np.int64)))
    counts = cs[w:] - cs[:-w]
    counts = counts[::step]

    rate_total = counts / (window_ms * 1e-3)

    return float(rate_total[int(np.argmax(rate_total))])


def population_rate_series_binned(
    spike_times,
    N_neurons: int,
    t_start_ms: float,
    t_end_ms: float,
    bin_ms: float = 5.0,
    normalize_by_neuron: bool = True,
):
    """Network firing rate in fixed bins.

    normalize_by_neuron=True: spikes per bin / N / bin width (Hz per neuron);
    otherwise spikes per bin / bin width (spikes/s).
    """
    arrs = []
    for ts in spike_times:
        ts = np.asarray(ts, dtype=float)
        if ts.size == 0:
            continue
        ts = ts[ts >= t_start_ms]
        ts = ts[ts < t_end_ms]
        if ts.size > 0:
            arrs.append(ts)

    if len(arrs) == 0:
        all_ts = np.empty(0, dtype=float)
    else:
        all_ts = np.concatenate(arrs)
        all_ts.sort()

    if t_end_ms <= t_start_ms or bin_ms <= 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    edges = np.arange(t_start_ms, t_end_ms + bin_ms, bin_ms, dtype=float)

    if edges.size < 2:
        edges = np.array([t_start_ms, t_end_ms], dtype=float)

    if edges[-1] < t_end_ms:
        edges = np.append(edges, t_end_ms)

    counts, _ = np.histogram(all_ts, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])

    rate = counts.astype(float) / (bin_ms * 1e-3)

    if normalize_by_neuron:
        if N_neurons <= 0:
            rate[:] = np.nan
        else:
            rate = rate / float(N_neurons)

    return centers, rate


# ============================================================
# Simulation
# ============================================================
def simulate_network(
    cond: Cond,
    Uex: float,
    W: np.ndarray,
    posts_of: List[np.ndarray],
    tracked_synapses: np.ndarray,
    tau_rec_E: float,
    r_record_every: int = R_RECORD_EVERY,
) -> Dict[str, Any]:
    """Simulate the E-only LIF network for one (U, tau_rec) and compute its metrics.

    The random-number generator is seeded from the condition values in `cond`
    (which keep the original tau_rec_E), so all tau_rec values share the same
    external and background noise. `tracked_synapses` has rows [post, pre].
    """
    rng = np.random.default_rng(_seed_from_cond(cond))

    tau_rec_E_used = float(tau_rec_E)

    # Conductances are scaled by (N0 - 1) / (N - 1); the factor is 1 for N = N0 = 80.
    g_E_eff = float(cond.g_E_base) * (N0 - 1) / max(1, (N - 1))

    mu_base = float(cond.bg_mu) * (N0 - 1) / max(1, (N - 1))
    std_base = float(cond.bg_std) * (N0 - 1) / max(1, (N - 1))

    # Background Ornstein-Uhlenbeck conductances (exact discretization).
    alpha_ge = np.float32(np.exp(-dt / BG_TAU_GE_MS))
    alpha_gi = np.float32(np.exp(-dt / BG_TAU_GI_MS))

    sqrt_one_minus_a2_ge = np.float32(np.sqrt(max(0.0, 1.0 - float(alpha_ge) ** 2)))
    sqrt_one_minus_a2_gi = np.float32(np.sqrt(max(0.0, 1.0 - float(alpha_gi) ** 2)))

    mu_ge = np.full(N, BG_EXC_SCALE * mu_base, dtype=np.float32)
    std_ge = np.full(N, BG_EXC_SCALE * std_base, dtype=np.float32)

    mu_gi = np.full(N, BG_INH_SCALE * mu_base, dtype=np.float32)
    std_gi = np.full(N, BG_INH_SCALE * std_base, dtype=np.float32)

    step_ge = std_ge * sqrt_one_minus_a2_ge
    step_gi = std_gi * sqrt_one_minus_a2_gi

    ErevE_f32 = np.float32(Erev_E)
    ErevI_f32 = np.float32(Erev_I_bg)

    USE_col = np.full(N, Uex, dtype=np.float32)
    tau_rec_col = np.full(N, tau_rec_E_used, dtype=np.float32)
    tau_s_col = np.full(N, tau_s_E, dtype=np.float32)
    g_col = np.full(N, g_E_eff, dtype=np.float32)
    Erev_col = np.full(N, Erev_E, dtype=np.float32)

    V = np.full(N, EL, dtype=np.float32)

    refrac_count = np.zeros(N, dtype=np.int32)
    refrac_steps = int(round(refrac_ms / dt))

    # Per-synapse state, indexed [post, pre]: available resource r,
    # release probability u (constant: no facilitation) and gating variable s.
    r = np.ones((N, N), dtype=np.float32)
    u = np.broadcast_to(USE_col[None, :], (N, N)).copy()
    s = np.zeros((N, N), dtype=np.float32)

    spike_times = [[] for _ in range(N)]

    p_ext = np.full(N, cond.ext_rate * (dt * 1e-3), dtype=np.float32)

    spiked_prev = np.zeros(N, dtype=bool)

    dt_over_tau_rec = (dt / tau_rec_col).astype(np.float32)
    dt_over_tau_s = (dt / tau_s_col).astype(np.float32)

    # Background conductances start from their stationary distribution.
    gE_bg = mu_ge + std_ge * rng.standard_normal(N).astype(np.float32)
    gI_bg = mu_gi + std_gi * rng.standard_normal(N).astype(np.float32)
    gE_bg = np.maximum(gE_bg, 0.0)
    gI_bg = np.maximum(gI_bg, 0.0)

    # r(t) recording of the tracked synapses
    k_track = tracked_synapses.shape[0]
    r_times = [0.0]
    r_trace_list = [[] for _ in range(k_track)]

    for kk, (post_idx, pre_idx) in enumerate(tracked_synapses):
        r_trace_list[kk].append(float(r[post_idx, pre_idx]))

    for t in range(1, T_steps):
        # Recovery of the vesicle resource and decay of the gating variable.
        r += (1.0 - r) * dt_over_tau_rec[None, :]
        s -= s * dt_over_tau_s[None, :]

        ext_spike = rng.random(N) < p_ext

        # Release at the synapses of neurons that spiked in the previous step.
        pres = np.flatnonzero(spiked_prev)

        for j in pres:
            posts = posts_of[j]

            if posts.size == 0:
                continue

            u_minus = u[posts, j]
            r_minus = r[posts, j]

            release_amount = u_minus * r_minus

            s[posts, j] += release_amount
            r[posts, j] = r_minus * (1.0 - u_minus)

        gs = s * g_col[None, :]
        sum_gs = gs.sum(axis=1)
        sum_gsE = (gs * Erev_col[None, :]).sum(axis=1)

        Isyn = sum_gsE - V * sum_gs

        # External Poisson input.
        if np.any(ext_spike):
            release_ext = 0.5 * float(Uex)
            Isyn += (
                g_E_eff
                * release_ext
                * (Erev_E - V)
                * ext_spike.astype(np.float32)
            )

        # Background conductances.
        z = rng.standard_normal(N).astype(np.float32)
        gE_bg = mu_ge + alpha_ge * (gE_bg - mu_ge) + step_ge * z
        gE_bg = np.maximum(gE_bg, 0.0)

        z = rng.standard_normal(N).astype(np.float32)
        gI_bg = mu_gi + alpha_gi * (gI_bg - mu_gi) + step_gi * z
        gI_bg = np.maximum(gI_bg, 0.0)

        Isyn += (
            gE_bg * (ErevE_f32 - V)
            + gI_bg * (ErevI_f32 - V)
        )

        # Membrane update with absolute refractoriness.
        dV = ((EL - V) / tau_m + Isyn) * dt

        active = refrac_count == 0

        V[active] += dV[active]
        V[~active] = Vreset

        refrac_count[~active] -= 1

        spiked = (V >= Vth) & (refrac_count == 0)

        if np.any(spiked):
            V[spiked] = Vreset
            refrac_count[spiked] = refrac_steps

            t_ms_now = t * dt

            for n_idx in np.flatnonzero(spiked):
                spike_times[n_idx].append(t_ms_now)

        spiked_prev = spiked

        if (t % r_record_every) == 0:
            r_times.append(t * dt)

            for kk, (post_idx, pre_idx) in enumerate(tracked_synapses):
                r_trace_list[kk].append(float(r[post_idx, pre_idx]))

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------
    spts = spike_times_to_binary(spike_times, T_ms=T_ms, dt_ms=dt)

    cv_pop, rate_hz = evaluate_population_cv_from_spts(
        spts,
        N_sel=N,
        dt_ms=dt,
        t_start_ms=t_start_ms,
        t_end_ms=t_end_ms,
        cv_w_ms=cv_w,
        moving_ms=moving,
    )

    Xsync, _, _ = build_binned_spike_matrix(
        spk_times=spike_times,
        neuron_indices=np.arange(N, dtype=int),
        t_start_ms=t_start_ms,
        t_end_ms=t_end_ms,
        bin_ms=SYNC_BIN_MS,
        binary=SYNC_BINARY,
    )

    sync_corr, n_valid_sync = mean_pairwise_zero_lag_corr(Xsync)

    bursts_all = detect_bursts(spts, dt_ms=dt)

    # Only bursts inside the evaluation window enter the metrics.
    bursts = filter_bursts_by_window(bursts_all, t_start_ms=t_start_ms, t_end_ms=t_end_ms)

    mean_burst_duration, burst_internal_firing_rate = burst_dur_freq(bursts, spts, dt)

    mean_burst_frequency = burst_rate_frequency(bursts, t_start_ms=t_start_ms, t_end_ms=t_end_ms)

    mean_burst_to_burst_interval = mean_burst_to_burst_interval_ms(bursts)

    # Peak network rate in 100-ms windows, divided by N (Hz per neuron).
    max_frequency = max_population_rate(
        spts,
        dt_ms=dt,
        window_ms=100.0,
        step_ms=1.0,
        t_start_ms=t_start_ms,
        t_end_ms=t_end_ms,
    ) / float(N)

    return {
        "Uex": float(Uex),
        "tau_rec_E": float(tau_rec_E_used),
        "mean_burst_duration": float(mean_burst_duration),
        "mean_burst_frequency": float(mean_burst_frequency),
        "mean_burst_to_burst_interval": (
            float(mean_burst_to_burst_interval)
            if np.isfinite(mean_burst_to_burst_interval)
            else np.nan
        ),
        "max_frequency": float(max_frequency),
        "burst_internal_firing_rate": float(burst_internal_firing_rate),
        "CV": float(cv_pop) if np.isfinite(cv_pop) else np.nan,
        "sync_corr": float(sync_corr) if np.isfinite(sync_corr) else np.nan,
        "mean_firing_rate": float(rate_hz),
        "sync_n_valid": int(n_valid_sync),
        "n_bursts": int(len(bursts)),
        "spike_times": spike_times,
        "r_times": np.asarray(r_times, dtype=float),
        "r_trace": np.asarray(r_trace_list, dtype=float),
        "tracked_synapses": tracked_synapses.copy(),
        "bursts": bursts,
    }


CSV_COLUMNS = [
    "tau_rec_E",
    "Uex",
    "mean_burst_to_burst_interval",
    "mean_burst_duration",
    "mean_burst_frequency",
    "max_frequency",
    "burst_internal_firing_rate",
    "CV",
    "sync_corr",
    "mean_firing_rate",
    "sync_n_valid",
    "n_bursts",
]


def _simulate_task(task: Tuple[Cond, float, float, np.ndarray, List[np.ndarray], np.ndarray]):
    cond, Uex, tau_rec_E, W, posts_of, tracked = task
    print(f"Running U={Uex:.3f}, tau_rec_E={tau_rec_E:.1f} ms ...", flush=True)
    return simulate_network(cond, Uex, W, posts_of, tracked, tau_rec_E=tau_rec_E)


def run_tau_rec_sweep(
    condition_json_path: str | Path,
    tau_rec_E_list: Sequence[float] = TAU_REC_E_LIST_MS,
    Uex_fixed: float = U_FIXED,
    n_jobs: int = 1,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], np.ndarray]:
    """Run the network for every tau_rec_E with U fixed.

    Only tau_rec_E is changed; all other parameters (and the noise seed) come
    from the condition file. Returns the metrics table (sorted by tau_rec_E),
    the per-run results (same order) and the tracked synapses.
    """
    cond = load_condition_json(condition_json_path)

    print("Loaded condition:", cond)
    print(f"Fixed U = {Uex_fixed}")
    print(f"tau_rec_E sweep [ms] = {list(tau_rec_E_list)}")
    print(
        f"NOTE: the condition-file tau_rec_E = {cond.tau_rec_E:.6g} ms is replaced "
        "inside the simulation only (it still enters the noise seed)."
    )

    W, posts_of = build_fixed_network()
    tracked_synapses = choose_tracked_synapses(W)

    print("Tracked synapses (post, pre):", tracked_synapses.tolist())
    print(
        "Representative synapse (post, pre):",
        tracked_synapses[REPRESENTATIVE_SYNAPSE_INDEX].tolist(),
    )

    tasks = [
        (cond, float(Uex_fixed), float(tau), W, posts_of, tracked_synapses)
        for tau in tau_rec_E_list
    ]

    if int(n_jobs) > 1:
        with ProcessPoolExecutor(max_workers=int(n_jobs)) as pool:
            results = list(pool.map(_simulate_task, tasks))
    else:
        results = [_simulate_task(task) for task in tasks]

    order = np.argsort([res["tau_rec_E"] for res in results], kind="stable")
    results = [results[i] for i in order]

    df = pd.DataFrame([{col: res[col] for col in CSV_COLUMNS} for res in results])

    return df, results, tracked_synapses


# ============================================================
# Plotting
# ============================================================
def plot_raster_rate_r_by_tau_rec_E(
    results_by_tau: List[Dict[str, Any]],
    tracked_synapses: np.ndarray,
    out_path: Path,
    representative_synapse_index: int = REPRESENTATIVE_SYNAPSE_INDEX,
    raster_tlim_ms: Tuple[float, float] = (1500.0, 6500.0),
    combined_tlim_ms: Tuple[float, float] = (1500.0, 6500.0),
    rate_bin_ms: float = 20.0,
) -> None:
    """Raster figure: one row per tau_rec.

    Left: spike raster. Right: population mean rate (blue, Hz per neuron in
    rate_bin_ms bins) and the resource r(t) of one recorded synapse (orange).
    """
    n_tau = len(results_by_tau)

    if n_tau == 0:
        raise RuntimeError("results_by_tau is empty.")

    rep_idx = int(np.clip(representative_synapse_index, 0, tracked_synapses.shape[0] - 1))
    rep_post, rep_pre = tracked_synapses[rep_idx]

    fig = plt.figure(figsize=(16, 4.4 * n_tau))
    outer = gridspec.GridSpec(n_tau, 2, width_ratios=[1.0, 1.15], wspace=0.30, hspace=0.42)

    for i, res in enumerate(results_by_tau):
        tau_rec_E = float(res["tau_rec_E"])
        Uex = float(res["Uex"])
        spike_times = res["spike_times"]

        t_ms_r = np.asarray(res["r_times"], dtype=float)
        r_trace = np.asarray(res["r_trace"], dtype=float)

        # Left: raster
        ax_raster = fig.add_subplot(outer[i, 0])
        t0_ras, t1_ras = raster_tlim_ms

        for n_idx in range(len(spike_times)):
            st = np.asarray(spike_times[n_idx], dtype=float)
            if st.size == 0:
                continue

            st = st[(st >= t0_ras) & (st <= t1_ras)]
            if st.size > 0:
                ax_raster.vlines(st, n_idx, n_idx + 0.8, color="tab:blue", lw=0.5, rasterized=True)

        ax_raster.set_xlim(t0_ras, t1_ras)
        ax_raster.set_ylim(0, N)
        ax_raster.set_ylabel("neuron")
        ax_raster.set_xlabel("time (ms)")
        ax_raster.set_title(f"tau_rec_E={tau_rec_E:.0f} ms, U={Uex:.3f}: raster", pad=10)

        # Right: firing rate + r(t)
        ax_rate = fig.add_subplot(outer[i, 1])
        ax_r = ax_rate.twinx()

        t0_c, t1_c = combined_tlim_ms

        t_rate, y_rate = population_rate_series_binned(
            spike_times=spike_times,
            N_neurons=N,
            t_start_ms=t0_c,
            t_end_ms=t1_c,
            bin_ms=rate_bin_ms,
            normalize_by_neuron=True,
        )

        if y_rate.size > 0:
            ax_rate.step(
                t_rate,
                y_rate,
                where="mid",
                lw=1.4,
                label=f"pop mean rate ({rate_bin_ms:.0f} ms bin)",
            )

        if r_trace.size > 0 and t_ms_r.size > 0:
            mask_r = (t_ms_r >= t0_c) & (t_ms_r <= t1_c)
            if np.any(mask_r):
                ax_r.plot(t_ms_r[mask_r], r_trace[rep_idx, mask_r], lw=1.2, c="tab:orange")

        ax_rate.set_xlim(t0_c, t1_c)
        ax_rate.set_ylim(-8, 200)
        ax_rate.set_xlabel("time (ms)")
        ax_rate.set_ylabel(f"population mean rate (Hz/neuron, {rate_bin_ms:.0f} ms bin)")

        ax_r.set_ylabel(f"r({rep_post},{rep_pre})")
        ax_r.set_ylim(-0.02, 1.02)

        ax_rate.set_title(f"tau_rec_E={tau_rec_E:.0f} ms, U={Uex:.3f}: firing rate + r(t)", pad=10)

    fig.suptitle(
        f"U fixed; representative synapse = tracked_synapses[{rep_idx}] "
        f"= ({rep_post}, {rep_pre})",
        y=0.998,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.992])

    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"saved: {out_path}")


def plot_mean_burst_to_burst_interval_vs_tau_rec_E(df: pd.DataFrame, Uex_fixed: float, out_path: Path) -> None:
    """Mean burst-to-burst interval vs tau_rec."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    ax.plot(df["tau_rec_E"], df["mean_burst_to_burst_interval"], marker="o", lw=1.5)
    ax.set_xlabel("tau_rec_E (ms)")
    ax.set_ylabel("mean burst-to-burst interval (ms)")
    ax.set_title(f"Mean burst-to-burst interval vs tau_rec_E (U={Uex_fixed:.3f})")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"saved: {out_path}")


def plot_metric_vs_tau_rec_E(
    df: pd.DataFrame,
    col: str,
    ylabel: str,
    title_label: str,
    Uex_fixed: float,
    out_path: Path,
) -> None:
    """One metric vs tau_rec."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    x = np.asarray(df["tau_rec_E"], dtype=float)
    y = np.asarray(df[col], dtype=float)

    ax.plot(x, y, marker="o", lw=1.5)
    ax.set_xlabel("tau_rec_E (ms)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title_label} vs tau_rec_E (U={Uex_fixed:.3f})")
    ax.grid(True, alpha=0.3)

    # Show the simulated tau_rec values as x ticks.
    if x.size > 0:
        ax.set_xticks(x)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out_path}")


# Metrics plotted against tau_rec besides the burst-to-burst interval:
# (column, y label, title label, file-name suffix)
TAU_REC_METRICS = [
    ("mean_burst_frequency", "burst occurrence frequency (Hz)", "Burst frequency", "burst_frequency"),
    ("CV", "CV", "Population firing CV", "CV"),
]


# ============================================================
# Main
# ============================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="tau_rec sweep of the E-only LIF network at fixed U."
    )
    parser.add_argument("--condition_json", type=Path, default=DEFAULT_CONDITION_JSON,
                        help="Condition file of the representative network "
                        "(default: ../parameters/lif_e_only_representative_sample000145.json).")
    parser.add_argument("--U", type=float, default=U_FIXED,
                        help="Release probability U of the E->E synapses (default: 0.04).")
    parser.add_argument("--tau_rec_ms", type=float, nargs="+", default=TAU_REC_E_LIST_MS,
                        help="tau_rec values in ms (default: 400 800 1200 1600 2000 2400 2800).")
    parser.add_argument("--raster_tau_rec_ms", type=float, nargs="+", default=RASTER_TAU_REC_MS,
                        help="tau_rec values drawn in the raster/rate figure (default: 800 1600 2400).")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Output folder (default: outputs/tau_rec_sweep).")
    parser.add_argument("--n_jobs", type=int, default=1,
                        help="Number of parallel processes (one per tau_rec value; default: 1).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"U{args.U:g}"

    df, results, tracked_synapses = run_tau_rec_sweep(
        args.condition_json,
        tau_rec_E_list=args.tau_rec_ms,
        Uex_fixed=args.U,
        n_jobs=args.n_jobs,
    )

    csv_path = out_dir / f"metrics_vs_tau_rec_{tag}.csv"
    df.to_csv(csv_path, index=False)
    print(f"saved: {csv_path}")
    print(df)

    raster_results = [
        res for res in results
        if np.any(np.isclose(res["tau_rec_E"], np.asarray(args.raster_tau_rec_ms, dtype=float)))
    ]
    if len(raster_results) != len(args.raster_tau_rec_ms):
        raise ValueError("Every --raster_tau_rec_ms value must also be in --tau_rec_ms.")

    plot_raster_rate_r_by_tau_rec_E(
        raster_results,
        tracked_synapses,
        out_path=out_dir / f"raster_rate_r_by_tau_rec_{tag}.svg",
    )

    plot_mean_burst_to_burst_interval_vs_tau_rec_E(
        df,
        Uex_fixed=float(args.U),
        out_path=out_dir / f"mean_burst_to_burst_interval_vs_tau_rec_{tag}.svg",
    )

    for col, ylabel, title_label, suffix in TAU_REC_METRICS:
        plot_metric_vs_tau_rec_E(
            df,
            col=col,
            ylabel=ylabel,
            title_label=title_label,
            Uex_fixed=float(args.U),
            out_path=out_dir / f"{suffix}_vs_tau_rec_{tag}.svg",
        )

    print("tracked_synapses:", tracked_synapses.tolist())


if __name__ == "__main__":
    main()
