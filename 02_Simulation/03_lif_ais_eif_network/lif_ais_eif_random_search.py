#!/usr/bin/env python3
"""
Random parameter search in the excitatory-only LIF network with an effective
axon-initial-segment (AIS) spike-initiation term (EIF) and short-term synaptic
depression.

For every randomly sampled parameter set the network is simulated for seven values of
the AIS spike-initiation scaling alpha_AIS (the success factor "a" of the mean-field model
in ../01_mean_field/mean_field_with_success_factor.py):
    alpha_AIS = 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9
A parameter set is a "hit" when, as alpha_AIS increases, the population spike-count CV
decreases monotonically over a contiguous segment that contains a synchronous point
followed by a desynchronous point (criteria below). The representative parameter set
(sample 580 of master seed 1, ../parameters/lif_ais_eif_representative_sample000580.json)
is one of these hits.

Network model
-------------
* N = 80 excitatory LIF neurons, recurrent E->E connections with probability 0.2
  (no autapses). The connectivity is the same for every parameter set
  (numpy default_rng(3)).
* Membrane (dt = 0.1 ms, 11.5 s):
      dV/dt = (E_L - V)/tau_m + I_syn
              + alpha_AIS * (DeltaT_AIS/tau_m) * exp((V - VT_AIS)/DeltaT_AIS)
  E_L = V_reset = -65 mV, tau_m = 20 ms, refractory period 2 ms, VT_AIS = -55 mV,
  DeltaT_AIS = 2 mV, spike cut-off -30 mV. The exponent is clipped to [-50, 20].
  alpha_AIS is a phenomenological scaling of the effective excitability of spike
  initiation at the AIS (not an explicit soma-AIS two-compartment model).
* Recurrent synapses: conductance-based (E_E = 0 mV, tau_s = 3 ms), Tsodyks-Markram
  short-term depression without facilitation, deterministic release:
      on a presynaptic spike (arriving after a one-step delay):
          s += U * r ;  r <- r * (1 - U)
      between spikes:  dr/dt = (1 - r)/tau_rec_E,  ds/dt = -s/tau_s.
  Synaptic conductance g_E = g_E_base * (N0 - 1)/(N - 1) with N0 = N = 80.
* External Poisson input (rate ext_rate per neuron) injected as an excitatory
  conductance pulse g_E * 0.5 * U * (E_E - V).
* Background conductances: independent Ornstein-Uhlenbeck processes per neuron,
  excitatory (tau 5 ms, E = 0 mV) and inhibitory (tau 10 ms, E = -70 mV), both with
  mean bg_mu and standard deviation bg_std, initialised from the stationary
  distribution and clipped at zero.
* Noise: one random stream per parameter set (seed derived from the master seed and the
  parameter values); the same stream is reused for every alpha_AIS value
  ("common random numbers", COMMON_NOISE_ACROSS_AIS = True).

Sampled parameters (300,000 sets per master seed; uniform unless stated)
------------------------------------------------------------------------
g_E_base 0.05-4.0, tau_rec_E 200-5000 ms, U_E 0.01-0.70 (log-uniform),
ext_rate 0.5-25 Hz, bg_mu 0.0002-0.03, bg_std uniform in
[min(0.0001, s_max), s_max] with s_max = min(0.03, 20 * bg_mu).

Metrics (analysis window 1.5-11.5 s) and hit criteria
-----------------------------------------------------
* CV: coefficient of variation of the population spike count in 50-ms windows
  (50-ms step). CV0 = 1/sqrt(N * rate * 0.05 s) (independent Poisson reference).
* sync_corr: mean pairwise zero-lag Pearson correlation of binary spike trains in
  5-ms bins.
* synchronous ("hi_hit"):    CV >= 1.8 * CV0 and sync_corr >= 0.15
  desynchronous ("lo_hit"):  CV <= 1.3 * CV0 and sync_corr <= 0.05
  valid point: finite CV, CV0, sync_corr and rate >= 0.1 Hz.
* hit: a contiguous alpha_AIS segment of valid points in which CV decreases by at least
  0.01 at every step, containing a synchronous point followed (at larger alpha_AIS) by a
  desynchronous point; the segment with the largest CV drop is reported.
* Also recorded (not used for the hit decision): oscillation frequency of the 5-ms
  population rate, mean firing rate, maximum 100-ms population rate, mean burst
  duration and within-burst firing frequency.

Outputs (default: ./outputs/random_search_ais_eif/seed_<seed>/)
--------------------------------------------------------------
csv/<sample prefix>_cc.csv        metrics for every alpha_AIS value
csv/<sample prefix>_meta.json     status, parameters and hit summary
pdf/<sample prefix>_raster.pdf    raster plot for every alpha_AIS value
hits/sample<id>/                  copies of the CSV/PDF and condition.json for hits
all_samples_summary.csv, hits_summary.csv
(When --sample-ids is given, the summaries are written as *_subset.csv.)

Usage
-----
    python3 lif_ais_eif_random_search.py 1                   # full search, master seed 1
    python3 lif_ais_eif_random_search.py 1 --sample-ids 580  # re-run the representative sample
    python3 lif_ais_eif_random_search.py 1 --n-samples 1000 --n-proc 8

The published search used master seed 1 and 15 processes.
Runtime: about 3 min per parameter set on one CPU core (7 simulations of 11.5 s);
--sample-ids re-runs individual parameter sets.
Dependencies: numpy, scipy, pandas, matplotlib (tested with Python 3.8, numpy 1.22,
scipy 1.8, pandas 1.5, matplotlib 3.7).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import traceback
import warnings
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.signal import find_peaks, peak_widths, welch  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "outputs" / "random_search_ais_eif"

# ============================================================
# Network and simulation settings
# ============================================================
N = 80  # excitatory neurons only
N0 = 80  # reference size for the conductance scaling (N0 - 1)/(N - 1)

T_ms = 11500.0
dt = 0.1
T_steps = int(round(T_ms / dt))

# Analysis window for CV, CV0 and sync_corr
t_start_ms = 1500.0
t_end_ms = T_ms
cv_w = 50.0  # CV window (ms)
moving = 50.0  # CV window step (ms)

p_conn = 0.20  # recurrent E->E connection probability
NETWORK_SEED = 3  # the connectivity is identical for all parameter sets

# Membrane and effective AIS spike initiation (EIF term)
EL = -65.0
Vreset = -65.0
tau_m = 20.0
refrac_ms = 2.0

VT_AIS = -55.0
DeltaT_AIS = 2.0
Vspike_cutoff = -30.0

# Clip the exponent to avoid overflow / one-step overshoot
EIF_EXP_CLIP_MIN = -50.0
EIF_EXP_CLIP_MAX = 20.0

# AIS excitability sweep (ascending)
ALPHA_AIS_VALUES = [0.05, 0.10, 0.20, 0.3, 0.50, 0.7, 0.9]

# Reuse the same external-Poisson / OU noise stream for every alpha_AIS value
COMMON_NOISE_ACROSS_AIS = True

# Excitatory synapses (depression only: no facilitation, deterministic release)
tau_s_E = 3.0
Erev_E = 0.0

# Reversal potential of the inhibitory background conductance
Erev_I_bg = -70.0

# Scaling of the background conductances
BG_EXC_SCALE = 1.0
BG_INH_SCALE = 1.0


# ============================================================
# Search configuration
# ============================================================
@dataclass(frozen=True)
class ParamRange:
    g_E_min: float = 0.05
    g_E_max: float = 4.0

    tau_rec_E_min: float = 200.0
    tau_rec_E_max: float = 5000.0

    # U is fixed within a parameter set (alpha_AIS is swept) and sampled across sets
    U_E_min: float = 0.01
    U_E_max: float = 0.70

    ext_rate_min: float = 0.5
    ext_rate_max: float = 25.0

    bg_mu_min: float = 0.0002
    bg_mu_max: float = 0.03

    bg_std_min: float = 0.0001
    bg_std_max: float = 0.03

    max_std_to_mu_ratio: float = 20.0


# ============================================================
# Hit criteria (CV relative to CV0 AND sync_corr)
# ============================================================
@dataclass(frozen=True)
class HitCriterion:
    indicator: str = "cv"
    rate_indicator: str = "rate_hz"
    cv0_indicator: str = "cv0"
    ratio_indicator: str = "cv_ratio"

    sync_indicator: str = "sync_corr"
    sync_hi_hit_indicator: str = "sync_hi_hit"
    sync_lo_hit_indicator: str = "sync_lo_hit"

    hi_hit_indicator: str = "hi_hit"
    lo_hit_indicator: str = "lo_hit"

    # Dynamic CV thresholds: CV0 = 1/sqrt(N * rate_hz * (cv_w_ms/1000))
    sync_factor: float = 1.8
    desync_factor: float = 1.3

    # Fixed sync_corr thresholds
    sync_corr_hi: float = 0.15
    sync_corr_lo: float = 0.05

    decrease_eps: float = 0.01
    min_rate_hz: float = 0.1
    require_monotonic_cv_drop: bool = True


HIT_CFG = HitCriterion()

# sync_corr settings
SYNC_BIN_MS = 5.0
SYNC_BINARY = True
SYNC_ON_POPULATION = "E"  # E-only network: identical to using all neurons


# ============================================================
# Background Ornstein-Uhlenbeck conductances
# ============================================================
@dataclass(frozen=True)
class BGConductanceOUConfig:
    tau_ge_ms: float = 5.0
    tau_gi_ms: float = 10.0
    # Fixed choices used throughout: stationary initial values, conductances clipped at
    # zero, no noise component shared across neurons.


BG_OU_CFG = BGConductanceOUConfig()

# Oscillation-frequency detection ("very_loose" profile of the original search code).
# The frequency is recorded but NOT used for the hit decision.
OSC_DETECTION_CFG = dict(
    last_seconds=10.0,
    min_peaks=2,
    amp_thr_abs=0.10,
    amp_thr_rel=0.02,
    snr_db_thr=-8.0,
    fmin=0.1,
    fmax=80.0,
    q_min=0.0,
    acf_peak_thr=0.03,
    smooth_ms=50.0,
)


# ============================================================
# Parameter sets
# ============================================================
@dataclass(frozen=True)
class Cond:
    sample_id: int
    g_E_base: float
    tau_rec_E: float
    U_E: float
    ext_rate: float
    bg_mu: float
    bg_std: float


@dataclass(frozen=True)
class RunContext:
    """Per-run settings passed to the worker processes."""

    seed: int
    csv_dir: Path
    pdf_dir: Path
    hit_dir: Path
    overwrite: bool


def _seed_from_cond(cond: Cond, base_seed: int) -> int:
    """Deterministic 32-bit noise seed from the master seed and the parameter values."""

    def q(x: float, scale: int) -> int:
        return int(round(float(x) * scale))

    vals = [
        int(base_seed),
        int(cond.sample_id),
        q(cond.g_E_base, 10**6),
        q(cond.tau_rec_E, 10**2),
        q(cond.U_E, 10**6),
        q(cond.ext_rate, 10**3),
        q(cond.bg_mu, 10**7),
        q(cond.bg_std, 10**7),
    ]
    x = 0
    for v in vals:
        x = (x * 1664525 + (v & 0xFFFFFFFF) + 1013904223) & 0xFFFFFFFF
    return int(x)


def sample_random_conditions(master_seed: int, n_samples: int, pr: ParamRange) -> List[Cond]:
    """Draw the random parameter sets (the draw order defines the sample ids)."""
    rng = np.random.default_rng(master_seed)
    conds: List[Cond] = []

    for sample_id in range(n_samples):
        mu = float(rng.uniform(pr.bg_mu_min, pr.bg_mu_max))
        std_hi = min(pr.bg_std_max, pr.max_std_to_mu_ratio * mu)
        std_lo = min(pr.bg_std_min, std_hi)
        if std_hi <= 0:
            std = 0.0
        elif std_hi <= std_lo:
            std = float(std_hi)
        else:
            std = float(rng.uniform(std_lo, std_hi))

        # Log-uniform sampling of U to cover the low-U range
        logU = rng.uniform(np.log(pr.U_E_min), np.log(pr.U_E_max))
        U_E = float(np.exp(logU))

        conds.append(
            Cond(
                sample_id=sample_id,
                g_E_base=float(rng.uniform(pr.g_E_min, pr.g_E_max)),
                tau_rec_E=float(rng.uniform(pr.tau_rec_E_min, pr.tau_rec_E_max)),
                U_E=U_E,
                ext_rate=float(rng.uniform(pr.ext_rate_min, pr.ext_rate_max)),
                bg_mu=mu,
                bg_std=std,
            )
        )

    return conds


def _sample_prefix(cond: Cond) -> str:
    return (
        f"sample{cond.sample_id:06d}"
        f"_gE{cond.g_E_base:.4f}"
        f"_tauE{cond.tau_rec_E:.1f}"
        f"_U{cond.U_E:.5f}"
        f"_Er{cond.ext_rate:.3f}"
        f"_mu{cond.bg_mu:.5f}"
        f"_std{cond.bg_std:.5f}"
    )


def _bg_ou_file_tag(cfg: BGConductanceOUConfig) -> str:
    return f"bgOU_tau{cfg.tau_ge_ms:.1f}-{cfg.tau_gi_ms:.1f}"


def _make_raster_fig(spike_times, title: str, tlim_ms=None):
    fig, ax = plt.subplots(figsize=(10, 4))

    if tlim_ms is not None:
        t0, t1 = float(tlim_ms[0]), float(tlim_ms[1])
    else:
        t0, t1 = None, None

    row = 0
    for n in range(len(spike_times)):
        st = np.asarray(spike_times[n], dtype=float)
        if st.size > 0 and t0 is not None:
            st = st[(st >= t0) & (st <= t1)]
        if st.size > 0:
            ax.vlines(st, row, row + 0.5, color="tab:blue", lw=1.0, rasterized=True)
        row += 1

    ax.set_title(title)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron index")
    if tlim_ms is not None:
        ax.set_xlim((t0, t1))
    fig.tight_layout()
    return fig


def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if win <= 1 or x.size == 0:
        return x.copy()
    k = np.ones(int(win), dtype=float) / float(win)
    return np.convolve(x, k, mode="same")


# ============================================================
# Analysis functions
# ============================================================
def spike_times_to_binary(spike_times, T_ms=3000.0, dt_ms=0.1, dtype=np.uint8):
    """Convert spike-time lists (ms) into a binary neuron x time-step matrix."""
    Nn = len(spike_times)
    n_bins = int(np.floor(T_ms / dt_ms))
    out = np.zeros((Nn, n_bins), dtype=dtype)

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
    """CV of the windowed population spike count and the mean rate per neuron (Hz)."""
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


def cv0_from_rate(rate_hz: float, N_sel: int, cv_w_ms: float) -> float:
    """CV expected for independent Poisson neurons: 1/sqrt(N_sel * rate_hz * cv_w_ms/1000)."""
    lam = float(N_sel) * float(rate_hz) * (float(cv_w_ms) / 1000.0)
    if not np.isfinite(lam) or lam <= 0.0:
        return np.nan
    return float(1.0 / np.sqrt(lam))


def build_binned_spike_matrix(
    spk_times,
    neuron_indices,
    t_start_ms,
    t_end_ms,
    bin_ms=5.0,
    binary=True,
):
    """Bin the spike trains of the selected neurons (rows: neurons, columns: bins).

    Values are 0/1 when binary=True, spike counts otherwise.
    """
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

    for r, idx in enumerate(neuron_indices):
        ts = np.asarray(spk_times[idx], dtype=float)
        if ts.size == 0:
            continue
        ts = ts[(ts >= t_start_ms) & (ts < t_end_ms)]
        if ts.size == 0:
            continue

        counts, _ = np.histogram(ts, bins=edges)
        if binary:
            X[r, :] = (counts > 0).astype(float)
        else:
            X[r, :] = counts.astype(float)

    centers = 0.5 * (edges[:-1] + edges[1:])
    return X, edges, centers


def mean_pairwise_zero_lag_corr(X):
    """Mean zero-lag Pearson correlation over all neuron pairs of X (neurons x bins).

    Neurons with a constant row (e.g. no spikes) are excluded. Returns
    (mean correlation, number of neurons used).
    """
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
    dt_ms=0.1,
    window_ms=10.0,
    moving_ms=5.0,
    threshold=80,
    merge_adjacent=True,
    max_duration_ms=250.0,
):
    """Burst intervals [start_ms, end_ms] where the population spike count in a sliding
    window exceeds ``threshold``; overlapping windows are merged and bursts longer than
    ``max_duration_ms`` are discarded."""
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
        ps_ms, pe_ms = merged[-1]
        overlap = (s_ms <= pe_ms) if merge_adjacent else (s_ms < pe_ms)
        if overlap:
            merged[-1][1] = max(pe_ms, e_ms)
        else:
            merged.append([s_ms, e_ms])

    if max_duration_ms is not None:
        merged = [b for b in merged if (b[1] - b[0]) <= max_duration_ms]

    return merged


def burst_dur_freq(bursts, spts, dt_ms):
    """Mean burst duration (ms) and mean within-burst firing frequency (Hz per active neuron)."""
    if bursts is None or len(bursts) == 0:
        return 0.0, 0.0

    burst_durs = []
    burst_freqs = []

    for burst in bursts:
        start_ms, end_ms = float(burst[0]), float(burst[1])
        start = int(round(start_ms / dt_ms))
        end = int(round(end_ms / dt_ms))
        if end <= start:
            continue

        burst_durs.append(end_ms - start_ms)
        burst_sps = np.sum(spts[:, start:end], axis=1)
        burst_N = int(np.sum(burst_sps > 0))
        if burst_N > 0:
            dur_s = (end_ms - start_ms) * 1e-3
            burst_freqs.append(float(np.sum(burst_sps) / dur_s / burst_N))

    if len(burst_durs) == 0:
        return 0.0, 0.0

    m_burst_dur = float(np.mean(burst_durs))
    m_burst_freq = float(np.mean(burst_freqs)) if len(burst_freqs) else 0.0
    return m_burst_dur, m_burst_freq


def _as_neuron_time(spts, Nn):
    spts = np.asarray(spts)
    if spts.ndim != 2:
        raise ValueError(f"spts must be 2D. got shape={spts.shape}")

    if spts.shape[0] == Nn:
        return spts
    if spts.shape[1] == Nn:
        return spts.T
    raise ValueError(f"spts shape {spts.shape} doesn't match N={Nn} on any axis.")


def pop_total_rate_and_max(
    spts,
    dt_ms,
    Nn,
    window_ms=100.0,
    step_ms=1.0,
    t_start_ms=0.0,
    t_end_ms=None,
):
    """Total population rate in a sliding window and its maximum (spikes/s, all neurons)."""
    spts = _as_neuron_time(spts, Nn)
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
    k0 = np.arange(counts.size, dtype=np.int64) * step

    t_center_ms = (start_idx + k0 + 0.5 * w) * dt_ms
    rate_total = counts / (window_ms * 1e-3)

    i_peak = int(np.argmax(rate_total))
    max_total = float(rate_total[i_peak])
    t_peak_ms = float(t_center_ms[i_peak])

    return t_center_ms, rate_total, max_total, t_peak_ms, Nn


def population_rate_hz_from_spts(
    spts: np.ndarray,
    *,
    Nn: int,
    dt_ms: float,
    bin_ms: float = 5.0,
    smooth_ms: float = 0.0,
):
    """Population firing rate per neuron (Hz) in non-overlapping bins; time in seconds."""
    sptsNT = _as_neuron_time(spts, Nn).astype(np.float32)

    bin_steps = max(int(round(bin_ms / dt_ms)), 1)
    T_steps_local = sptsNT.shape[1]
    T_trim = (T_steps_local // bin_steps) * bin_steps
    if T_trim < bin_steps * 10:
        raise ValueError("Too short data for given bin_ms.")

    X = sptsNT[:, :T_trim]
    nbins = T_trim // bin_steps
    Xb = X.reshape(Nn, nbins, bin_steps)
    spikes_per_bin = Xb.sum(axis=(0, 2))

    bin_s = (bin_steps * dt_ms) * 1e-3
    rate_hz = spikes_per_bin / Nn / bin_s
    t_s = (np.arange(nbins) + 0.5) * bin_s

    if smooth_ms and smooth_ms > 0.0:
        smooth_bins = max(int(round(smooth_ms / bin_ms)), 1)
        if smooth_bins > 1:
            k = np.ones(smooth_bins, dtype=np.float32) / smooth_bins
            rate_hz = np.convolve(rate_hz, k, mode="same")

    return t_s, rate_hz


def estimate_freq_from_time_peaks(
    t: np.ndarray,
    f: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    smooth_ms: float = 50.0,
) -> Tuple[float, Dict[str, Any]]:
    """Frequency from the median interval between prominent peaks of the smoothed rate."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    info: Dict[str, Any] = {"method": "time_peaks", "n_peaks": 0}

    if t.size < 10 or f.size != t.size:
        return np.nan, info

    dt_s = float(np.median(np.diff(t)))
    if dt_s <= 0.0:
        return np.nan, info

    smooth_bins = max(1, int(round((smooth_ms * 1e-3) / dt_s)))
    fs = _moving_average(f, smooth_bins)

    amp = float(np.percentile(fs, 95) - np.percentile(fs, 5))
    prom = max(1e-6, 0.10 * amp, 0.20 * float(np.std(fs)))
    min_dist = max(1, int(np.floor((1.0 / max(fmax, 1e-6)) / dt_s * 0.5)))

    peaks, props = find_peaks(fs, distance=min_dist, prominence=prom)
    info["n_peaks"] = int(peaks.size)

    if peaks.size < 2:
        return np.nan, info

    periods = np.diff(t[peaks])
    per_min = 1.0 / max(fmax, 1e-6)
    per_max = 1.0 / max(fmin, 1e-6)
    periods = periods[(periods >= 0.5 * per_min) & (periods <= 1.5 * per_max)]

    if periods.size == 0:
        return np.nan, info

    freq = float(1.0 / np.median(periods))
    info["periods"] = periods.tolist()
    info["prominence_mean"] = (
        float(np.mean(props["prominences"])) if "prominences" in props and len(props["prominences"]) else 0.0
    )
    return freq, info


def estimate_freq_from_autocorr(
    t: np.ndarray,
    f: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    smooth_ms: float = 50.0,
) -> Tuple[float, Dict[str, Any]]:
    """Frequency from the highest autocorrelation peak within [1/fmax, 1/fmin]."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    info: Dict[str, Any] = {"method": "acf", "acf_peak": 0.0}

    if t.size < 10 or f.size != t.size:
        return np.nan, info

    dt_s = float(np.median(np.diff(t)))
    if dt_s <= 0.0:
        return np.nan, info

    smooth_bins = max(1, int(round((smooth_ms * 1e-3) / dt_s)))
    x = _moving_average(f, smooth_bins)
    x = x - float(np.mean(x))
    sx = float(np.std(x))
    if sx <= 1e-12:
        return np.nan, info
    x = x / sx

    acf = np.correlate(x, x, mode="full")
    acf = acf[acf.size // 2 :]
    if acf[0] <= 0.0:
        return np.nan, info
    acf = acf / acf[0]

    lag_min = max(1, int(np.floor((1.0 / max(fmax, 1e-6)) / dt_s)))
    lag_max = min(len(acf) - 1, int(np.ceil((1.0 / max(fmin, 1e-6)) / dt_s)))
    if lag_max <= lag_min + 1:
        return np.nan, info

    seg = acf[lag_min : lag_max + 1]
    if seg.size < 3:
        return np.nan, info

    prom = max(0.02, 0.10 * float(np.std(seg)))
    peaks, _ = find_peaks(seg, prominence=prom)

    if peaks.size > 0:
        k = int(peaks[np.argmax(seg[peaks])])
    else:
        k = int(np.argmax(seg))

    lag = lag_min + k
    if lag <= 0:
        return np.nan, info

    freq = float(1.0 / (lag * dt_s))
    info["acf_peak"] = float(seg[k])
    return freq, info


def estimate_freq_from_psd(
    t: np.ndarray,
    f: np.ndarray,
    *,
    fmin: float,
    fmax: float,
) -> Tuple[float, Dict[str, Any]]:
    """Dominant frequency of the Welch power spectrum in [fmin, fmax], with SNR and Q."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    info: Dict[str, Any] = {"method": "psd", "snr_db": np.nan, "Q": np.nan}

    if t.size < 16 or f.size != t.size:
        return np.nan, info

    dt_s = float(np.median(np.diff(t)))
    if dt_s <= 0.0:
        return np.nan, info

    x = f - float(np.mean(f))
    if float(np.std(x)) <= 1e-12:
        return np.nan, info

    fs = 1.0 / dt_s
    n = len(x)

    nper = n
    nfft_target = max(8 * n, int(np.ceil(8.0 * fs / max(fmin, 1e-6))))
    nfft = 1
    while nfft < nfft_target:
        nfft *= 2

    f_psd, Pxx = welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nper,
        noverlap=nper // 2,
        detrend="constant",
        scaling="density",
        nfft=nfft,
    )

    band = (f_psd >= fmin) & (f_psd <= fmax)
    if not np.any(band):
        return np.nan, info

    f_b = f_psd[band]
    P_b = Pxx[band]
    if P_b.size < 3:
        return np.nan, info

    dom = int(np.argmax(P_b))
    freq = float(f_b[dom])

    rest = np.delete(P_b, dom)
    med_noise = float(np.median(rest)) if rest.size else 1e-20
    med_noise = max(med_noise, 1e-20)
    snr_db = 10.0 * np.log10(P_b[dom] / med_noise)

    try:
        if 0 < dom < (len(P_b) - 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                widths, _, _, _ = peak_widths(P_b, [dom], rel_height=0.5)
            df_psd = float(f_b[1] - f_b[0]) if f_b.size > 1 else np.inf
            fwhm = float(widths[0] * df_psd) if widths.size > 0 else np.inf
            Q = freq / max(fwhm, 1e-12)
        else:
            Q = np.nan
    except Exception:
        Q = np.nan

    info["snr_db"] = float(snr_db)
    info["Q"] = float(Q) if np.isfinite(Q) else np.nan
    return freq, info


def detect_oscillation_and_freq(t, f, cfg):
    """Estimate the oscillation frequency of a population-rate trace.

    Peak timing is used first, then the autocorrelation, then the power spectrum.
    The frequency is reported whenever it can be estimated; it is not used for the hit
    decision.
    """
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)

    if t.size < 16 or f.size != t.size:
        return False, np.nan, {"method": "none"}

    last_seconds = cfg.get("last_seconds", None)
    if last_seconds is not None and np.isfinite(last_seconds) and last_seconds > 0:
        t0 = max(0.0, float(t[-1]) - float(last_seconds))
        mask = t >= t0
        tt = t[mask]
        ff = f[mask]
    else:
        tt = t
        ff = f

    if ff.size < 16:
        return False, np.nan, {"method": "none"}

    smooth_ms = float(cfg.get("smooth_ms", 50.0))
    dt_s = float(np.median(np.diff(tt)))
    smooth_bins = max(1, int(round((smooth_ms * 1e-3) / max(dt_s, 1e-12))))
    ff_s = _moving_average(ff, smooth_bins)

    amp_rob = float(np.percentile(ff_s, 95) - np.percentile(ff_s, 5))
    mean_rate = float(np.mean(ff_s))
    rel_amp = amp_rob / max(mean_rate, 1e-6)

    fmin = float(cfg["fmin"])
    fmax = float(cfg["fmax"])

    f_time, info_time = estimate_freq_from_time_peaks(tt, ff_s, fmin=fmin, fmax=fmax, smooth_ms=smooth_ms)
    f_acf, info_acf = estimate_freq_from_autocorr(tt, ff_s, fmin=fmin, fmax=fmax, smooth_ms=smooth_ms)
    f_psd, info_psd = estimate_freq_from_psd(tt, ff_s, fmin=fmin, fmax=fmax)

    freq = np.nan
    method = "none"

    if np.isfinite(f_time):
        freq = float(f_time)
        method = "time_peaks"
    elif np.isfinite(f_acf):
        freq = float(f_acf)
        method = "acf"
    elif np.isfinite(f_psd):
        freq = float(f_psd)
        method = "psd"

    snr_db = float(info_psd.get("snr_db", np.nan))
    q_val = float(info_psd.get("Q", np.nan))
    n_peaks = int(info_time.get("n_peaks", 0))
    acf_peak = float(info_acf.get("acf_peak", 0.0))

    is_osc = (
        np.isfinite(freq)
        and (fmin <= freq <= fmax)
        and (amp_rob >= float(cfg["amp_thr_abs"]))
        and (rel_amp >= float(cfg["amp_thr_rel"]))
        and (
            (np.isfinite(snr_db) and snr_db >= float(cfg["snr_db_thr"]))
            or (acf_peak >= float(cfg.get("acf_peak_thr", 0.05)))
            or (n_peaks >= int(cfg["min_peaks"]))
        )
        and ((not np.isfinite(q_val)) or (q_val >= float(cfg["q_min"])))
    )

    info = {
        "method": method,
        "freq_time": float(f_time) if np.isfinite(f_time) else np.nan,
        "freq_acf": float(f_acf) if np.isfinite(f_acf) else np.nan,
        "freq_psd": float(f_psd) if np.isfinite(f_psd) else np.nan,
        "n_peaks": n_peaks,
        "acf_peak": acf_peak,
        "snr_db": snr_db,
        "Q": q_val,
        "amp_rob": amp_rob,
        "rel_amp": rel_amp,
    }
    return bool(is_osc), (float(freq) if np.isfinite(freq) else np.nan), info


# ============================================================
# Hit decision (CV/CV0 and sync_corr; the oscillation frequency is not used)
# ============================================================
def find_decreasing_segment_with_dynamic_thresholds(
    sweep_list: List[float],
    cv_list: List[float],
    valid_list: List[bool],
    hi_hit_list: List[bool],
    lo_hit_list: List[bool],
    decrease_eps: float = 0.01,
) -> Optional[Dict[str, Any]]:
    """Find the synchronous-to-desynchronous segment with the largest CV drop.

    Requirements for a segment [i..j] of consecutive sweep indices (j >= i + 1):
    - all points are valid,
    - CV decreases at every step: cv[k+1] <= cv[k] - decrease_eps,
    - it contains at least one hi_hit (synchronous) point and, at a larger sweep
      value, a lo_hit (desynchronous) point.
    """
    n = len(sweep_list)
    best = None
    best_drop = -np.inf

    for i in range(n - 1):
        if not valid_list[i]:
            continue
        j = i
        while j + 1 < n:
            if not valid_list[j + 1]:
                break
            if not (cv_list[j + 1] <= cv_list[j] - decrease_eps):
                break
            j += 1

            if j - i + 1 >= 2:
                seg_hi = hi_hit_list[i : j + 1]
                seg_lo = lo_hit_list[i : j + 1]
                if any(seg_hi) and any(seg_lo):
                    drop = float(cv_list[i] - cv_list[j])
                    if drop > best_drop:
                        rel_hi = [k for k, x in enumerate(seg_hi) if x]
                        rel_lo = [k for k, x in enumerate(seg_lo) if x]

                        sync_rel = rel_hi[0]
                        desync_rel = None
                        for rr in rel_lo:
                            if rr > sync_rel:
                                desync_rel = rr
                                break
                        if desync_rel is None:
                            desync_rel = rel_lo[-1]

                        # The synchronous point must precede the desynchronous point
                        if desync_rel <= sync_rel:
                            continue

                        best_drop = drop
                        best = {
                            "start_idx": i,
                            "end_idx": j,
                            "sync_idx": i + sync_rel,
                            "desync_idx": i + desync_rel,
                            "drop": drop,
                            "max_cv": float(np.nanmax(cv_list[i : j + 1])),
                            "min_cv": float(np.nanmin(cv_list[i : j + 1])),
                        }
    return best


def find_sync_to_desync_transition(cc_df: pd.DataFrame, hit_cfg: HitCriterion) -> Dict[str, Any]:
    """Synchronous-to-desynchronous transition with increasing alpha_AIS (CV and sync_corr)."""
    cv_vals = cc_df[hit_cfg.indicator].to_numpy(dtype=float).tolist()

    valid = (
        cc_df[hit_cfg.indicator].replace([np.inf, -np.inf], np.nan).notna()
        & cc_df[hit_cfg.cv0_indicator].replace([np.inf, -np.inf], np.nan).notna()
        & cc_df[hit_cfg.sync_indicator].replace([np.inf, -np.inf], np.nan).notna()
        & (cc_df[hit_cfg.rate_indicator].to_numpy(dtype=float) >= hit_cfg.min_rate_hz)
    ).tolist()

    hi_hit = cc_df[hit_cfg.hi_hit_indicator].astype(bool).tolist()
    lo_hit = cc_df[hit_cfg.lo_hit_indicator].astype(bool).tolist()

    seg = find_decreasing_segment_with_dynamic_thresholds(
        sweep_list=cc_df["alpha_AIS"].to_numpy(dtype=float).tolist(),
        cv_list=cv_vals,
        valid_list=valid,
        hi_hit_list=hi_hit,
        lo_hit_list=lo_hit,
        decrease_eps=hit_cfg.decrease_eps,
    )

    out = {
        "hit": False,
        "sync_idx": -1,
        "desync_idx": -1,
        "sync_alpha_AIS": np.nan,
        "desync_alpha_AIS": np.nan,
        "start_idx": -1,
        "end_idx": -1,
        "drop": np.nan,
        "max_cv": np.nan,
        "min_cv": np.nan,
    }
    if seg is None:
        return out

    out.update(
        hit=True,
        sync_idx=int(seg["sync_idx"]),
        desync_idx=int(seg["desync_idx"]),
        sync_alpha_AIS=float(cc_df.at[int(seg["sync_idx"]), "alpha_AIS"]),
        desync_alpha_AIS=float(cc_df.at[int(seg["desync_idx"]), "alpha_AIS"]),
        start_idx=int(seg["start_idx"]),
        end_idx=int(seg["end_idx"]),
        drop=float(seg["drop"]),
        max_cv=float(seg["max_cv"]),
        min_cv=float(seg["min_cv"]),
    )
    return out


def summarize_hit_row(cond: Cond, cc_df: pd.DataFrame, trans: Dict[str, Any]) -> Dict[str, Any]:
    """One summary row: parameters plus the metrics at the synchronous/desynchronous points."""
    sync_idx = int(trans["sync_idx"])
    desync_idx = int(trans["desync_idx"])

    base = {
        "sample_id": cond.sample_id,
        "gE": cond.g_E_base,
        "tau_rec_E": cond.tau_rec_E,
        "U_E": cond.U_E,
        "Erate": cond.ext_rate,
        "bg_mu": cond.bg_mu,
        "bg_std": cond.bg_std,
        "VT_AIS": VT_AIS,
        "DeltaT_AIS": DeltaT_AIS,
        "seg_start_idx": int(trans.get("start_idx", -1)),
        "seg_end_idx": int(trans.get("end_idx", -1)),
        "cv_drop": float(trans.get("drop", np.nan)) if np.isfinite(trans.get("drop", np.nan)) else np.nan,
    }

    metric_cols = {
        "osc_freq": "osc_freq",
        "mean_freq": "mean_freq",
        "rate_hz": "rate_hz",
        "cv0": "cv0",
        "cv_ratio": "cv_ratio",
        "hi_thr": "cv_hi_thr",
        "lo_thr": "cv_lo_thr",
        "sync_corr": "sync_corr",
        "max_freq": "max_freq/100ms",
        "m_burst_dur": "mean_burst_duration",
        "m_burst_freq": "mean_burst_freq",
        "cv": "cv",
    }

    if sync_idx < 0 or desync_idx < 0:
        base["sync_alpha_AIS"] = np.nan
        base["desync_alpha_AIS"] = np.nan
        for out_name in metric_cols:
            base[f"sync_{out_name}"] = np.nan
            base[f"desync_{out_name}"] = np.nan
        base["bifur_flag"] = 0
        return base

    base["sync_alpha_AIS"] = float(cc_df.at[sync_idx, "alpha_AIS"])
    base["desync_alpha_AIS"] = float(cc_df.at[desync_idx, "alpha_AIS"])

    for out_name, col in metric_cols.items():
        sync_val = cc_df.at[sync_idx, col]
        desync_val = cc_df.at[desync_idx, col]
        base[f"sync_{out_name}"] = float(sync_val) if np.isfinite(sync_val) else np.nan
        base[f"desync_{out_name}"] = float(desync_val) if np.isfinite(desync_val) else np.nan

    base["bifur_flag"] = 1
    return base


def _sync_cfg_dict() -> Dict[str, Any]:
    return {
        "SYNC_BIN_MS": SYNC_BIN_MS,
        "SYNC_BINARY": SYNC_BINARY,
        "SYNC_ON_POPULATION": SYNC_ON_POPULATION,
    }


def _ais_eif_cfg_dict() -> Dict[str, Any]:
    return {
        "VT_AIS": VT_AIS,
        "DeltaT_AIS": DeltaT_AIS,
        "Vspike_cutoff": Vspike_cutoff,
        "ALPHA_AIS_VALUES": ALPHA_AIS_VALUES,
        "COMMON_NOISE_ACROSS_AIS": COMMON_NOISE_ACROSS_AIS,
    }


# ============================================================
# One parameter set: simulate all alpha_AIS values and evaluate
# ============================================================
def run_one_condition(cond: Cond, ctx: RunContext) -> Dict[str, Any]:
    prefix = _sample_prefix(cond)

    out_csv = ctx.csv_dir / f"{prefix}_cc.csv"
    out_pdf = ctx.pdf_dir / f"{prefix}_raster.pdf"
    out_meta = ctx.csv_dir / f"{prefix}_meta.json"

    tmp_csv = out_csv.with_suffix(out_csv.suffix + ".tmp")
    tmp_pdf = out_pdf.with_suffix(out_pdf.suffix + ".tmp")
    tmp_meta = out_meta.with_suffix(out_meta.suffix + ".tmp")

    if (not ctx.overwrite) and out_csv.exists() and out_pdf.exists() and out_meta.exists():
        with open(out_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["status"] = "skip"
        return meta

    try:
        cond_seed = _seed_from_cond(cond, ctx.seed)
        rng_net = np.random.default_rng(NETWORK_SEED)  # identical connectivity for all parameter sets

        # Recurrent connectivity (all excitatory); W[post, pre]
        W = rng_net.random((N, N)) < p_conn
        np.fill_diagonal(W, False)
        posts_of = [np.flatnonzero(W[:, j]) for j in range(N)]

        g_E_eff = float(cond.g_E_base) * (N0 - 1) / max(1, (N - 1))

        # Mean and SD of the background conductances
        mu_base = float(cond.bg_mu) * (N0 - 1) / max(1, (N - 1))
        std_base = float(cond.bg_std) * (N0 - 1) / max(1, (N - 1))

        # Background OU constants
        alpha_ge = np.float32(np.exp(-dt / float(BG_OU_CFG.tau_ge_ms)))
        alpha_gi = np.float32(np.exp(-dt / float(BG_OU_CFG.tau_gi_ms)))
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

        cv_li = []
        rate_li = []
        cv0_li = []
        cv_hi_thr_li = []
        cv_lo_thr_li = []
        cv_ratio_li = []

        sync_corr_li = []
        sync_n_valid_li = []
        sync_hi_hit_li = []
        sync_lo_hit_li = []

        hi_hit_li = []
        lo_hit_li = []
        valid_li = []

        m_burst_dur_li = []
        m_burst_freq_li = []
        mean_freqs = []
        max_freqs = []
        is_osc_li = []
        f_osc_li = []

        with PdfPages(tmp_pdf) as pdf:
            for alpha_idx, alpha_AIS in enumerate(ALPHA_AIS_VALUES):
                # Common random numbers: the same noise stream for every alpha_AIS value
                if COMMON_NOISE_ACROSS_AIS:
                    rng = np.random.default_rng(cond_seed)
                else:
                    rng = np.random.default_rng((cond_seed + 2654435761 * (alpha_idx + 1)) & 0xFFFFFFFF)

                USE_E = float(cond.U_E)
                USE_col = np.full(N, USE_E, dtype=np.float32)
                tau_rec_col = np.full(N, cond.tau_rec_E, dtype=np.float32)
                tau_s_col = np.full(N, tau_s_E, dtype=np.float32)
                g_col = np.full(N, g_E_eff, dtype=np.float32)
                Erev_col = np.full(N, Erev_E, dtype=np.float32)

                V = np.full(N, EL, dtype=np.float32)
                refrac_count = np.zeros(N, dtype=np.int32)
                refrac_steps = int(round(refrac_ms / dt))

                # Synaptic state matrices: rows = post, columns = pre.
                # Without facilitation the utilization u stays equal to U.
                r = np.ones((N, N), dtype=np.float32)
                u = np.broadcast_to(USE_col[None, :], (N, N)).copy()
                s = np.zeros((N, N), dtype=np.float32)

                spike_times = [[] for _ in range(N)]

                p_ext = np.full(N, cond.ext_rate * (dt * 1e-3), dtype=np.float32)
                spiked_prev = np.zeros(N, dtype=bool)

                dt_over_tau_rec = (dt / tau_rec_col).astype(np.float32)
                dt_over_tau_s = (dt / tau_s_col).astype(np.float32)

                # Background conductances start from their stationary distribution
                gE_bg = mu_ge + std_ge * rng.standard_normal(N).astype(np.float32)
                gI_bg = mu_gi + std_gi * rng.standard_normal(N).astype(np.float32)
                gE_bg = np.maximum(gE_bg, 0.0)
                gI_bg = np.maximum(gI_bg, 0.0)

                for t in range(1, T_steps):
                    # Continuous short-term depression dynamics
                    r += (1.0 - r) * dt_over_tau_rec[None, :]
                    s -= s * dt_over_tau_s[None, :]

                    # External Poisson input
                    ext_spike = rng.random(N) < p_ext

                    # Recurrent spikes of the previous step arrive with a one-step delay
                    pres = np.flatnonzero(spiked_prev)
                    for j in pres:
                        posts = posts_of[j]
                        if posts.size == 0:
                            continue

                        u_minus = u[posts, j]
                        r_minus = r[posts, j]
                        release_amount = u_minus * r_minus  # deterministic release

                        s[posts, j] += release_amount
                        r[posts, j] = r_minus * (1.0 - u_minus)

                    gs = s * g_col[None, :]
                    sum_gs = gs.sum(axis=1)
                    sum_gsE = (gs * Erev_col[None, :]).sum(axis=1)
                    Isyn = sum_gsE - V * sum_gs

                    # External Poisson spikes are injected as an excitatory conductance
                    if np.any(ext_spike):
                        release_ext = 0.5 * float(USE_E)
                        Isyn += (g_E_eff * release_ext) * (Erev_E - V) * ext_spike.astype(np.float32)

                    # Background OU conductances (excitatory, then inhibitory)
                    z = rng.standard_normal(N).astype(np.float32)
                    gE_bg = mu_ge + alpha_ge * (gE_bg - mu_ge) + step_ge * z
                    gE_bg = np.maximum(gE_bg, 0.0)

                    z = rng.standard_normal(N).astype(np.float32)
                    gI_bg = mu_gi + alpha_gi * (gI_bg - mu_gi) + step_gi * z
                    gI_bg = np.maximum(gI_bg, 0.0)

                    Isyn += gE_bg * (ErevE_f32 - V) + gI_bg * (ErevI_f32 - V)

                    # Effective AIS-EIF spike initiation:
                    # dV/dt = (EL-V)/tau_m + Isyn + alpha_AIS*(DeltaT_AIS/tau_m)*exp((V-VT_AIS)/DeltaT_AIS)
                    exp_arg = np.clip(
                        (V - np.float32(VT_AIS)) / np.float32(DeltaT_AIS),
                        EIF_EXP_CLIP_MIN,
                        EIF_EXP_CLIP_MAX,
                    )
                    I_AIS = (
                        np.float32(alpha_AIS)
                        * np.float32(DeltaT_AIS / tau_m)
                        * np.exp(exp_arg).astype(np.float32)
                    )

                    dV = ((EL - V) / tau_m + Isyn + I_AIS) * dt
                    active = refrac_count == 0

                    V[active] += dV[active]
                    V[~active] = Vreset
                    refrac_count[~active] -= 1

                    spiked = (V >= Vspike_cutoff) & (refrac_count == 0)
                    if np.any(spiked):
                        V[spiked] = Vreset
                        refrac_count[spiked] = refrac_steps
                        t_ms_now = t * dt
                        for n_idx in np.flatnonzero(spiked):
                            spike_times[n_idx].append(t_ms_now)

                    spiked_prev = spiked

                fig = _make_raster_fig(
                    spike_times,
                    title=(
                        f"sample={cond.sample_id}  alpha_AIS={alpha_AIS:.2f}  "
                        f"U={USE_E:.4f}  (N={N}, E-only EIF+STD)  "
                        f"{_bg_ou_file_tag(BG_OU_CFG)}"
                    ),
                    tlim_ms=(0, t_end_ms),
                )
                pdf.savefig(fig, dpi=200)
                plt.close(fig)

                spts = spike_times_to_binary(spike_times, T_ms=T_ms, dt_ms=dt).astype(np.uint8)

                # CV, rate and CV0 (window t_start_ms..t_end_ms, cv_w = 50 ms, step 50 ms)
                cv_pop, rate_hz = evaluate_population_cv_from_spts(
                    spts,
                    N_sel=N,
                    dt_ms=dt,
                    t_start_ms=t_start_ms,
                    t_end_ms=t_end_ms,
                    cv_w_ms=cv_w,
                    moving_ms=moving,
                )

                cv0 = cv0_from_rate(rate_hz=rate_hz, N_sel=N, cv_w_ms=cv_w)
                hi_thr = HIT_CFG.sync_factor * cv0 if np.isfinite(cv0) else np.nan
                lo_thr = HIT_CFG.desync_factor * cv0 if np.isfinite(cv0) else np.nan

                ratio = cv_pop / cv0 if np.isfinite(cv_pop) and np.isfinite(cv0) and cv0 > 0.0 else np.nan

                # sync_corr (window t_start_ms..t_end_ms, binary 5-ms bins, all neurons)
                sync_neurons = np.arange(N, dtype=int)
                Xsync, _, _ = build_binned_spike_matrix(
                    spk_times=spike_times,
                    neuron_indices=sync_neurons,
                    t_start_ms=t_start_ms,
                    t_end_ms=t_end_ms,
                    bin_ms=SYNC_BIN_MS,
                    binary=SYNC_BINARY,
                )
                sync_corr, n_valid_sync = mean_pairwise_zero_lag_corr(Xsync)

                sync_hi_hit = bool(np.isfinite(sync_corr) and (sync_corr >= HIT_CFG.sync_corr_hi))
                sync_lo_hit = bool(np.isfinite(sync_corr) and (sync_corr <= HIT_CFG.sync_corr_lo))

                # Synchronous / desynchronous: both the CV and the sync_corr criterion
                hi_hit = bool(np.isfinite(cv_pop) and np.isfinite(hi_thr) and (cv_pop >= hi_thr) and sync_hi_hit)
                lo_hit = bool(np.isfinite(cv_pop) and np.isfinite(lo_thr) and (cv_pop <= lo_thr) and sync_lo_hit)

                valid = bool(
                    np.isfinite(cv_pop)
                    and np.isfinite(cv0)
                    and np.isfinite(sync_corr)
                    and (rate_hz >= HIT_CFG.min_rate_hz)
                )

                cv_li.append(cv_pop)
                rate_li.append(rate_hz)
                cv0_li.append(cv0)
                cv_hi_thr_li.append(hi_thr)
                cv_lo_thr_li.append(lo_thr)
                cv_ratio_li.append(ratio)

                sync_corr_li.append(sync_corr)
                sync_n_valid_li.append(n_valid_sync)
                sync_hi_hit_li.append(sync_hi_hit)
                sync_lo_hit_li.append(sync_lo_hit)

                hi_hit_li.append(hi_hit)
                lo_hit_li.append(lo_hit)
                valid_li.append(valid)

                bursts = detect_bursts(spts, dt_ms=dt, window_ms=10.0, moving_ms=5.0, threshold=80)
                m_burst_dur, m_burst_freq = burst_dur_freq(bursts, spts, dt)
                m_burst_dur_li.append(m_burst_dur)
                m_burst_freq_li.append(m_burst_freq)

                dur_s_total = T_ms * 1e-3
                mean_freqs.append(float(np.mean([len(spike_times[i]) / dur_s_total for i in range(N)])))

                _, _, maxA, _, _ = pop_total_rate_and_max(
                    spts,
                    dt_ms=dt,
                    Nn=N,
                    window_ms=100.0,
                    step_ms=1.0,
                    t_start_ms=t_start_ms,
                    t_end_ms=t_end_ms,
                )
                max_freqs.append(maxA)

                # Oscillation frequency (recorded, not used for the hit decision)
                t_rate, rate_hz_trace = population_rate_hz_from_spts(
                    spts,
                    Nn=N,
                    dt_ms=dt,
                    bin_ms=5.0,
                    smooth_ms=0.0,
                )
                is_osc, f_osc, _osc_info = detect_oscillation_and_freq(t_rate, rate_hz_trace, OSC_DETECTION_CFG)
                is_osc_li.append(bool(is_osc))
                f_osc_li.append(float(f_osc) if np.isfinite(f_osc) else np.nan)

        df = pd.DataFrame(
            {
                "alpha_AIS": ALPHA_AIS_VALUES,
                "U_E": np.full(len(ALPHA_AIS_VALUES), cond.U_E, dtype=float),
                "osc": np.asarray(is_osc_li, dtype=np.uint8),
                "osc_freq": np.asarray(f_osc_li, dtype=float),
                "mean_freq": np.asarray(mean_freqs, dtype=float),
                "max_freq/100ms": np.asarray(max_freqs, dtype=float),
                "mean_burst_duration": np.asarray(m_burst_dur_li, dtype=float),
                "mean_burst_freq": np.asarray(m_burst_freq_li, dtype=float),
                "cv": np.asarray(cv_li, dtype=float),
                "rate_hz": np.asarray(rate_li, dtype=float),
                "cv0": np.asarray(cv0_li, dtype=float),
                "cv_hi_thr": np.asarray(cv_hi_thr_li, dtype=float),
                "cv_lo_thr": np.asarray(cv_lo_thr_li, dtype=float),
                "cv_ratio": np.asarray(cv_ratio_li, dtype=float),
                "sync_corr": np.asarray(sync_corr_li, dtype=float),
                "sync_n_valid": np.asarray(sync_n_valid_li, dtype=int),
                "sync_hi_hit": np.asarray(sync_hi_hit_li, dtype=np.uint8),
                "sync_lo_hit": np.asarray(sync_lo_hit_li, dtype=np.uint8),
                "hi_hit": np.asarray(hi_hit_li, dtype=np.uint8),
                "lo_hit": np.asarray(lo_hit_li, dtype=np.uint8),
                "valid": np.asarray(valid_li, dtype=np.uint8),
            }
        )
        df.to_csv(tmp_csv, index=False)

        trans = find_sync_to_desync_transition(df, HIT_CFG)
        hit_row = summarize_hit_row(cond, df, trans)

        meta = {
            "status": "ok",
            "sample_id": cond.sample_id,
            "params": asdict(cond),
            "csv_path": str(out_csv),
            "pdf_path": str(out_pdf),
            "hit": bool(trans["hit"]),
            "sync_idx": int(trans["sync_idx"]),
            "desync_idx": int(trans["desync_idx"]),
            "sync_alpha_AIS": (
                None if not np.isfinite(hit_row.get("sync_alpha_AIS", np.nan)) else float(hit_row["sync_alpha_AIS"])
            ),
            "desync_alpha_AIS": (
                None
                if not np.isfinite(hit_row.get("desync_alpha_AIS", np.nan))
                else float(hit_row["desync_alpha_AIS"])
            ),
            "transition": trans,
            "hit_row": hit_row,
            "hit_cfg": asdict(HIT_CFG),
            "sync_cfg": _sync_cfg_dict(),
            "ais_eif_cfg": _ais_eif_cfg_dict(),
        }
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        os.replace(tmp_csv, out_csv)
        os.replace(tmp_pdf, out_pdf)
        os.replace(tmp_meta, out_meta)

        if trans["hit"]:
            hit_subdir = ctx.hit_dir / f"sample{cond.sample_id:06d}"
            hit_subdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_csv, hit_subdir / out_csv.name)
            shutil.copy2(out_pdf, hit_subdir / out_pdf.name)
            with open(hit_subdir / "condition.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "params": asdict(cond),
                        "transition": trans,
                        "hit_row": hit_row,
                        "hit_cfg": asdict(HIT_CFG),
                        "sync_cfg": _sync_cfg_dict(),
                        "ais_eif_cfg": _ais_eif_cfg_dict(),
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

        return meta

    except Exception as e:
        traceback.print_exc()

        err_meta = {
            "status": "err",
            "sample_id": cond.sample_id,
            "params": asdict(cond),
            "csv_path": str(out_csv),
            "pdf_path": str(out_pdf),
            "hit": False,
            "sync_idx": -1,
            "desync_idx": -1,
            "sync_alpha_AIS": None,
            "desync_alpha_AIS": None,
            "error": repr(e),
        }
        try:
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(err_meta, f, ensure_ascii=False, indent=2)
            os.replace(tmp_meta, out_meta)
        except Exception:
            pass

        return err_meta


# ============================================================
# Main
# ============================================================
HIT_SUMMARY_COLUMNS = [
    "sample_id", "gE", "tau_rec_E", "U_E", "Erate",
    "bg_mu", "bg_std", "VT_AIS", "DeltaT_AIS",
    "seg_start_idx", "seg_end_idx", "cv_drop",
    "sync_alpha_AIS", "desync_alpha_AIS",
    "sync_osc_freq", "desync_osc_freq",
    "sync_mean_freq", "desync_mean_freq",
    "sync_rate_hz", "desync_rate_hz",
    "sync_cv0", "desync_cv0",
    "sync_cv_ratio", "desync_cv_ratio",
    "sync_hi_thr", "desync_hi_thr",
    "sync_lo_thr", "desync_lo_thr",
    "sync_sync_corr", "desync_sync_corr",
    "sync_max_freq", "desync_max_freq",
    "sync_m_burst_dur", "desync_m_burst_dur",
    "sync_m_burst_freq", "desync_m_burst_freq",
    "sync_cv", "desync_cv", "bifur_flag",
]  # fmt: skip


def parse_sample_ids(text: Optional[str]) -> Optional[List[int]]:
    """Parse '580' / '0,1,580' / '0-99,580' into a sorted list of sample ids."""
    if text is None:
        return None
    ids = set()
    for item in (x.strip() for x in text.split(",") if x.strip()):
        if "-" in item:
            a, b = item.split("-", 1)
            ids.update(range(int(a), int(b) + 1))
        else:
            ids.add(int(item))
    return sorted(ids)


def write_summaries(results: Sequence[Dict[str, Any]], out_root: Path, suffix: str = "") -> pd.DataFrame:
    """Write all_samples_summary<suffix>.csv and hits_summary<suffix>.csv."""
    results = sorted(results, key=lambda x: int(x.get("sample_id", -1)))

    all_rows = []
    hit_rows = []
    for meta in results:
        row = {
            "sample_id": meta.get("sample_id"),
            "status": meta.get("status"),
            "hit": int(bool(meta.get("hit", False))),
            "csv_path": meta.get("csv_path"),
            "pdf_path": meta.get("pdf_path"),
        }

        params = meta.get("params", {})
        row.update(
            {
                "gE": params.get("g_E_base"),
                "tau_rec_E": params.get("tau_rec_E"),
                "U_E": params.get("U_E"),
                "Erate": params.get("ext_rate"),
                "bg_mu": params.get("bg_mu"),
                "bg_std": params.get("bg_std"),
            }
        )

        hit_row = meta.get("hit_row", {})
        if isinstance(hit_row, dict):
            row.update(hit_row)
            if bool(meta.get("hit", False)):
                hit_rows.append(hit_row)

        all_rows.append(row)

    all_df = pd.DataFrame(all_rows)
    all_df.to_csv(out_root / f"all_samples_summary{suffix}.csv", index=False)

    if len(hit_rows) > 0:
        hit_df = pd.DataFrame(hit_rows).sort_values(["sample_id"]).reset_index(drop=True)
    else:
        hit_df = pd.DataFrame(columns=HIT_SUMMARY_COLUMNS)
    hit_df.to_csv(out_root / f"hits_summary{suffix}.csv", index=False)
    return all_df


def parse_args():
    ap = argparse.ArgumentParser(
        description="Random search for alpha_AIS-dependent synchronous-to-desynchronous transitions "
        "in the E-only AIS-EIF + STD LIF network."
    )
    ap.add_argument("seed", type=int, help="Master seed of the search (the published search used 1).")
    ap.add_argument("--n-samples", type=int, default=300000, help="Number of sampled parameter sets.")
    ap.add_argument("--n-proc", type=int, default=15, help="Number of worker processes.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output root; results go to <out-dir>/seed_<seed>/.",
    )
    ap.add_argument(
        "--sample-ids",
        type=str,
        default=None,
        help="Only simulate these sample ids (e.g. '580' or '0-9,580'). "
        "All --n-samples parameter sets are still drawn so the ids keep their parameters.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip parameter sets whose outputs already exist (default: recompute).",
    )
    ap.add_argument("--start-method", default="fork", choices=["fork", "spawn", "forkserver"])
    return ap.parse_args()


def main():
    args = parse_args()

    out_root = Path(args.out_dir) / f"seed_{args.seed}"
    ctx = RunContext(
        seed=int(args.seed),
        csv_dir=out_root / "csv",
        pdf_dir=out_root / "pdf",
        hit_dir=out_root / "hits",
        overwrite=not args.resume,
    )
    for d in (out_root, ctx.csv_dir, ctx.pdf_dir, ctx.hit_dir):
        d.mkdir(parents=True, exist_ok=True)

    master_seed = int(args.seed) + 12345
    print(f"[random-search] seed={args.seed} (master_seed={master_seed}), n_samples={args.n_samples}, "
          f"n_proc={args.n_proc}, start_method={args.start_method}")
    print(
        f"[hit-cfg] sync_factor={HIT_CFG.sync_factor}, desync_factor={HIT_CFG.desync_factor}, "
        f"cv_w={cv_w} ms, moving={moving} ms, min_rate_hz={HIT_CFG.min_rate_hz}"
    )
    print(
        f"[hit-cfg] sync_corr_hi={HIT_CFG.sync_corr_hi}, sync_corr_lo={HIT_CFG.sync_corr_lo}, "
        f"sync_bin_ms={SYNC_BIN_MS} ms, sync_binary={SYNC_BINARY}"
    )
    print("[hit-cfg] synchronous/desynchronous points require BOTH the CV and the sync_corr criterion; "
          "osc_freq is recorded but not used.")
    print(f"[network] E-only recurrent EIF+STD network, N={N}, p_conn={p_conn}")
    print(f"[AIS-EIF] VT_AIS={VT_AIS} mV, DeltaT_AIS={DeltaT_AIS} mV, Vcut={Vspike_cutoff} mV, "
          f"alpha_sweep={ALPHA_AIS_VALUES}")
    print("[STD] U is fixed within each parameter set and randomly sampled across sets.")

    conds = sample_random_conditions(master_seed, int(args.n_samples), ParamRange())
    sample_ids = parse_sample_ids(args.sample_ids)
    if sample_ids is not None:
        bad = [i for i in sample_ids if i < 0 or i >= len(conds)]
        if bad:
            raise ValueError(f"sample ids out of range [0, {len(conds) - 1}]: {bad}")
        conds = [conds[i] for i in sample_ids]
        print(f"[random-search] simulating {len(conds)} selected parameter set(s): {sample_ids}")

    worker = partial(run_one_condition, ctx=ctx)
    results = []
    mp_ctx = get_context(args.start_method)
    with mp_ctx.Pool(processes=int(args.n_proc), maxtasksperchild=1) as pool:
        for i, meta in enumerate(pool.imap_unordered(worker, conds, chunksize=1), start=1):
            results.append(meta)
            if i % 10 == 0 or len(conds) < 10:
                print(
                    f"[random-search] done={i}/{len(conds)}  sample={meta.get('sample_id')}  "
                    f"status={meta.get('status')}  hit={meta.get('hit')}"
                )

    suffix = "" if sample_ids is None else "_subset"
    all_df = write_summaries(results, out_root, suffix=suffix)

    n_ok = int(np.sum(all_df["status"] == "ok")) if len(all_df) else 0
    n_hit = int(np.sum(all_df["hit"] == 1)) if len(all_df) else 0
    print(f"[random-search] finished. ok={n_ok}, hit={n_hit}, total={len(all_df)}")
    print(f"[random-search] all summary : {out_root / f'all_samples_summary{suffix}.csv'}")
    print(f"[random-search] hit summary : {out_root / f'hits_summary{suffix}.csv'}")
    print(f"[random-search] hit dir     : {ctx.hit_dir}")


if __name__ == "__main__":
    main()
