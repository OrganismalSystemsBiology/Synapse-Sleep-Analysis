#!/usr/bin/env python3
"""
Random parameter search of LIF networks with synaptic vesicle depletion.

For every randomly sampled parameter set, the network is simulated for seven values of
the excitatory release probability U_E, and the parameter set is kept ("hit") when the
network changes from a synchronous, sleep-like state at low U_E to a desynchronous,
wake-like state at higher U_E.

Use of the hit parameter sets
-----------------------------
* The hit parameter sets of both networks are analysed by pca_of_search_hits.ipynb.
* The excitatory-only hit sets are the input of hit_oscillation_fraction_map.py.

Model
-----
Conductance-based leaky integrate-and-fire neurons, forward Euler, dt = 0.1 ms, T = 11.5 s:
    dV/dt = (E_L - V) / tau_m + I_syn
    E_L = V_reset = -65 mV, V_th = -55 mV, tau_m = 20 ms, refractory period 2 ms.
Recurrent synapses follow the Tsodyks-Markram model of vesicle depletion without
facilitation: a presynaptic spike releases u * r of the vesicle resource r (u = U),
r recovers to 1 with time constant tau_rec, and the released amount is added to a synaptic
gating variable s that decays with tau_s (3 ms for E, 5 ms for I synapses). The synaptic
current is sum_j w_j * s_j * (E_rev,j - V) with E_rev = 0 mV (E) or -70 mV (I).
Network spikes are delivered after one time step.
External input: independent Poisson spikes (rate r_ext) injected into every neuron as
excitatory conductance pulses of size w_E * U_E / 2.
Background noise: Ornstein-Uhlenbeck excitatory (tau = 5 ms, 0 mV) and inhibitory
(tau = 10 ms, -70 mV) conductances with mean mu_bg and s.d. sigma_bg, clipped at 0.
Random connectivity (rows = postsynaptic, columns = presynaptic, no autapses) is drawn with
seed 3 and is identical for all parameter sets:
    e_only : 80 excitatory neurons, p = 0.2
    e_i    : 64 excitatory + 16 inhibitory neurons, p(E->E) = 0.2, p(E->I) = 0.4,
             p(I->E) = 0.5, p(I->I) = 0.5

Hit criterion
-------------
Each parameter set is simulated for U_E = 0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7 (the
inhibitory release probability U_I, sampled per parameter set, is kept fixed). In the
analysis window 1.5-11.5 s:
    CV     : coefficient of variation of the population spike count in 50-ms windows
    CV0    : 1 / sqrt(N * rate * 50 ms), the CV expected for independent Poisson neurons
    r_sync : mean pairwise zero-lag Pearson correlation of 5-ms binarised spike trains
A U_E value is synchronous if CV >= 1.8 * CV0 and r_sync >= 0.15, and desynchronous if
CV <= 1.3 * CV0 and r_sync <= 0.05. A parameter set is a hit if a run of consecutive U_E
values with monotonically decreasing CV (by >= 0.01 per step; all points with rate >= 0.1 Hz)
contains at least one synchronous and one desynchronous value. In the E/I network CV, CV0
and r_sync are computed from all 80 neurons. The oscillation frequency of the population
rate is recorded but is not used for the decision.

Sampled parameters (uniform distributions)
------------------------------------------
    w_E (g_E_base)       0.05 - 4.0
    tau_rec,E (ms)       200 - 5000
    r_ext (Hz)           0.5 - 25
    mu_bg                0.0002 - 0.03
    sigma_bg             0.0001 - min(0.03, 20 mu)
  E/I network only:
    w_I (g_I_base)       0.05 - 4.0
    tau_rec,I (ms)       200 - 5000
    U_I                  0.01 - 0.90
    r_ext,I (Hz)         1 - 50
Parameter sets are drawn sequentially from numpy.random.default_rng(master_seed), with
master_seed = seed + 12345 unless --master_seed is given; the noise of each parameter set uses
its own seed derived from (--seed, sample id, parameters), so results do not depend on the
number of worker processes or on the processing order.

Usage
-----
    # Excitatory-only search
    python lif_random_search.py --network e_only --seed 1
    # Excitatory/inhibitory searches
    python lif_random_search.py --network e_i --seed 1
    python lif_random_search.py --network e_i --seed 100000

    # Re-run selected parameter sets only (same parameters and noise as in the full run)
    python lif_random_search.py --network e_only --seed 1 --sample_ids 0 1 2

Outputs (default --out_dir: outputs/lif_random_search_<network>/ next to this script)
-------------------------------------------------------------------------------------
    <out_dir>/seed_<seed>/csv/<prefix>_cc.csv        metrics for each U_E value
    <out_dir>/seed_<seed>/csv/<prefix>_meta.json     parameters, transition and summary
    <out_dir>/seed_<seed>/pdf/<prefix>_raster.pdf    raster plot for each U_E value
    <out_dir>/seed_<seed>/hits/sample<id>/condition.json (+ csv and pdf) for every hit
    <out_dir>/seed_<seed>/all_samples_summary.csv, hits_summary.csv (written at the end)
The folder layout and file formats are identical to those of the original search outputs, so
pca_of_search_hits.ipynb and hit_oscillation_fraction_map.py accept either.

Runtime
-------
About 100-160 s per parameter set on one CPU core (7 simulations of 11.5 s), i.e. several weeks
for a full search with 12-15 worker processes. Existing results are skipped (resume) unless
--overwrite is given; this does not change any result because every parameter set is
simulated with its own deterministic seed.

Requirements: Python >= 3.8, numpy, scipy, pandas, matplotlib.
"""

from __future__ import annotations

import os

# One BLAS thread per worker process (parallelisation is over parameter sets).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import functools
import json
import shutil
import traceback
import warnings
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths, welch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402


SCRIPT_DIR = Path(__file__).resolve().parent

# ============================================================
# Model constants (shared by both networks)
# ============================================================

T_MS = 11500.0                       # simulation length (ms)
DT = 0.1                             # time step (ms)
T_STEPS = int(round(T_MS / DT))

T_START_MS = 1500.0                  # analysis window start (ms)
T_END_MS = T_MS                      # analysis window end (ms)
CV_W_MS = 50.0                       # window for the population spike-count CV (ms)
MOVING_MS = 50.0                     # step of the CV windows (ms)

EL = -65.0                           # leak reversal potential (mV)
VRESET = -65.0                       # reset potential (mV)
TAU_M = 20.0                         # membrane time constant (ms)
REFRAC_MS = 2.0                      # refractory period (ms)
VTH = -55.0                          # spike threshold (mV)

TAU_FAC_E = 0.0                      # no facilitation
TAU_FAC_I = 0.0
TAU_S_E = 3.0                        # synaptic decay time constants (ms)
TAU_S_I = 5.0
EREV_E = 0.0                         # excitatory reversal potential (mV)
EREV_I = -70.0                       # inhibitory reversal potential (mV); also background inhibition

U_E_VALUES = [0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7]   # swept excitatory release probability

CONNECTIVITY_SEED = 3                # fixed random connectivity for all parameter sets

# Deterministic release (u * r). The binomial release branch is kept for completeness only.
STOCHASTIC_RELEASE = False
N_RELEASE_SITES = 2
QUANTAL_ALPHA = 1.0

# Background conductance scale factors (excitatory-only network)
BG_EXC_SCALE = 1.0
BG_INH_SCALE = 1.0

# Zero-lag correlation (r_sync) settings
SYNC_BIN_MS = 5.0
SYNC_BINARY = True

# Burst detection (recorded metrics only): >80 spikes in a 10-ms window, 5-ms steps
BURST_WINDOW_MS = 10.0
BURST_MOVING_MS = 5.0
BURST_THRESHOLD = 80


@dataclass(frozen=True)
class BGConductanceOUConfig:
    """Ornstein-Uhlenbeck background conductances (excitatory and inhibitory)."""
    enabled: bool = True
    tau_ge_ms: float = 5.0
    tau_gi_ms: float = 10.0
    rho_shared_ge: float = 0.0       # fraction of noise shared across neurons (not used: 0)
    rho_shared_gi: float = 0.0
    clip_nonnegative: bool = True
    init_from_stationary: bool = True


BG_OU_CFG = BGConductanceOUConfig()

# Oscillation detection on the 5-ms population rate (recorded, not used for the hit decision).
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


@dataclass(frozen=True)
class HitCriterion:
    """Synchrony / desynchrony criteria. The *_indicator fields name the metric columns."""
    indicator: str = "cv"
    rate_indicator: str = "rate_hz"
    cv0_indicator: str = "cv0"
    ratio_indicator: str = "cv_ratio"

    sync_indicator: str = "sync_corr"
    sync_hi_hit_indicator: str = "sync_hi_hit"
    sync_lo_hit_indicator: str = "sync_lo_hit"

    hi_hit_indicator: str = "hi_hit"
    lo_hit_indicator: str = "lo_hit"

    # Dynamic CV thresholds relative to CV0 = 1 / sqrt(N * rate_hz * cv_w_ms / 1000)
    sync_factor: float = 1.8
    desync_factor: float = 1.3

    # Fixed thresholds on the zero-lag correlation
    sync_corr_hi: float = 0.15
    sync_corr_lo: float = 0.05

    decrease_eps: float = 0.01
    min_rate_hz: float = 0.1
    require_monotonic_cv_drop: bool = True


def _hit_criterion_for_suffix(sfx: str) -> HitCriterion:
    """Hit criterion whose indicator names carry the network-specific column suffix."""
    return HitCriterion(
        indicator=f"cv{sfx}",
        rate_indicator=f"rate{sfx}_hz",
        cv0_indicator=f"cv0{sfx}",
        ratio_indicator=f"cv_ratio{sfx}",
        sync_indicator=f"sync_corr{sfx}",
        sync_hi_hit_indicator=f"sync_hi_hit{sfx}",
        sync_lo_hit_indicator=f"sync_lo_hit{sfx}",
        hi_hit_indicator=f"hi_hit{sfx}",
        lo_hit_indicator=f"lo_hit{sfx}",
    )


# ============================================================
# Network definitions
# ============================================================

@dataclass(frozen=True)
class NetworkSpec:
    name: str
    n_exc: int
    n_inh: int
    p_ee: float                      # E -> E
    p_ei: float                      # E -> I
    p_ie: float                      # I -> E
    p_ii: float                      # I -> I
    n_exc_ref: int                   # reference sizes for weight scaling (w * (N0 - 1) / (N - 1))
    n_inh_ref: int
    col_sfx: str                     # suffix of the CV / r_sync columns ("" or "_all")
    sync_population: str             # label stored in the output files ("E" or "ALL")
    default_n_samples: int
    default_n_proc: int

    @property
    def n(self) -> int:
        return self.n_exc + self.n_inh

    @property
    def is_e_only(self) -> bool:
        return self.n_inh == 0


NETWORKS = {
    "e_only": NetworkSpec(
        name="e_only", n_exc=80, n_inh=0,
        p_ee=0.20, p_ei=0.0, p_ie=0.0, p_ii=0.0,
        n_exc_ref=80, n_inh_ref=0,
        col_sfx="", sync_population="E",
        default_n_samples=300000, default_n_proc=15,
    ),
    "e_i": NetworkSpec(
        name="e_i", n_exc=64, n_inh=16,
        p_ee=0.20, p_ei=0.40, p_ie=0.50, p_ii=0.50,
        n_exc_ref=64, n_inh_ref=16,
        col_sfx="_all", sync_population="ALL",
        default_n_samples=100000, default_n_proc=12,
    ),
}


def build_connectivity(spec: NetworkSpec) -> List[np.ndarray]:
    """Fixed random connectivity. Returns, for each presynaptic neuron, its postsynaptic targets."""
    rng_net = np.random.default_rng(CONNECTIVITY_SEED)
    n = spec.n
    if spec.is_e_only:
        W = (rng_net.random((n, n)) < spec.p_ee)
    else:
        idx_E = np.arange(spec.n_exc)
        idx_I = np.arange(spec.n_exc, n)
        # rows = postsynaptic, columns = presynaptic
        W = np.zeros((n, n), dtype=bool)
        W[np.ix_(idx_E, idx_E)] = (rng_net.random((spec.n_exc, spec.n_exc)) < spec.p_ee)
        W[np.ix_(idx_E, idx_I)] = (rng_net.random((spec.n_exc, spec.n_inh)) < spec.p_ie)
        W[np.ix_(idx_I, idx_E)] = (rng_net.random((spec.n_inh, spec.n_exc)) < spec.p_ei)
        W[np.ix_(idx_I, idx_I)] = (rng_net.random((spec.n_inh, spec.n_inh)) < spec.p_ii)
    np.fill_diagonal(W, False)
    return [np.flatnonzero(W[:, j]) for j in range(n)]


# ============================================================
# Parameter sets
# ============================================================

@dataclass(frozen=True)
class CondEOnly:
    """One sampled parameter set of the excitatory-only network."""
    sample_id: int
    g_E_base: float
    tau_rec_E: float
    ext_rate: float
    bg_mu: float
    bg_std: float

    def seed_values(self) -> List[Tuple[float, int]]:
        return [(self.g_E_base, 10**6), (self.tau_rec_E, 10**2), (self.ext_rate, 10**3),
                (self.bg_mu, 10**7), (self.bg_std, 10**7)]

    def file_prefix(self) -> str:
        return (
            f"sample{self.sample_id:06d}"
            f"_gE{self.g_E_base:.4f}"
            f"_tauE{self.tau_rec_E:.1f}"
            f"_Er{self.ext_rate:.3f}"
            f"_mu{self.bg_mu:.5f}"
            f"_std{self.bg_std:.5f}"
        )

    def summary_params(self) -> Dict[str, Any]:
        return {"sample_id": self.sample_id, "gE": self.g_E_base, "tau_rec_E": self.tau_rec_E,
                "Erate": self.ext_rate, "bg_mu": self.bg_mu, "bg_std": self.bg_std}


@dataclass(frozen=True)
class CondEI:
    """One sampled parameter set of the excitatory/inhibitory network."""
    sample_id: int
    g_E_base: float
    g_I_base: float
    tau_rec_E: float
    tau_rec_I: float
    USE_I: float
    ext_rate_E: float
    ext_rate_I: float
    bg_mu: float
    bg_std: float

    def seed_values(self) -> List[Tuple[float, int]]:
        return [(self.g_E_base, 10**6), (self.g_I_base, 10**6), (self.tau_rec_E, 10**2),
                (self.tau_rec_I, 10**2), (self.USE_I, 10**6), (self.ext_rate_E, 10**3),
                (self.ext_rate_I, 10**3), (self.bg_mu, 10**7), (self.bg_std, 10**7)]

    def file_prefix(self) -> str:
        return (
            f"sample{self.sample_id:06d}"
            f"_gE{self.g_E_base:.4f}"
            f"_gI{self.g_I_base:.4f}"
            f"_tauE{self.tau_rec_E:.1f}"
            f"_tauI{self.tau_rec_I:.1f}"
            f"_UI{self.USE_I:.3f}"
            f"_Er{self.ext_rate_E:.3f}"
            f"_Ir{self.ext_rate_I:.3f}"
            f"_mu{self.bg_mu:.5f}"
            f"_std{self.bg_std:.5f}"
        )

    def summary_params(self) -> Dict[str, Any]:
        return {"sample_id": self.sample_id, "gE": self.g_E_base, "gI": self.g_I_base,
                "tau_rec_E": self.tau_rec_E, "tau_rec_I": self.tau_rec_I, "UI": self.USE_I,
                "Erate": self.ext_rate_E, "Irate": self.ext_rate_I,
                "bg_mu": self.bg_mu, "bg_std": self.bg_std}


@dataclass(frozen=True)
class ParamRange:
    g_E_min: float = 0.05
    g_E_max: float = 4.0
    g_I_min: float = 0.05
    g_I_max: float = 4.0
    tau_rec_E_min: float = 200.0
    tau_rec_E_max: float = 5000.0
    tau_rec_I_min: float = 200.0
    tau_rec_I_max: float = 5000.0
    USE_I_min: float = 0.01
    USE_I_max: float = 0.90
    ext_rate_E_min: float = 0.5
    ext_rate_E_max: float = 25.0
    ext_rate_I_min: float = 1.0
    ext_rate_I_max: float = 50.0
    bg_mu_min: float = 0.0002
    bg_mu_max: float = 0.03
    bg_std_min: float = 0.0001
    bg_std_max: float = 0.03
    max_std_to_mu_ratio: float = 20.0


# Sampled ranges (both networks)
PARAM_RANGE = ParamRange()


def sample_random_conditions(spec: NetworkSpec, n_samples: int, master_seed: int,
                             pr: ParamRange) -> List[Any]:
    """Draw parameter sets sequentially from one generator (order of draws is significant)."""
    rng = np.random.default_rng(master_seed)
    conds: List[Any] = []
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

        if spec.is_e_only:
            conds.append(CondEOnly(
                sample_id=sample_id,
                g_E_base=float(rng.uniform(pr.g_E_min, pr.g_E_max)),
                tau_rec_E=float(rng.uniform(pr.tau_rec_E_min, pr.tau_rec_E_max)),
                ext_rate=float(rng.uniform(pr.ext_rate_E_min, pr.ext_rate_E_max)),
                bg_mu=mu,
                bg_std=std,
            ))
        else:
            conds.append(CondEI(
                sample_id=sample_id,
                g_E_base=float(rng.uniform(pr.g_E_min, pr.g_E_max)),
                g_I_base=float(rng.uniform(pr.g_I_min, pr.g_I_max)),
                tau_rec_E=float(rng.uniform(pr.tau_rec_E_min, pr.tau_rec_E_max)),
                tau_rec_I=float(rng.uniform(pr.tau_rec_I_min, pr.tau_rec_I_max)),
                USE_I=float(rng.uniform(pr.USE_I_min, pr.USE_I_max)),
                ext_rate_E=float(rng.uniform(pr.ext_rate_E_min, pr.ext_rate_E_max)),
                ext_rate_I=float(rng.uniform(pr.ext_rate_I_min, pr.ext_rate_I_max)),
                bg_mu=mu,
                bg_std=std,
            ))
    return conds


def seed_mix(vals: Sequence[int]) -> int:
    """Deterministic 32-bit seed from a list of integers (linear congruential mixing)."""
    x = 0
    for v in vals:
        x = (x * 1664525 + (int(v) & 0xFFFFFFFF) + 1013904223) & 0xFFFFFFFF
    return int(x)


def seed_from_cond(cond: Any, base_seed: int) -> int:
    """Noise seed of one parameter set: (base seed, sample id, quantised parameters)."""
    vals = [int(base_seed), int(cond.sample_id)]
    vals += [int(round(float(x) * scale)) for x, scale in cond.seed_values()]
    return seed_mix(vals)


# ============================================================
# Spike-train analysis
# ============================================================

def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if win <= 1 or x.size == 0:
        return x.copy()
    k = np.ones(int(win), dtype=float) / float(win)
    return np.convolve(x, k, mode="same")


def spike_times_to_binary(spike_times, T_ms=3000.0, dt_ms=0.1, dtype=np.uint8):
    """Convert per-neuron spike-time lists (ms) to a binary (N, T/dt) matrix."""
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
    """CV of the population spike count in sliding windows and mean rate per neuron (Hz)."""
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
    """CV of independent Poisson neurons: CV0 = 1 / sqrt(N_sel * rate_hz * cv_w_ms / 1000)."""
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
    """Bin the spike trains of the selected neurons (rows = neurons, columns = time bins)."""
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
    """Mean zero-lag Pearson correlation over neuron pairs (rows of X).

    Neurons whose binned train is constant (e.g. silent) are excluded because their
    correlation is undefined. Returns (mean correlation, number of neurons used).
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
    """Population bursts: windows with more than `threshold` spikes, merged when overlapping."""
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
    """Mean burst duration (ms) and mean within-burst firing rate of active neurons (Hz)."""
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
    raise ValueError(f"spts shape {spts.shape} does not match N={Nn} on any axis.")


def pop_total_rate_and_max(
    spts,
    dt_ms,
    group_mask,
    window_ms=100.0,
    step_ms=1.0,
    t_start_ms=0.0,
    t_end_ms=None,
):
    """Total spike rate of a neuron group in sliding windows and its maximum (Hz)."""
    group_mask = np.asarray(group_mask, dtype=bool)
    Nn = group_mask.size
    n_group = int(group_mask.sum())
    if n_group == 0:
        raise ValueError("group_mask has no True entries.")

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

    pop_spikes = spts[group_mask, start_idx:end_idx].sum(axis=0).astype(np.int64)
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

    return t_center_ms, rate_total, max_total, t_peak_ms, n_group


def population_rate_hz_from_spts(
    spts: np.ndarray,
    *,
    Nn: int,
    dt_ms: float,
    bin_ms: float = 5.0,
    smooth_ms: float = 0.0,
    neuron_mask: Optional[np.ndarray] = None,
):
    """Population firing rate per neuron (Hz) in bins of `bin_ms` for the selected neurons."""
    sptsNT = _as_neuron_time(spts, Nn)
    if neuron_mask is None:
        neuron_mask = np.ones(Nn, dtype=bool)
    neuron_mask = np.asarray(neuron_mask, dtype=bool)
    if neuron_mask.shape != (Nn,):
        raise ValueError(f"neuron_mask must have shape ({Nn},), got {neuron_mask.shape}")

    X = sptsNT[neuron_mask].astype(np.float32)
    n_sel = X.shape[0]
    if n_sel == 0:
        raise ValueError("neuron_mask selects 0 neurons")

    bin_steps = max(int(round(bin_ms / dt_ms)), 1)
    T_steps_local = X.shape[1]
    T_trim = (T_steps_local // bin_steps) * bin_steps
    if T_trim < bin_steps * 10:
        raise ValueError("Too short data for given bin_ms.")

    X = X[:, :T_trim]
    nbins = T_trim // bin_steps
    Xb = X.reshape(n_sel, nbins, bin_steps)
    spikes_per_bin = Xb.sum(axis=(0, 2))

    bin_s = (bin_steps * dt_ms) * 1e-3
    rate_hz = spikes_per_bin / n_sel / bin_s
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
        float(np.mean(props["prominences"]))
        if "prominences" in props and len(props["prominences"])
        else 0.0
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
    acf = acf[acf.size // 2:]
    if acf[0] <= 0.0:
        return np.nan, info
    acf = acf / acf[0]

    lag_min = max(1, int(np.floor((1.0 / max(fmax, 1e-6)) / dt_s)))
    lag_max = min(len(acf) - 1, int(np.ceil((1.0 / max(fmin, 1e-6)) / dt_s)))
    if lag_max <= lag_min + 1:
        return np.nan, info

    seg = acf[lag_min:lag_max + 1]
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
    """Dominant frequency of the Welch spectrum in [fmin, fmax], with SNR and quality factor."""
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
    """Oscillation flag and frequency of a population-rate trace.

    The frequency is taken from peak intervals, else from the autocorrelation, else from the
    spectrum. The trace is called oscillatory when the frequency is in [fmin, fmax], the
    amplitude criteria are met and at least one of the SNR / autocorrelation / peak-count
    criteria holds.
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

    f_time, info_time = estimate_freq_from_time_peaks(
        tt, ff_s, fmin=fmin, fmax=fmax, smooth_ms=smooth_ms
    )
    f_acf, info_acf = estimate_freq_from_autocorr(
        tt, ff_s, fmin=fmin, fmax=fmax, smooth_ms=smooth_ms
    )
    f_psd, info_psd = estimate_freq_from_psd(
        tt, ff_s, fmin=fmin, fmax=fmax
    )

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
# Network simulation
# ============================================================

def simulate_network(
    *,
    rng: np.random.Generator,
    posts_of: List[np.ndarray],
    USE_col: np.ndarray,
    tau_rec_col: np.ndarray,
    tau_fac_col: np.ndarray,
    tau_s_col: np.ndarray,
    g_col: np.ndarray,
    Erev_col: np.ndarray,
    p_ext: np.ndarray,
    ext_gain: float,
    mu_ge: np.ndarray,
    std_ge: np.ndarray,
    mu_gi: np.ndarray,
    std_gi: np.ndarray,
) -> List[List[float]]:
    """Simulate the LIF network for T_MS and return the spike times (ms) of every neuron.

    Per-neuron arrays (float32, length N) describe the synapses made by each presynaptic
    neuron (release probability, recovery and decay time constants, weight, reversal
    potential), the external Poisson spike probability per step (p_ext) and the OU
    background conductances. `ext_gain` = w_E * U_E / 2 is the conductance of one external
    Poisson spike. Random numbers are drawn from `rng` in a fixed order (background
    initialisation, then per step: external spikes, excitatory and inhibitory OU noise).
    """
    N = USE_col.size

    V = np.full(N, EL, dtype=np.float32)
    refrac_count = np.zeros(N, dtype=np.int32)
    refrac_steps = int(round(REFRAC_MS / DT))

    # Synaptic state for every (post, pre) pair: rows = postsynaptic, columns = presynaptic
    r = np.ones((N, N), dtype=np.float32)                         # vesicle resource
    u = np.broadcast_to(USE_col[None, :], (N, N)).copy()          # utilisation (= U)
    s = np.zeros((N, N), dtype=np.float32)                        # synaptic gating

    spike_times: List[List[float]] = [[] for _ in range(N)]
    spiked_prev = np.zeros(N, dtype=bool)

    dt_over_tau_rec = (DT / tau_rec_col).astype(np.float32)
    dt_over_tau_s = (DT / tau_s_col).astype(np.float32)

    has_fac = bool(np.any(tau_fac_col > 0))
    if has_fac:
        dt_over_tau_fac = np.zeros_like(tau_fac_col, dtype=np.float32)
        m_fac = tau_fac_col > 0
        dt_over_tau_fac[m_fac] = (DT / tau_fac_col[m_fac]).astype(np.float32)

    bg_enabled = bool(BG_OU_CFG.enabled)
    if bg_enabled:
        alpha_ge = np.float32(np.exp(-DT / float(BG_OU_CFG.tau_ge_ms)))
        alpha_gi = np.float32(np.exp(-DT / float(BG_OU_CFG.tau_gi_ms)))
        sqrt_one_minus_a2_ge = np.float32(np.sqrt(max(0.0, 1.0 - float(alpha_ge) ** 2)))
        sqrt_one_minus_a2_gi = np.float32(np.sqrt(max(0.0, 1.0 - float(alpha_gi) ** 2)))
        step_ge = std_ge * sqrt_one_minus_a2_ge
        step_gi = std_gi * sqrt_one_minus_a2_gi

        rho_ge = float(np.clip(BG_OU_CFG.rho_shared_ge, 0.0, 1.0))
        rho_gi = float(np.clip(BG_OU_CFG.rho_shared_gi, 0.0, 1.0))
        sqrt_rho_ge = np.float32(np.sqrt(rho_ge))
        sqrt_1mrho_ge = np.float32(np.sqrt(1.0 - rho_ge))
        sqrt_rho_gi = np.float32(np.sqrt(rho_gi))
        sqrt_1mrho_gi = np.float32(np.sqrt(1.0 - rho_gi))

        clip_nonneg = bool(BG_OU_CFG.clip_nonnegative)
        ErevE_f32 = np.float32(EREV_E)
        ErevI_f32 = np.float32(EREV_I)

        if BG_OU_CFG.init_from_stationary:
            gE_bg = mu_ge + std_ge * rng.standard_normal(N).astype(np.float32)
            gI_bg = mu_gi + std_gi * rng.standard_normal(N).astype(np.float32)
        else:
            gE_bg = mu_ge.copy()
            gI_bg = mu_gi.copy()
        if clip_nonneg:
            gE_bg = np.maximum(gE_bg, 0.0)
            gI_bg = np.maximum(gI_bg, 0.0)

    for t in range(1, T_STEPS):
        # Continuous relaxation of the synaptic variables
        r += (1.0 - r) * dt_over_tau_rec[None, :]
        if has_fac:
            u += (USE_col[None, :] - u) * dt_over_tau_fac[None, :]
        s -= s * dt_over_tau_s[None, :]

        # External Poisson spikes
        ext_spike = (rng.random(N) < p_ext)

        # Spikes of the previous step arrive now (one-step delay)
        pres = np.flatnonzero(spiked_prev)
        for j in pres:
            posts = posts_of[j]
            if posts.size == 0:
                continue

            u_minus = u[posts, j]
            r_minus = r[posts, j]

            if STOCHASTIC_RELEASE:
                k = rng.binomial(N_RELEASE_SITES, np.clip(u_minus, 0.0, 1.0))
                release_amount = k.astype(np.float32) * np.float32(QUANTAL_ALPHA)
            else:
                release_amount = u_minus * r_minus

            s[posts, j] += release_amount
            r[posts, j] = r_minus * (1.0 - u_minus)

            if tau_fac_col[j] > 0.0:
                u[posts, j] = u_minus + USE_col[j] * (1.0 - u_minus)

        gs = s * g_col[None, :]
        sum_gs = gs.sum(axis=1)
        sum_gsE = (gs * Erev_col[None, :]).sum(axis=1)
        Isyn = sum_gsE - V * sum_gs

        # External Poisson spikes act as excitatory conductance pulses
        if np.any(ext_spike):
            Isyn += ext_gain * (EREV_E - V) * ext_spike.astype(np.float32)

        # Ornstein-Uhlenbeck background conductances
        if bg_enabled:
            z = rng.standard_normal(N).astype(np.float32)
            if BG_OU_CFG.rho_shared_ge > 0.0:
                z_shared = np.float32(rng.standard_normal())
                z = sqrt_1mrho_ge * z + sqrt_rho_ge * z_shared
            gE_bg = mu_ge + alpha_ge * (gE_bg - mu_ge) + step_ge * z
            if clip_nonneg:
                gE_bg = np.maximum(gE_bg, 0.0)

            z = rng.standard_normal(N).astype(np.float32)
            if BG_OU_CFG.rho_shared_gi > 0.0:
                z_shared = np.float32(rng.standard_normal())
                z = sqrt_1mrho_gi * z + sqrt_rho_gi * z_shared
            gI_bg = mu_gi + alpha_gi * (gI_bg - mu_gi) + step_gi * z
            if clip_nonneg:
                gI_bg = np.maximum(gI_bg, 0.0)

            Isyn += gE_bg * (ErevE_f32 - V) + gI_bg * (ErevI_f32 - V)

        # Membrane update (forward Euler) and spike/reset
        dV = ((EL - V) / TAU_M + Isyn) * DT
        active = (refrac_count == 0)

        V[active] += dV[active]
        V[~active] = VRESET
        refrac_count[~active] -= 1

        spiked = (V >= VTH) & (refrac_count == 0)
        if np.any(spiked):
            V[spiked] = VRESET
            refrac_count[spiked] = refrac_steps
            t_ms_now = t * DT
            for n_idx in np.flatnonzero(spiked):
                spike_times[n_idx].append(t_ms_now)

        spiked_prev = spiked

    return spike_times


def background_arrays(spec: NetworkSpec, cond: Any):
    """Mean and s.d. (float32, per neuron) of the excitatory and inhibitory OU conductances."""
    N = spec.n
    if spec.is_e_only:
        mu_base = float(cond.bg_mu) * (spec.n_exc_ref - 1) / max(1, (N - 1))
        std_base = float(cond.bg_std) * (spec.n_exc_ref - 1) / max(1, (N - 1))
        mu_ge = np.full(N, BG_EXC_SCALE * mu_base, dtype=np.float32)
        std_ge = np.full(N, BG_EXC_SCALE * std_base, dtype=np.float32)
        mu_gi = np.full(N, BG_INH_SCALE * mu_base, dtype=np.float32)
        std_gi = np.full(N, BG_INH_SCALE * std_base, dtype=np.float32)
    else:
        # Same background for E and I neurons
        mu_base = float(cond.bg_mu) * (spec.n_exc_ref - 1) / max(1, (spec.n_exc - 1))
        std_base = float(cond.bg_std) * (spec.n_exc_ref - 1) / max(1, (spec.n_exc - 1))
        mu_ge = np.full(N, mu_base, dtype=np.float64).astype(np.float32)
        std_ge = np.full(N, std_base, dtype=np.float64).astype(np.float32)
        mu_gi = mu_ge.copy()
        std_gi = std_ge.copy()
    return mu_ge, std_ge, mu_gi, std_gi


# ============================================================
# Hit decision
# ============================================================

def find_decreasing_segment_with_dynamic_thresholds(
    U_list: List[float],
    cv_list: List[float],
    valid_list: List[bool],
    hi_hit_list: List[bool],
    lo_hit_list: List[bool],
    decrease_eps: float = 0.01,
) -> Optional[Dict[str, Any]]:
    """Find the run of consecutive U values with the largest monotonic CV drop.

    Conditions: indices [i..j] with j >= i + 1, cv[k+1] <= cv[k] - decrease_eps, every point
    valid, at least one synchronous (hi_hit) and one desynchronous (lo_hit) point. The
    "sleep" index is the first synchronous point and the "wake" index the first desynchronous
    point after it.
    """
    n = len(U_list)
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
                seg_hi = hi_hit_list[i:j + 1]
                seg_lo = lo_hit_list[i:j + 1]
                if any(seg_hi) and any(seg_lo):
                    drop = float(cv_list[i] - cv_list[j])
                    if drop > best_drop:
                        rel_hi = [k for k, x in enumerate(seg_hi) if x]
                        rel_lo = [k for k, x in enumerate(seg_lo) if x]
                        sleep_rel = rel_hi[0]
                        wake_rel = None
                        for rr in rel_lo:
                            if rr > sleep_rel:
                                wake_rel = rr
                                break
                        if wake_rel is None:
                            wake_rel = rel_lo[-1]

                        best_drop = drop
                        best = {
                            "start_idx": i,
                            "end_idx": j,
                            "sleep_idx": i + sleep_rel,
                            "wake_idx": i + wake_rel,
                            "drop": drop,
                            "max_cv": float(np.nanmax(cv_list[i:j + 1])),
                            "min_cv": float(np.nanmin(cv_list[i:j + 1])),
                        }
    return best


def find_sync_to_desync_transition(cc_df: pd.DataFrame, hit_cfg: HitCriterion) -> Dict[str, Any]:
    """Apply the hit criterion (CV and r_sync) to the metrics of one parameter set."""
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
        U_list=cc_df["Uex"].to_numpy(dtype=float).tolist(),
        cv_list=cv_vals,
        valid_list=valid,
        hi_hit_list=hi_hit,
        lo_hit_list=lo_hit,
        decrease_eps=hit_cfg.decrease_eps,
    )

    out = {
        "hit": False,
        "sleep_idx": -1,
        "wake_idx": -1,
        "sleep_Uex": np.nan,
        "wake_Uex": np.nan,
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
        sleep_idx=int(seg["sleep_idx"]),
        wake_idx=int(seg["wake_idx"]),
        sleep_Uex=float(cc_df.at[int(seg["sleep_idx"]), "Uex"]),
        wake_Uex=float(cc_df.at[int(seg["wake_idx"]), "Uex"]),
        start_idx=int(seg["start_idx"]),
        end_idx=int(seg["end_idx"]),
        drop=float(seg["drop"]),
        max_cv=float(seg["max_cv"]),
        min_cv=float(seg["min_cv"]),
    )
    return out


def summary_fields(spec: NetworkSpec) -> List[Tuple[str, str, bool]]:
    """(name in the summary, metric column, convert non-finite values to NaN) for wake/sleep."""
    x = spec.col_sfx
    fields = [
        ("Uex", "Uex", False),
        ("osc_freq", "osc_freq", True),
        ("mean_freq", "mean_freq", False),
    ]
    if not spec.is_e_only:
        fields.append(("mean_freq_ex", "mean_freq_ex", False))
    fields += [
        (f"rate{x}_hz", f"rate{x}_hz", False),
        (f"cv0{x}", f"cv0{x}", True),
        (f"cv_ratio{x}", f"cv_ratio{x}", True),
        (f"hi_thr{x}", f"cv_hi_thr{x}", True),
        (f"lo_thr{x}", f"cv_lo_thr{x}", True),
        (f"sync_corr{x}", f"sync_corr{x}", True),
        ("max_freq", "max_freq/100ms", False),
    ]
    if not spec.is_e_only:
        fields.append(("max_freq_ex", "max_freq_ex/100ms", False))
    fields.append(("m_burst_dur", "mean_burst_duration", False))
    if not spec.is_e_only:
        fields.append(("m_burst_dur_ex", "mean_burst_duration_ex", False))
    fields.append(("m_burst_freq", "mean_burst_freq", False))
    if not spec.is_e_only:
        fields.append(("m_burst_freq_ex", "mean_burst_freq_ex", False))
    fields.append((f"cv{x}", f"cv{x}", True))
    return fields


def summarize_hit_row(spec: NetworkSpec, cond: Any, cc_df: pd.DataFrame,
                      trans: Dict[str, Any]) -> Dict[str, Any]:
    """One summary row: parameters plus the metrics at the sleep-like and wake-like U values."""
    sleep_idx = int(trans["sleep_idx"])
    wake_idx = int(trans["wake_idx"])

    base = cond.summary_params()
    base.update({
        "seg_start_idx": int(trans.get("start_idx", -1)),
        "seg_end_idx": int(trans.get("end_idx", -1)),
        "cv_drop": float(trans.get("drop", np.nan)) if np.isfinite(trans.get("drop", np.nan)) else np.nan,
    })

    fields = summary_fields(spec)
    if sleep_idx < 0 or wake_idx < 0:
        for name, _, _ in fields:
            base[f"wake_{name}"] = np.nan
            base[f"sleep_{name}"] = np.nan
        base["bifur_flag"] = 0
        return base

    for name, col, finite_only in fields:
        for state, idx in (("wake", wake_idx), ("sleep", sleep_idx)):
            v = cc_df.at[idx, col]
            if finite_only:
                base[f"{state}_{name}"] = float(v) if np.isfinite(v) else np.nan
            else:
                base[f"{state}_{name}"] = float(v)
    base["bifur_flag"] = 1
    return base


def hit_summary_columns(spec: NetworkSpec, cond_cls) -> List[str]:
    """Column order of hits_summary.csv (used when there is no hit)."""
    dummy = cond_cls(**{f: 0 for f in cond_cls.__dataclass_fields__})
    cols = list(dummy.summary_params().keys()) + ["seg_start_idx", "seg_end_idx", "cv_drop"]
    for name, _, _ in summary_fields(spec):
        cols += [f"wake_{name}", f"sleep_{name}"]
    return cols + ["bifur_flag"]


# ============================================================
# One parameter set
# ============================================================

@dataclass(frozen=True)
class RunContext:
    spec: NetworkSpec
    base_seed: int
    out_root: Path
    overwrite: bool

    @property
    def csv_dir(self) -> Path:
        return self.out_root / "csv"

    @property
    def pdf_dir(self) -> Path:
        return self.out_root / "pdf"

    @property
    def hit_dir(self) -> Path:
        return self.out_root / "hits"


def _bg_ou_file_tag(cfg: BGConductanceOUConfig) -> str:
    if not cfg.enabled:
        return "bgOUoff"
    return f"bgOU_tau{cfg.tau_ge_ms:.1f}-{cfg.tau_gi_ms:.1f}"


def _make_raster_fig(spike_times, is_exc, title: str, tlim_ms=None):
    """Raster plot (excitatory neurons blue, inhibitory neurons orange)."""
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
            color = "tab:blue" if is_exc[n] else "tab:orange"
            ax.vlines(st, row, row + 0.5, color=color, lw=1.0, rasterized=True)
        row += 1

    ax.set_title(title)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron index")
    if tlim_ms is not None:
        ax.set_xlim((t0, t1))
    fig.tight_layout()
    return fig


def _sync_cfg(spec: NetworkSpec) -> Dict[str, Any]:
    return {"SYNC_BIN_MS": SYNC_BIN_MS, "SYNC_BINARY": SYNC_BINARY,
            "SYNC_ON_POPULATION": spec.sync_population}


def run_one_condition(cond: Any, ctx: RunContext) -> Dict[str, Any]:
    """Simulate one parameter set for all U_E values, evaluate it and write its outputs."""
    spec = ctx.spec
    N = spec.n
    N_E = spec.n_exc
    hit_cfg = _hit_criterion_for_suffix(spec.col_sfx)
    prefix = cond.file_prefix()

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
        rng = np.random.default_rng(seed_from_cond(cond, ctx.base_seed))
        posts_of = build_connectivity(spec)

        is_exc = np.zeros(N, dtype=bool)
        is_exc[:N_E] = True

        # Synaptic weights scaled to the reference network size
        g_E_eff = float(cond.g_E_base) * (spec.n_exc_ref - 1) / max(1, (N_E - 1))
        if spec.is_e_only:
            g_I_eff = 0.0
        else:
            g_I_eff = float(cond.g_I_base) * (spec.n_inh_ref - 1) / max(1, (spec.n_inh - 1))

        mu_ge, std_ge, mu_gi, std_gi = background_arrays(spec, cond)

        if spec.is_e_only:
            p_ext = np.full(N, cond.ext_rate * (DT * 1e-3), dtype=np.float32)
        else:
            p_ext = np.where(is_exc, cond.ext_rate_E, cond.ext_rate_I).astype(np.float32) * (DT * 1e-3)

        rows: Dict[str, list] = {k: [] for k in (
            "osc", "osc_freq", "mean_freq", "max_freq", "m_burst_dur", "m_burst_freq",
            "cv", "rate", "cv0", "hi_thr", "lo_thr", "ratio",
            "sync_corr", "sync_n_valid", "sync_hi_hit", "sync_lo_hit",
            "hi_hit", "lo_hit", "valid",
            "mean_freq_ex", "max_freq_ex", "m_burst_dur_ex", "m_burst_freq_ex",
        )}

        with PdfPages(tmp_pdf) as pdf:
            for USE_E in U_E_VALUES:
                if spec.is_e_only:
                    USE_col = np.full(N, USE_E, dtype=np.float32)
                    tau_rec_col = np.full(N, cond.tau_rec_E, dtype=np.float32)
                    tau_fac_col = np.full(N, TAU_FAC_E, dtype=np.float32)
                    tau_s_col = np.full(N, TAU_S_E, dtype=np.float32)
                    g_col = np.full(N, g_E_eff, dtype=np.float32)
                    Erev_col = np.full(N, EREV_E, dtype=np.float32)
                else:
                    USE_col = np.where(is_exc, USE_E, float(cond.USE_I)).astype(np.float32)
                    tau_rec_col = np.where(is_exc, cond.tau_rec_E, cond.tau_rec_I).astype(np.float32)
                    tau_fac_col = np.where(is_exc, TAU_FAC_E, TAU_FAC_I).astype(np.float32)
                    tau_s_col = np.where(is_exc, TAU_S_E, TAU_S_I).astype(np.float32)
                    g_col = np.where(is_exc, g_E_eff, g_I_eff).astype(np.float32)
                    Erev_col = np.where(is_exc, EREV_E, EREV_I).astype(np.float32)

                spike_times = simulate_network(
                    rng=rng,
                    posts_of=posts_of,
                    USE_col=USE_col,
                    tau_rec_col=tau_rec_col,
                    tau_fac_col=tau_fac_col,
                    tau_s_col=tau_s_col,
                    g_col=g_col,
                    Erev_col=Erev_col,
                    p_ext=p_ext,
                    ext_gain=g_E_eff * (0.5 * float(USE_E)),
                    mu_ge=mu_ge, std_ge=std_ge, mu_gi=mu_gi, std_gi=std_gi,
                )

                if spec.is_e_only:
                    net_label = f"(N={N}, E-only recurrent network)"
                else:
                    net_label = f"(NE={N_E}, NI={spec.n_inh})"
                fig = _make_raster_fig(
                    spike_times,
                    is_exc,
                    title=(f"sample={cond.sample_id}  Uex={USE_E:.2f}  {net_label}  "
                           f"{_bg_ou_file_tag(BG_OU_CFG)}"),
                    tlim_ms=(0, T_END_MS),
                )
                pdf.savefig(fig, dpi=200)
                plt.close(fig)

                m = analyze_spikes(spike_times, spec, hit_cfg)
                for k, v in m.items():
                    rows[k].append(v)

        x = spec.col_sfx
        columns = {
            "Uex": U_E_VALUES,
            "osc": np.asarray(rows["osc"], dtype=np.uint8),
            "osc_freq": np.asarray(rows["osc_freq"], dtype=float),
            "mean_freq": np.asarray(rows["mean_freq"], dtype=float),
            "max_freq/100ms": np.asarray(rows["max_freq"], dtype=float),
            "mean_burst_duration": np.asarray(rows["m_burst_dur"], dtype=float),
            "mean_burst_freq": np.asarray(rows["m_burst_freq"], dtype=float),

            f"cv{x}": np.asarray(rows["cv"], dtype=float),
            f"rate{x}_hz": np.asarray(rows["rate"], dtype=float),
            f"cv0{x}": np.asarray(rows["cv0"], dtype=float),
            f"cv_hi_thr{x}": np.asarray(rows["hi_thr"], dtype=float),
            f"cv_lo_thr{x}": np.asarray(rows["lo_thr"], dtype=float),
            f"cv_ratio{x}": np.asarray(rows["ratio"], dtype=float),

            f"sync_corr{x}": np.asarray(rows["sync_corr"], dtype=float),
            f"sync_n_valid{x}": np.asarray(rows["sync_n_valid"], dtype=int),
            f"sync_hi_hit{x}": np.asarray(rows["sync_hi_hit"], dtype=np.uint8),
            f"sync_lo_hit{x}": np.asarray(rows["sync_lo_hit"], dtype=np.uint8),

            f"hi_hit{x}": np.asarray(rows["hi_hit"], dtype=np.uint8),
            f"lo_hit{x}": np.asarray(rows["lo_hit"], dtype=np.uint8),
            f"valid{x}": np.asarray(rows["valid"], dtype=np.uint8),
        }
        if not spec.is_e_only:
            columns.update({
                "mean_freq_ex": np.asarray(rows["mean_freq_ex"], dtype=float),
                "max_freq_ex/100ms": np.asarray(rows["max_freq_ex"], dtype=float),
                "mean_burst_duration_ex": np.asarray(rows["m_burst_dur_ex"], dtype=float),
                "mean_burst_freq_ex": np.asarray(rows["m_burst_freq_ex"], dtype=float),
            })
        df = pd.DataFrame(columns)
        df.to_csv(tmp_csv, index=False)

        trans = find_sync_to_desync_transition(df, hit_cfg)
        hit_row = summarize_hit_row(spec, cond, df, trans)

        meta = {
            "status": "ok",
            "sample_id": cond.sample_id,
            "params": asdict(cond),
            "csv_path": str(out_csv),
            "pdf_path": str(out_pdf),
            "hit": bool(trans["hit"]),
            "sleep_idx": int(trans["sleep_idx"]),
            "wake_idx": int(trans["wake_idx"]),
            "sleep_Uex": None if not np.isfinite(hit_row.get("sleep_Uex", np.nan)) else float(hit_row["sleep_Uex"]),
            "wake_Uex": None if not np.isfinite(hit_row.get("wake_Uex", np.nan)) else float(hit_row["wake_Uex"]),
            "transition": trans,
            "hit_row": hit_row,
            "hit_cfg": asdict(hit_cfg),
            "sync_cfg": _sync_cfg(spec),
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
                        "hit_cfg": asdict(hit_cfg),
                        "sync_cfg": _sync_cfg(spec),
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
            "sleep_idx": -1,
            "wake_idx": -1,
            "sleep_Uex": None,
            "wake_Uex": None,
            "error": repr(e),
        }
        try:
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(err_meta, f, ensure_ascii=False, indent=2)
            os.replace(tmp_meta, out_meta)
        except Exception:
            pass

        return err_meta


def analyze_spikes(spike_times: List[List[float]], spec: NetworkSpec,
                   hit_cfg: HitCriterion) -> Dict[str, Any]:
    """Metrics of one simulation (one U_E value)."""
    N = spec.n
    N_E = spec.n_exc
    is_exc = np.zeros(N, dtype=bool)
    is_exc[:N_E] = True

    spts = spike_times_to_binary(spike_times, T_ms=T_MS, dt_ms=DT).astype(np.uint8)

    # CV, rate and CV0 of all neurons in the analysis window
    cv_pop, rate_hz = evaluate_population_cv_from_spts(
        spts,
        N_sel=N,
        dt_ms=DT,
        t_start_ms=T_START_MS,
        t_end_ms=T_END_MS,
        cv_w_ms=CV_W_MS,
        moving_ms=MOVING_MS,
    )
    cv0 = cv0_from_rate(rate_hz=rate_hz, N_sel=N, cv_w_ms=CV_W_MS)
    hi_thr = hit_cfg.sync_factor * cv0 if np.isfinite(cv0) else np.nan
    lo_thr = hit_cfg.desync_factor * cv0 if np.isfinite(cv0) else np.nan
    ratio = cv_pop / cv0 if np.isfinite(cv_pop) and np.isfinite(cv0) and cv0 > 0.0 else np.nan

    # Zero-lag correlation of all neurons (5-ms binary bins)
    Xsync, _, _ = build_binned_spike_matrix(
        spk_times=spike_times,
        neuron_indices=np.arange(N, dtype=int),
        t_start_ms=T_START_MS,
        t_end_ms=T_END_MS,
        bin_ms=SYNC_BIN_MS,
        binary=SYNC_BINARY,
    )
    sync_corr, n_valid_sync = mean_pairwise_zero_lag_corr(Xsync)

    sync_hi_hit = bool(np.isfinite(sync_corr) and (sync_corr >= hit_cfg.sync_corr_hi))
    sync_lo_hit = bool(np.isfinite(sync_corr) and (sync_corr <= hit_cfg.sync_corr_lo))

    # Synchronous / desynchronous: both the CV and the correlation criterion must hold
    hi_hit = bool(np.isfinite(cv_pop) and np.isfinite(hi_thr) and (cv_pop >= hi_thr) and sync_hi_hit)
    lo_hit = bool(np.isfinite(cv_pop) and np.isfinite(lo_thr) and (cv_pop <= lo_thr) and sync_lo_hit)
    valid = bool(
        np.isfinite(cv_pop)
        and np.isfinite(cv0)
        and np.isfinite(sync_corr)
        and (rate_hz >= hit_cfg.min_rate_hz)
    )

    out: Dict[str, Any] = {
        "cv": cv_pop, "rate": rate_hz, "cv0": cv0, "hi_thr": hi_thr, "lo_thr": lo_thr,
        "ratio": ratio, "sync_corr": sync_corr, "sync_n_valid": n_valid_sync,
        "sync_hi_hit": sync_hi_hit, "sync_lo_hit": sync_lo_hit,
        "hi_hit": hi_hit, "lo_hit": lo_hit, "valid": valid,
    }

    # Recorded metrics (not used for the hit decision)
    bursts = detect_bursts(spts, dt_ms=DT, window_ms=BURST_WINDOW_MS, moving_ms=BURST_MOVING_MS,
                           threshold=BURST_THRESHOLD)
    out["m_burst_dur"], out["m_burst_freq"] = burst_dur_freq(bursts, spts, DT)

    dur_s_total = T_MS * 1e-3
    out["mean_freq"] = float(np.mean([len(spike_times[i]) / dur_s_total for i in range(N)]))

    _, _, max_all, _, _ = pop_total_rate_and_max(
        spts, dt_ms=DT, group_mask=np.ones(N, dtype=bool),
        window_ms=100.0, step_ms=1.0, t_start_ms=T_START_MS, t_end_ms=T_END_MS,
    )
    out["max_freq"] = max_all

    if not spec.is_e_only:
        bursts_ex = detect_bursts(spts[:N_E, :], dt_ms=DT, window_ms=BURST_WINDOW_MS,
                                  moving_ms=BURST_MOVING_MS, threshold=BURST_THRESHOLD)
        out["m_burst_dur_ex"], out["m_burst_freq_ex"] = burst_dur_freq(bursts_ex, spts[:N_E, :], DT)
        out["mean_freq_ex"] = float(np.mean([len(spike_times[i]) / dur_s_total for i in range(N_E)]))
        _, _, max_e, _, _ = pop_total_rate_and_max(
            spts, dt_ms=DT, group_mask=is_exc,
            window_ms=100.0, step_ms=1.0, t_start_ms=T_START_MS, t_end_ms=T_END_MS,
        )
        out["max_freq_ex"] = max_e

    # Oscillation of the excitatory population rate (5-ms bins)
    t_rate, rate_trace = population_rate_hz_from_spts(
        spts, Nn=N, dt_ms=DT, bin_ms=5.0, smooth_ms=0.0, neuron_mask=is_exc,
    )
    is_osc, f_osc, _ = detect_oscillation_and_freq(t_rate, rate_trace, OSC_DETECTION_CFG)
    out["osc"] = bool(is_osc)
    out["osc_freq"] = float(f_osc) if np.isfinite(f_osc) else np.nan
    return out


# ============================================================
# Main
# ============================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Random parameter search of LIF networks with vesicle depletion "
                    "(sleep-like to wake-like transition as U_E increases).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--network", choices=sorted(NETWORKS), required=True,
                   help="e_only: 80 excitatory neurons; e_i: 64 excitatory + 16 inhibitory neurons.")
    p.add_argument("--seed", type=int, required=True,
                   help="Run seed: base of the per-parameter-set noise seeds and name of the "
                        "output folder seed_<seed>. Published runs: e_only 1; e_i 1 and 100000.")
    p.add_argument("--n_samples", type=int, default=None,
                   help="Number of parameter sets (default: 300000 e_only, 100000 e_i).")
    p.add_argument("--master_seed", type=int, default=None,
                   help="Seed of the parameter sampler (default: seed + 12345).")
    p.add_argument("--sample_ids", type=int, nargs="+", default=None,
                   help="Simulate only these sample ids (parameters are identical to the full run).")
    p.add_argument("--n_proc", type=int, default=None,
                   help="Number of worker processes (default: 15 e_only, 12 e_i).")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Output folder (default: outputs/lif_random_search_<network> next to this script).")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute parameter sets that already have outputs (default: skip them).")
    p.add_argument("--start_method", choices=["fork", "spawn", "forkserver"], default="fork",
                   help="Multiprocessing start method.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    spec = NETWORKS[args.network]

    master_seed = args.master_seed if args.master_seed is not None else args.seed + 12345
    n_samples = args.n_samples if args.n_samples is not None else spec.default_n_samples
    n_proc = args.n_proc if args.n_proc is not None else spec.default_n_proc

    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        out_dir = SCRIPT_DIR / "outputs" / f"lif_random_search_{spec.name}"
    out_root = Path(out_dir) / f"seed_{args.seed}"
    ctx = RunContext(spec=spec, base_seed=int(args.seed), out_root=out_root, overwrite=bool(args.overwrite))
    for d in (ctx.out_root, ctx.csv_dir, ctx.pdf_dir, ctx.hit_dir):
        d.mkdir(parents=True, exist_ok=True)

    hit_cfg = _hit_criterion_for_suffix(spec.col_sfx)
    print(f"[network] {spec.name}: N_E={spec.n_exc}, N_I={spec.n_inh}")
    print(f"[random-search] seed={args.seed}, master_seed={master_seed}, "
          f"n_samples={n_samples}, n_proc={n_proc}")
    print(f"[hit-cfg] sync_factor={hit_cfg.sync_factor}, desync_factor={hit_cfg.desync_factor}, "
          f"cv_w={CV_W_MS} ms, moving={MOVING_MS} ms, min_rate_hz={hit_cfg.min_rate_hz}")
    print(f"[hit-cfg] sync_corr_hi={hit_cfg.sync_corr_hi}, sync_corr_lo={hit_cfg.sync_corr_lo}, "
          f"sync_bin_ms={SYNC_BIN_MS} ms, sync_binary={SYNC_BINARY}")
    print(f"[output] {ctx.out_root}")

    conds = sample_random_conditions(spec, n_samples, master_seed, PARAM_RANGE)
    if args.sample_ids is not None:
        wanted = set(int(i) for i in args.sample_ids)
        bad = sorted(i for i in wanted if i < 0 or i >= n_samples)
        if bad:
            raise SystemExit(f"sample ids outside 0..{n_samples - 1}: {bad}")
        conds = [c for c in conds if c.sample_id in wanted]

    worker = functools.partial(run_one_condition, ctx=ctx)
    results = []
    mp_ctx = get_context(args.start_method)
    with mp_ctx.Pool(processes=n_proc, maxtasksperchild=1) as pool:
        for i, meta in enumerate(pool.imap_unordered(worker, conds, chunksize=1), start=1):
            results.append(meta)
            if i % 10 == 0 or i == len(conds):
                print(f"[random-search] done={i}/{len(conds)}  sample={meta.get('sample_id')}  "
                      f"status={meta.get('status')}  hit={meta.get('hit')}", flush=True)

    results = sorted(results, key=lambda x: int(x.get("sample_id", -1)))

    cond_cls = CondEOnly if spec.is_e_only else CondEI
    param_keys = list(cond_cls(**{f: 0 for f in cond_cls.__dataclass_fields__}).summary_params().keys())
    field_of = {"gE": "g_E_base", "gI": "g_I_base", "tau_rec_E": "tau_rec_E", "tau_rec_I": "tau_rec_I",
                "UI": "USE_I", "bg_mu": "bg_mu", "bg_std": "bg_std",
                "Erate": "ext_rate" if spec.is_e_only else "ext_rate_E", "Irate": "ext_rate_I"}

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
        row.update({k: params.get(field_of[k]) for k in param_keys if k != "sample_id"})

        hit_row = meta.get("hit_row", {})
        if isinstance(hit_row, dict):
            row.update(hit_row)
            if bool(meta.get("hit", False)):
                hit_rows.append(hit_row)
        all_rows.append(row)

    all_df = pd.DataFrame(all_rows)
    all_df.to_csv(ctx.out_root / "all_samples_summary.csv", index=False)

    if len(hit_rows) > 0:
        hit_df = pd.DataFrame(hit_rows).sort_values(["sample_id"]).reset_index(drop=True)
    else:
        hit_df = pd.DataFrame(columns=hit_summary_columns(spec, cond_cls))
    hit_df.to_csv(ctx.out_root / "hits_summary.csv", index=False)

    n_ok = int(np.sum(all_df["status"] == "ok")) if len(all_df) else 0
    n_hit = int(np.sum(all_df["hit"] == 1)) if len(all_df) else 0
    print(f"[random-search] finished. ok={n_ok}, hit={n_hit}, total={len(all_df)}")
    print(f"[random-search] all summary : {ctx.out_root / 'all_samples_summary.csv'}")
    print(f"[random-search] hit summary : {ctx.out_root / 'hits_summary.csv'}")
    print(f"[random-search] hit dir     : {ctx.hit_dir}")


if __name__ == "__main__":
    main()
