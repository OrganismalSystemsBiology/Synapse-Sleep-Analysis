#!/usr/bin/env python3
"""
Representative dynamics of the excitatory-only LIF network
with an effective AIS spike-initiation term (EIF) and short-term depression, for
different release probabilities U and spike-initiation success factors a (alpha_AIS).

Published conditions (all other parameters from sample 580 of the AIS-EIF random
search with master seed 1, ../parameters/lif_ais_eif_representative_sample000580.json):
    Standard : U = 0.05294, alpha_AIS = 0.1
    Low U    : U = 0.01,    alpha_AIS = 0.1
    Low a    : U = 0.05294, alpha_AIS = 0.05
(U = 0.05294 is the sampled U_E = 0.052941... of sample 580 rounded to 4 significant
digits; the rounded value is what was simulated for the figure.)

For every condition the script saves one figure with
    left : spike raster (1.5-6.5 s),
    right: population firing rate (20-ms bins, Hz per neuron; blue, 0-200 Hz) and the
           vesicle resource r(t) of a representative recurrent synapse (orange).

Model: identical to lif_ais_eif_random_search.py (N = 80, p = 0.2, connectivity seed 3,
dt = 0.1 ms, 11.5 s; EIF term alpha_AIS*(DeltaT/tau_m)*exp((V - VT)/DeltaT) with
VT = -55 mV, DeltaT = 2 mV, spike cut-off -30 mV; Tsodyks-Markram depression;
external Poisson and OU background conductances), with one difference in the noise
seed: here the seed is derived from the search seed and the parameter values WITHOUT
U (and without alpha_AIS), so all conditions share the same external-Poisson and
background-noise realization. The representative trajectories therefore differ from
the alpha_AIS sweep that was run inside the random search.
The tracked synapses (for r(t)) are 5 randomly chosen connected pairs
(numpy default_rng(0)); the first one (post 20, pre 79) is plotted.

Outputs (default: ./outputs/representative_dynamics/)
-----------------------------------------------------
<label>_U<U>_alphaAIS<a>_raster_rate_resource.svg / .png
<label>_U<U>_alphaAIS<a>_simulation.npz
    (spike_times, binary spike matrix spts, r_times, r_trace, tracked_synapses)
summary.csv                 mean firing rate per condition
run_settings.json           settings of the run

Usage
-----
    python3 fixed_alpha_ais_vary_U.py                   # the three published conditions
    python3 fixed_alpha_ais_vary_U.py --conditions "Standard:0.05294:0.1,Low_U:0.01:0.1"
    python3 fixed_alpha_ais_vary_U.py --alpha-AIS 0.1 --u-values 0.05294,0.02,0.01
    python3 fixed_alpha_ais_vary_U.py --condition-json <search>/seed_<N>/hits/sample<id>/condition.json

Runtime: about 20 s per condition on one CPU core.
Dependencies: numpy, pandas, matplotlib (tested with Python 3.8, numpy 1.22,
pandas 1.5, matplotlib 3.7).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import gridspec  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONDITION_JSON = (SCRIPT_DIR / ".." / "parameters" / "lif_ais_eif_representative_sample000580.json").resolve()
DEFAULT_SEARCH_SEED = 1  # master seed of the search that produced sample 580
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "representative_dynamics"

# ============================================================
# Network and simulation settings
# ============================================================
N = 80
N0 = 80
T_MS = 11500.0
DT_MS = 0.1
T_STEPS = int(round(T_MS / DT_MS))

P_CONN = 0.20
NETWORK_SEED = 3

# Membrane / EIF
EL_MV = -65.0
VRESET_MV = -65.0
TAU_M_MS = 20.0
REFRAC_MS = 2.0
EIF_EXP_CLIP_MIN = -50.0
EIF_EXP_CLIP_MAX = 20.0

# Synapse / short-term depression (no facilitation, deterministic release)
TAU_S_E_MS = 3.0
EREV_E_MV = 0.0
EREV_I_BG_MV = -70.0

# Background OU conductance scaling
BG_EXC_SCALE = 1.0
BG_INH_SCALE = 1.0

# Recording of the vesicle resource r of selected synapses
N_TRACK_SYNAPSES = 5
TRACK_SYNAPSE_SEED = 0
R_RECORD_EVERY = 10  # every 10 steps = 1 ms
REPRESENTATIVE_SYNAPSE_INDEX = 0

# Published conditions: (label, U, alpha_AIS)
PUBLISHED_CONDITIONS = [
    ("Standard", 0.05294, 0.1),
    ("Low_U", 0.01, 0.1),
    ("Low_a", 0.05294, 0.05),
]
DEFAULT_ALPHA_AIS = 0.1  # used with --u-values
DEFAULT_POPULATION_RATE_YLIM = (0.0, 200.0)
DEFAULT_RASTER_TLIM_MS = (1500.0, 6500.0)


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
class AISEIFConfig:
    VT_AIS: float = -55.0
    DeltaT_AIS: float = 2.0
    Vspike_cutoff: float = -30.0
    common_noise_across_conditions: bool = True


@dataclass(frozen=True)
class BGConductanceOUConfig:
    tau_ge_ms: float = 5.0
    tau_gi_ms: float = 10.0
    # Fixed choices: stationary initial values, conductances clipped at zero.


BG_OU_CFG = BGConductanceOUConfig()


# ============================================================
# Loading and reproducibility
# ============================================================
def infer_seed_from_path(path: Path) -> int:
    """Return N from a 'seed_<N>' component of a search-output path."""
    for part in reversed(path.parts):
        m = re.fullmatch(r"seed_(\d+)", part)
        if m:
            return int(m.group(1))
    raise ValueError("Could not infer the search seed from the path. Specify it explicitly with --seed.")


def load_condition_json(condition_json_path: str | Path) -> Tuple[Cond, AISEIFConfig, Dict[str, Any]]:
    """Read a hit's condition.json (as written by lif_ais_eif_random_search.py)."""
    path = Path(condition_json_path)
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if "params" not in raw:
        raise KeyError("condition.json does not contain a 'params' object.")

    p = raw["params"]
    required = ["sample_id", "g_E_base", "tau_rec_E", "U_E", "ext_rate", "bg_mu", "bg_std"]
    missing = [key for key in required if key not in p]
    if missing:
        raise KeyError(f"Missing condition parameters: {missing}")

    cond = Cond(
        sample_id=int(p["sample_id"]),
        g_E_base=float(p["g_E_base"]),
        tau_rec_E=float(p["tau_rec_E"]),
        U_E=float(p["U_E"]),
        ext_rate=float(p["ext_rate"]),
        bg_mu=float(p["bg_mu"]),
        bg_std=float(p["bg_std"]),
    )

    a = raw.get("ais_eif_cfg", {})
    ais_cfg = AISEIFConfig(
        VT_AIS=float(a.get("VT_AIS", -55.0)),
        DeltaT_AIS=float(a.get("DeltaT_AIS", 2.0)),
        Vspike_cutoff=float(a.get("Vspike_cutoff", -30.0)),
        common_noise_across_conditions=bool(a.get("COMMON_NOISE_ACROSS_AIS", True)),
    )
    return cond, ais_cfg, raw


def seed_from_cond_without_U(cond: Cond, base_seed: int) -> int:
    """Noise seed from the search seed and the parameters, excluding U and alpha_AIS,
    so that every U / alpha_AIS condition uses the same noise realization."""

    def q(x: float, scale: int) -> int:
        return int(round(float(x) * scale))

    values = [
        int(base_seed),
        int(cond.sample_id),
        q(cond.g_E_base, 10**6),
        q(cond.tau_rec_E, 10**2),
        q(cond.ext_rate, 10**3),
        q(cond.bg_mu, 10**7),
        q(cond.bg_std, 10**7),
    ]

    x = 0
    for value in values:
        x = (x * 1664525 + (value & 0xFFFFFFFF) + 1013904223) & 0xFFFFFFFF
    return int(x)


def build_fixed_network() -> Tuple[np.ndarray, List[np.ndarray]]:
    """Recurrent E->E connectivity W[post, pre] (same as in the random search)."""
    rng = np.random.default_rng(NETWORK_SEED)
    W = rng.random((N, N)) < P_CONN
    np.fill_diagonal(W, False)
    posts_of = [np.flatnonzero(W[:, pre]) for pre in range(N)]
    return W, posts_of


def choose_tracked_synapses(W: np.ndarray, n_track: int = N_TRACK_SYNAPSES, seed: int = TRACK_SYNAPSE_SEED) -> np.ndarray:
    """Randomly choose connected (post, pre) pairs whose resource r(t) is recorded."""
    connected = np.argwhere(W)
    if connected.shape[0] == 0:
        raise RuntimeError("No recurrent E-to-E connections were generated.")
    n_select = min(int(n_track), int(connected.shape[0]))
    rng = np.random.default_rng(seed)
    selected = connected[rng.choice(connected.shape[0], size=n_select, replace=False)]
    return selected[np.lexsort((selected[:, 1], selected[:, 0]))]


# ============================================================
# Spike helpers
# ============================================================
def spike_times_to_binary(spike_times: Sequence[Sequence[float]], T_ms: float = T_MS, dt_ms: float = DT_MS) -> np.ndarray:
    """Binary neuron x time-step spike matrix."""
    n_bins = int(np.floor(T_ms / dt_ms))
    out = np.zeros((len(spike_times), n_bins), dtype=np.uint8)
    for neuron, times in enumerate(spike_times):
        if times is None or len(times) == 0:
            continue
        t = np.asarray(times, dtype=float)
        mask = (t >= 0.0) & (t < T_ms)
        if not np.any(mask):
            continue
        idx = np.rint(t[mask] / dt_ms).astype(int)
        idx = np.unique(np.clip(idx, 0, n_bins - 1))
        out[neuron, idx] = 1
    return out


def flatten_spike_times(spike_times: Sequence[Sequence[float]], t_start_ms: float, t_end_ms: float) -> np.ndarray:
    arrays = []
    for times in spike_times:
        ts = np.asarray(times, dtype=float)
        ts = ts[(ts >= t_start_ms) & (ts < t_end_ms)]
        if ts.size:
            arrays.append(ts)
    if not arrays:
        return np.empty(0, dtype=float)
    out = np.concatenate(arrays)
    out.sort()
    return out


def population_rate_series_binned(
    spike_times: Sequence[Sequence[float]],
    t_start_ms: float,
    t_end_ms: float,
    bin_ms: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Population firing rate per neuron (Hz) in non-overlapping bins."""
    edges = np.arange(t_start_ms, t_end_ms + bin_ms, bin_ms, dtype=float)
    if edges[-1] < t_end_ms:
        edges = np.append(edges, t_end_ms)
    counts, _ = np.histogram(flatten_spike_times(spike_times, t_start_ms, t_end_ms), bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rate = counts.astype(float) / N / (bin_ms * 1e-3)
    return centers, rate


def mean_firing_rate(spike_times: Sequence[Sequence[float]]) -> float:
    """Mean firing rate over the whole 11.5-s simulation (Hz per neuron)."""
    return float(np.mean([len(ts) / (T_MS * 1e-3) for ts in spike_times]))


# ============================================================
# Simulation
# ============================================================
def run_one_condition(
    cond: Cond,
    ais_cfg: AISEIFConfig,
    alpha_AIS: float,
    base_seed: int,
    W: np.ndarray,
    posts_of: List[np.ndarray],
    tracked_synapses: np.ndarray,
) -> Dict[str, Any]:
    """Simulate one (U = cond.U_E, alpha_AIS) condition and record spikes and r(t)."""
    rng_seed = seed_from_cond_without_U(cond, base_seed)
    if not ais_cfg.common_noise_across_conditions:
        rng_seed = (rng_seed + int(round(cond.U_E * 10**6))) & 0xFFFFFFFF
    rng = np.random.default_rng(rng_seed)

    g_E_eff = cond.g_E_base * (N0 - 1) / max(1, N - 1)
    mu_base = cond.bg_mu * (N0 - 1) / max(1, N - 1)
    std_base = cond.bg_std * (N0 - 1) / max(1, N - 1)

    use_col = np.full(N, cond.U_E, dtype=np.float32)
    tau_rec_col = np.full(N, cond.tau_rec_E, dtype=np.float32)
    tau_s_col = np.full(N, TAU_S_E_MS, dtype=np.float32)
    g_col = np.full(N, g_E_eff, dtype=np.float32)

    V = np.full(N, EL_MV, dtype=np.float32)
    refrac_count = np.zeros(N, dtype=np.int32)
    refrac_steps = int(round(REFRAC_MS / DT_MS))

    # Synaptic state matrices: rows = post, columns = pre
    r = np.ones((N, N), dtype=np.float32)
    u = np.broadcast_to(use_col[None, :], (N, N)).copy()
    s = np.zeros((N, N), dtype=np.float32)

    spike_times: List[List[float]] = [[] for _ in range(N)]
    spiked_prev = np.zeros(N, dtype=bool)
    p_ext = np.full(N, cond.ext_rate * DT_MS * 1e-3, dtype=np.float32)

    dt_over_tau_rec = (DT_MS / tau_rec_col).astype(np.float32)
    dt_over_tau_s = (DT_MS / tau_s_col).astype(np.float32)

    alpha_ge = np.float32(np.exp(-DT_MS / BG_OU_CFG.tau_ge_ms))
    alpha_gi = np.float32(np.exp(-DT_MS / BG_OU_CFG.tau_gi_ms))
    step_factor_ge = np.float32(np.sqrt(max(0.0, 1.0 - float(alpha_ge) ** 2)))
    step_factor_gi = np.float32(np.sqrt(max(0.0, 1.0 - float(alpha_gi) ** 2)))

    mu_ge = np.full(N, BG_EXC_SCALE * mu_base, dtype=np.float32)
    mu_gi = np.full(N, BG_INH_SCALE * mu_base, dtype=np.float32)
    std_ge = np.full(N, BG_EXC_SCALE * std_base, dtype=np.float32)
    std_gi = np.full(N, BG_INH_SCALE * std_base, dtype=np.float32)
    step_ge = std_ge * step_factor_ge
    step_gi = std_gi * step_factor_gi

    # Background conductances start from their stationary distribution, clipped at zero
    gE_bg = mu_ge + std_ge * rng.standard_normal(N).astype(np.float32)
    gI_bg = mu_gi + std_gi * rng.standard_normal(N).astype(np.float32)
    gE_bg = np.maximum(gE_bg, 0.0)
    gI_bg = np.maximum(gI_bg, 0.0)

    r_times: List[float] = [0.0]
    r_trace_list: List[List[float]] = [[float(r[post, pre])] for post, pre in tracked_synapses]

    for step_idx in range(1, T_STEPS):
        r += (1.0 - r) * dt_over_tau_rec[None, :]
        s -= s * dt_over_tau_s[None, :]

        ext_spike = rng.random(N) < p_ext

        # Recurrent spikes of the previous step arrive with a one-step delay
        for pre in np.flatnonzero(spiked_prev):
            posts = posts_of[pre]
            if posts.size == 0:
                continue
            u_minus = u[posts, pre]
            r_minus = r[posts, pre]
            release = u_minus * r_minus  # deterministic release
            s[posts, pre] += release
            r[posts, pre] = r_minus * (1.0 - u_minus)

        gs = s * g_col[None, :]
        Isyn = (gs * EREV_E_MV).sum(axis=1) - V * gs.sum(axis=1)

        if np.any(ext_spike):
            external_release = 0.5 * cond.U_E
            Isyn += g_E_eff * external_release * (EREV_E_MV - V) * ext_spike.astype(np.float32)

        z_e = rng.standard_normal(N).astype(np.float32)
        gE_bg = mu_ge + alpha_ge * (gE_bg - mu_ge) + step_ge * z_e
        z_i = rng.standard_normal(N).astype(np.float32)
        gI_bg = mu_gi + alpha_gi * (gI_bg - mu_gi) + step_gi * z_i
        gE_bg = np.maximum(gE_bg, 0.0)
        gI_bg = np.maximum(gI_bg, 0.0)

        Isyn += gE_bg * (EREV_E_MV - V) + gI_bg * (EREV_I_BG_MV - V)

        # Effective AIS spike-initiation (EIF) current
        exp_arg = np.clip(
            (V - np.float32(ais_cfg.VT_AIS)) / np.float32(ais_cfg.DeltaT_AIS),
            EIF_EXP_CLIP_MIN,
            EIF_EXP_CLIP_MAX,
        )
        I_AIS = np.float32(alpha_AIS) * np.float32(ais_cfg.DeltaT_AIS / TAU_M_MS) * np.exp(exp_arg).astype(np.float32)

        dV = ((EL_MV - V) / TAU_M_MS + Isyn + I_AIS) * DT_MS
        active = refrac_count == 0
        V[active] += dV[active]
        V[~active] = VRESET_MV
        refrac_count[~active] -= 1

        spiked = (V >= ais_cfg.Vspike_cutoff) & (refrac_count == 0)
        if np.any(spiked):
            V[spiked] = VRESET_MV
            refrac_count[spiked] = refrac_steps
            time_ms = step_idx * DT_MS
            for neuron in np.flatnonzero(spiked):
                spike_times[neuron].append(time_ms)
        spiked_prev = spiked

        if step_idx % R_RECORD_EVERY == 0:
            r_times.append(step_idx * DT_MS)
            for trace, (post, pre) in zip(r_trace_list, tracked_synapses):
                trace.append(float(r[post, pre]))

    return {
        "U_E": float(cond.U_E),
        "alpha_AIS": float(alpha_AIS),
        "spike_times": spike_times,
        "spts": spike_times_to_binary(spike_times),
        "r_times": np.asarray(r_times, dtype=float),
        "r_trace": np.asarray(r_trace_list, dtype=float),
        "tracked_synapses": tracked_synapses.copy(),
        "mean_firing_rate": mean_firing_rate(spike_times),
    }


# ============================================================
# Plotting / saving
# ============================================================
def save_result_npz(result: Dict[str, Any], out_path: Path) -> None:
    spike_times_object = np.asarray([np.asarray(x, dtype=float) for x in result["spike_times"]], dtype=object)
    np.savez_compressed(
        out_path,
        U_E=result["U_E"],
        alpha_AIS=result["alpha_AIS"],
        spike_times=spike_times_object,
        spts=result["spts"],
        r_times=result["r_times"],
        r_trace=result["r_trace"],
        tracked_synapses=result["tracked_synapses"],
    )


def plot_condition_summary(
    result: Dict[str, Any],
    cond: Cond,
    ais_cfg: AISEIFConfig,
    label: str,
    output_base: Path,
    raster_tlim_ms: Tuple[float, float],
    rate_bin_ms: float,
    population_rate_ylim: Tuple[float, float] = DEFAULT_POPULATION_RATE_YLIM,
) -> None:
    """Raster (left) and population rate + vesicle resource (right) for one condition."""
    U_value = float(result["U_E"])
    alpha = float(result["alpha_AIS"])
    spike_times = result["spike_times"]
    rep_synapse = result["tracked_synapses"][REPRESENTATIVE_SYNAPSE_INDEX]
    rep_post, rep_pre = int(rep_synapse[0]), int(rep_synapse[1])
    t0, t1 = raster_tlim_ms

    fig = plt.figure(figsize=(14, 4.8))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.15], wspace=0.32)

    ax_raster = fig.add_subplot(outer[0, 0])
    for neuron, times in enumerate(spike_times):
        ts = np.asarray(times, dtype=float)
        ts = ts[(ts >= t0) & (ts <= t1)]
        if ts.size:
            ax_raster.vlines(ts, neuron, neuron + 0.8, linewidth=0.5, rasterized=True)
    ax_raster.set_xlim(t0, t1)
    ax_raster.set_ylim(0, N)
    ax_raster.set_xlabel("time (ms)")
    ax_raster.set_ylabel("neuron")
    ax_raster.set_title(f"U={U_value:g} raster")

    ax_rate = fig.add_subplot(outer[0, 1])
    ax_r = ax_rate.twinx()
    t_rate, rate = population_rate_series_binned(spike_times, t0, t1, bin_ms=rate_bin_ms)
    ax_rate.step(t_rate, rate, where="mid", linewidth=1.2, color="tab:blue")

    r_times = np.asarray(result["r_times"], dtype=float)
    r_trace = np.asarray(result["r_trace"], dtype=float)
    mask = (r_times >= t0) & (r_times <= t1)
    ax_r.plot(r_times[mask], r_trace[REPRESENTATIVE_SYNAPSE_INDEX, mask], linewidth=1.1, color="tab:orange")

    ax_rate.set_xlim(t0, t1)
    ax_rate.set_ylim(*population_rate_ylim)
    ax_rate.set_xlabel("time (ms)")
    ax_rate.set_ylabel(f"population rate ({rate_bin_ms:g} ms bin, Hz/neuron)", color="tab:blue")
    ax_rate.tick_params(axis="y", labelcolor="tab:blue")
    ax_r.set_ylabel(f"resource r(post={rep_post}, pre={rep_pre})", color="tab:orange")
    ax_r.tick_params(axis="y", labelcolor="tab:orange")
    ax_r.set_ylim(-0.02, 1.02)
    ax_rate.set_title(
        "population firing rate + vesicle resource\n"
        f"alpha_AIS={alpha:g}, sample={cond.sample_id}, mean rate={result['mean_firing_rate']:.2f} Hz/neuron"
    )

    fig.suptitle(
        f"{label.replace('_', ' ')}: EIF-AIS + STD representative network dynamics\n"
        f"U={U_value:g}; alpha_AIS={alpha:g}; VT_AIS={ais_cfg.VT_AIS:g} mV; "
        f"DeltaT={ais_cfg.DeltaT_AIS:g} mV; Vspike={ais_cfg.Vspike_cutoff:g} mV",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_base.parent / f"{output_base.name}.svg", bbox_inches="tight")
    fig.savefig(output_base.parent / f"{output_base.name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main analysis
# ============================================================
def analyze_condition(
    condition_json_path: Path,
    output_dir: Path,
    seed: int,
    conditions: Sequence[Tuple[str, float, float]],
    raster_tlim_ms: Tuple[float, float],
    rate_bin_ms: float,
    population_rate_ylim: Tuple[float, float] = DEFAULT_POPULATION_RATE_YLIM,
) -> pd.DataFrame:
    """Simulate and plot every (label, U, alpha_AIS) condition for one parameter set."""
    cond0, ais_cfg, _raw = load_condition_json(condition_json_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    W, posts_of = build_fixed_network()
    tracked_synapses = choose_tracked_synapses(W)

    print("Loaded parameter set:", cond0)
    print("AIS-EIF configuration:", ais_cfg)
    print(f"Search seed: {seed}")
    print("Conditions (label, U, alpha_AIS):", list(conditions))
    print("Tracked synapses [post, pre]:", tracked_synapses.tolist())

    rows: List[Dict[str, Any]] = []
    for label, U_value, alpha_AIS in conditions:
        cond = replace(cond0, U_E=float(U_value))
        print(f"Running {label}: U={U_value:g}, alpha_AIS={alpha_AIS:g} ...")
        result = run_one_condition(
            cond=cond,
            ais_cfg=ais_cfg,
            alpha_AIS=float(alpha_AIS),
            base_seed=seed,
            W=W,
            posts_of=posts_of,
            tracked_synapses=tracked_synapses,
        )
        stem = f"{label}_U{U_value:g}_alphaAIS{alpha_AIS:g}"
        save_result_npz(result, output_dir / f"{stem}_simulation.npz")
        plot_condition_summary(
            result,
            cond0,
            ais_cfg,
            label,
            output_dir / f"{stem}_raster_rate_resource",
            raster_tlim_ms=raster_tlim_ms,
            rate_bin_ms=rate_bin_ms,
            population_rate_ylim=population_rate_ylim,
        )
        rows.append(
            {
                "label": label,
                "U_E": float(result["U_E"]),
                "alpha_AIS": float(result["alpha_AIS"]),
                "mean_firing_rate": float(result["mean_firing_rate"]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "summary.csv", index=False)

    run_summary = {
        "condition_json": str(condition_json_path),
        "output_dir": str(output_dir),
        "seed": seed,
        "base_condition": asdict(cond0),
        "ais_eif_config": asdict(ais_cfg),
        "conditions_label_U_alphaAIS": [[str(lab), float(u), float(a)] for lab, u, a in conditions],
        "tracked_synapses_post_pre": tracked_synapses.tolist(),
        "raster_tlim_ms": list(raster_tlim_ms),
        "rate_bin_ms": float(rate_bin_ms),
        "population_rate_ylim": list(population_rate_ylim),
    }
    with (output_dir / "run_settings.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    print("\nSaved outputs in", output_dir)
    print(df.to_string(index=False))
    return df


def parse_conditions(text: Optional[str]) -> List[Tuple[str, float, float]]:
    """Parse 'label:U:alpha,label:U:alpha,...'."""
    if text is None:
        return list(PUBLISHED_CONDITIONS)
    out = []
    for item in (x.strip() for x in text.split(",") if x.strip()):
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"Cannot parse condition '{item}' (expected label:U:alpha).")
        out.append((parts[0], float(parts[1]), float(parts[2])))
    if not out:
        raise ValueError("--conditions did not contain any condition.")
    return out


def parse_float_list(text: str) -> List[float]:
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("The comma-separated list did not contain any numeric values.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Raster / population rate / vesicle resource of the AIS-EIF LIF network."
    )
    parser.add_argument(
        "--condition-json",
        type=Path,
        default=DEFAULT_CONDITION_JSON,
        help="Parameter set (condition.json of a search hit). "
        "Default: the representative parameter set in ../parameters/.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Master seed of the random search that produced the parameter set. Default: "
        f"{DEFAULT_SEARCH_SEED} for the default parameter file, otherwise inferred from 'seed_<N>' in the path.",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Comma-separated 'label:U:alpha_AIS' items. Default: "
        + ",".join(f"{lab}:{u:g}:{a:g}" for lab, u, a in PUBLISHED_CONDITIONS),
    )
    parser.add_argument(
        "--u-values",
        type=str,
        default=None,
        help="Alternative to --conditions: comma-separated U values simulated at a fixed --alpha-AIS.",
    )
    parser.add_argument("--alpha-AIS", type=float, default=DEFAULT_ALPHA_AIS, help="alpha_AIS used with --u-values.")
    parser.add_argument("--raster-start-ms", type=float, default=DEFAULT_RASTER_TLIM_MS[0])
    parser.add_argument("--raster-end-ms", type=float, default=DEFAULT_RASTER_TLIM_MS[1])
    parser.add_argument("--rate-bin-ms", type=float, default=20.0)
    parser.add_argument(
        "--population-rate-ymax",
        type=float,
        default=DEFAULT_POPULATION_RATE_YLIM[1],
        help="Upper limit of the population-rate axis (lower limit 0).",
    )
    args = parser.parse_args()

    condition_json = args.condition_json.expanduser().resolve()
    if not condition_json.exists():
        raise FileNotFoundError(f"condition.json was not found: {condition_json}")

    if args.seed is not None:
        seed = int(args.seed)
    elif condition_json == DEFAULT_CONDITION_JSON:
        seed = DEFAULT_SEARCH_SEED
    else:
        seed = infer_seed_from_path(condition_json)

    if args.u_values is not None:
        if args.conditions is not None:
            raise ValueError("Use either --conditions or --u-values, not both.")
        conditions = [(f"U{u:g}", u, float(args.alpha_AIS)) for u in parse_float_list(args.u_values)]
    else:
        conditions = parse_conditions(args.conditions)

    if args.raster_end_ms <= args.raster_start_ms:
        raise ValueError("--raster-end-ms must be greater than --raster-start-ms.")
    if args.rate_bin_ms <= 0:
        raise ValueError("--rate-bin-ms must be positive.")
    if args.population_rate_ymax <= 0:
        raise ValueError("--population-rate-ymax must be positive.")

    analyze_condition(
        condition_json_path=condition_json,
        output_dir=args.output_dir.expanduser().resolve(),
        seed=seed,
        conditions=conditions,
        raster_tlim_ms=(args.raster_start_ms, args.raster_end_ms),
        rate_bin_ms=float(args.rate_bin_ms),
        population_rate_ylim=(0.0, float(args.population_rate_ymax)),
    )


if __name__ == "__main__":
    main()
