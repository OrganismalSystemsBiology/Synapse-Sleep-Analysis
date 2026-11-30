# -*- coding: utf-8 -*-
"""
Simulation and analysis of the representative SAN network.

The representative network is rebuilt from its intrinsic and synaptic parameters
(parameters/san_network_representative.json) with a given connectivity seed and connection probabilities,
simulated at one or several conditions (release probability U, AMPA conductance) and
analysed in the window eval_window_ms:

    mean_firing_rate     spikes / (N * window duration)                     (Hz)
    CV                   CV of the population spike count in 50 ms windows advanced by 5 ms
    sync_corr            mean pairwise zero-lag correlation of 5 ms binary spike trains
    mean_burst_duration  mean duration of population bursts (ms)
    mean_burst_frequency burst occurrence rate = bursts / window duration       (Hz)
    max_frequency        maximum population rate per neuron in 100 ms windows (Hz)

Bursts: > 80 spikes of all neurons in a 10 ms window advanced by 5 ms; overlapping
or adjacent windows merged; bursts > 250 ms discarded; bursts kept when their centre
lies in the analysis window.

All conditions of one sweep are simulated, in list order, with ONE network object:
the connectivity is drawn once and the OU noise of each simulation continues the
random stream of the previous one (as in the original analysis). Changing the list
of conditions therefore changes the noise of the later conditions.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import (build_binned_spike_matrix, burst_rate_frequency,
                      compute_time_resolved_sync_corr, detect_bursts, detect_spikes_upcross,
                      evaluate_population_cv_from_spts, filter_bursts_by_window,
                      max_mean_rate_100ms_from_spts, mean_burst_duration_from_bursts,
                      mean_pairwise_zero_lag_corr, spike_times_to_binary)
from .networks import SANVesicleNetwork

INTRINSIC_KEYS = ("g_leak", "g_kvhh", "g_cav", "g_kca", "g_nap", "t_ca")
SYNAPTIC_KEYS = ("g_ampar", "g_gabar", "tau_rec_e", "tau_rec_i", "tau_noise", "sigma_noise")

# Default analysis settings of the published panels
ANALYSIS_DEFAULTS = dict(
    T_ms=11500.0, dt_ms=0.1, record_every=1, thr=-20.0,
    eval_window_ms=(1500.0, 6500.0), cv_w_ms=50.0, moving_ms=5.0,
    sync_bin_ms=5.0, sync_binary=True, sync_on_population="ALL",
    sync_time_window_ms=200.0, sync_time_step_ms=50.0,
    burst_threshold=80, burst_filter_mode="center",
)


# ======================================================================
# network construction and helpers
# ======================================================================

def build_network(intrinsic: Dict[str, float], synaptic: Dict[str, float], NE: int = 64,
                  NI: int = 16, seed: int = 0, p_ee: float = 0.2, p_ei: float = 0.4,
                  p_ie: float = 0.5, p_ii: float = 0.5, allow_self: bool = False) -> SANVesicleNetwork:
    """Build a SANVesicleNetwork and set the intrinsic and synaptic parameters."""
    net = SANVesicleNetwork(NE=NE, NI=NI, seed=seed, p_ee=p_ee, p_ei=p_ei, p_ie=p_ie,
                            p_ii=p_ii, allow_self=allow_self)
    net.set_intrinsic_params({k: float(intrinsic[k]) for k in INTRINSIC_KEYS})
    net.set_network_params({k: synaptic[k] for k in SYNAPTIC_KEYS})
    return net


def set_release_probability(net: SANVesicleNetwork, U: float, u_mode: str = "common",
                            U_I: float = 0.3) -> Tuple[float, float]:
    """u_mode "common": U_E = U_I = U; "excitatory_only": U_E = U, U_I fixed.
    Returns (U_E, U_I)."""
    if u_mode == "common":
        net.set_U(float(U))
    elif u_mode == "excitatory_only":
        net.set_U_pair(float(U), float(U_I))
    else:
        raise ValueError("u_mode must be 'common' or 'excitatory_only'")
    return float(net.U_E), float(net.U_I)


def format_synapse_label(syn: Dict[str, Any]) -> str:
    """Label such as 'E12->40' for a tracked synapse."""
    return f"{syn['kind']}{syn['pre_global']}->{syn['post']}"


def choose_tracked_synapses(net: SANVesicleNetwork, n_track: int = 1, seed: int = 0,
                            synapse_population: str = "ALL") -> List[Dict[str, Any]]:
    """Pick connected synapses (E, I or ALL) whose resource R(t) is recorded.
    Uses its own generator default_rng(seed); the network generator is not touched."""
    synapse_population = synapse_population.upper()
    candidates: List[Dict[str, Any]] = []
    if synapse_population in ("ALL", "E"):
        rows, cols = np.where(net.W_E > 0)
        for pre_local, post in zip(rows.tolist(), cols.tolist()):
            candidates.append({"kind": "E", "pre_local": int(pre_local),
                               "pre_global": int(pre_local), "post": int(post)})
    if synapse_population in ("ALL", "I"):
        rows, cols = np.where(net.W_I > 0)
        for pre_local, post in zip(rows.tolist(), cols.tolist()):
            candidates.append({"kind": "I", "pre_local": int(pre_local),
                               "pre_global": int(net.NE + pre_local), "post": int(post)})
    if len(candidates) == 0:
        raise RuntimeError("No connected synapses found.")

    n_pick = min(int(n_track), len(candidates))
    rng = np.random.default_rng(seed)
    picked_idx = rng.choice(len(candidates), size=n_pick, replace=False)
    tracked = [candidates[int(i)] for i in picked_idx]
    return sorted(tracked, key=lambda s: (s["kind"], s["pre_global"], s["post"]))


def choose_vm_neurons(NE: int, n_vm_neurons: int = 2, vm_seed: int = 0) -> np.ndarray:
    """Excitatory neurons whose membrane potential is shown (sorted, default_rng(vm_seed))."""
    n_vm_pick = min(int(n_vm_neurons), int(NE))
    if n_vm_pick <= 0:
        return np.array([], dtype=int)
    rng = np.random.default_rng(int(vm_seed))
    return np.sort(rng.choice(np.arange(NE), size=n_vm_pick, replace=False)).astype(int)


def run_with_tracking(net: SANVesicleNetwork, T_ms: float = 11500.0, dt_ms: float = 0.1,
                      record_every: int = 1, thr: float = -20.0,
                      tracked_synapses: Optional[List[Dict[str, Any]]] = None):
    """Simulate from the reset state, recording v of all neurons and R(t) of the tracked
    synapses every `record_every` steps. Returns (t_ms, v_mat, spike_times, r_trace)."""
    net.reset_state()
    do_track = tracked_synapses is not None and len(tracked_synapses) > 0
    nstep = int(np.round(T_ms / dt_ms))
    t_rec, v_rec = [], []
    r_rec = [[] for _ in range(len(tracked_synapses))] if do_track else None

    for k in range(nstep):
        t = (k + 1) * dt_ms
        net.step(t_ms=t, dt_ms=dt_ms)
        if (k % record_every) == 0:
            t_rec.append(t)
            v_rec.append(net.v.copy())
            if do_track:
                for si, syn in enumerate(tracked_synapses):
                    post, pre_local = int(syn["post"]), int(syn["pre_local"])
                    if syn["kind"] == "E":
                        r_rec[si].append(float(net.R_E[pre_local, post]))
                    else:
                        r_rec[si].append(float(net.R_I[pre_local, post]))

    t_ms = np.asarray(t_rec, dtype=float)
    v_mat = np.vstack(v_rec)
    r_trace = np.asarray(r_rec, dtype=float) if do_track else np.empty((0, 0), dtype=float)
    spike_times = [detect_spikes_upcross(v_mat[:, i], t_ms, thresh=thr)
                   for i in range(v_mat.shape[1])]
    return t_ms, v_mat, spike_times, r_trace


# ======================================================================
# one condition
# ======================================================================

def analyze_one_condition(net: SANVesicleNetwork, U: float, tracked_synapses: List[Dict[str, Any]],
                          u_mode: str = "common", U_I: float = 0.3,
                          vm_neurons: Optional[Sequence[int]] = None,
                          T_ms: float = 11500.0, dt_ms: float = 0.1, record_every: int = 1,
                          thr: float = -20.0, eval_window_ms: Tuple[float, float] = (1500.0, 6500.0),
                          cv_w_ms: float = 50.0, moving_ms: float = 5.0, sync_bin_ms: float = 5.0,
                          sync_binary: bool = True, sync_on_population: str = "ALL",
                          sync_time_window_ms: float = 200.0, sync_time_step_ms: float = 50.0,
                          burst_threshold: int = 80, burst_filter_mode: str = "center") -> Dict[str, Any]:
    """Set U, simulate one condition with the current network parameters and compute
    the metrics (see module docstring). Membrane potentials of `vm_neurons` are kept."""
    U_E, U_I = set_release_probability(net, U, u_mode=u_mode, U_I=U_I)
    t_ms, v_mat, spike_times, r_trace = run_with_tracking(
        net, T_ms=T_ms, dt_ms=dt_ms, record_every=record_every, thr=thr,
        tracked_synapses=tracked_synapses,
    )
    N = v_mat.shape[1]
    t_start_ms = max(0.0, float(eval_window_ms[0]))
    t_end_ms = min(float(T_ms), float(eval_window_ms[1]))
    if t_end_ms <= t_start_ms:
        raise ValueError("eval_window_ms must satisfy end > start.")
    spts_dt_ms = float(dt_ms) * int(record_every)
    spts = spike_times_to_binary(spike_times, T_ms=T_ms, dt_ms=spts_dt_ms).astype(np.uint8)

    cv_pop, rate_hz = evaluate_population_cv_from_spts(
        spts, N_sel=N, dt_ms=spts_dt_ms, t_start_ms=t_start_ms, t_end_ms=t_end_ms,
        cv_w_ms=cv_w_ms, moving_ms=moving_ms,
    )

    if sync_on_population.upper() == "E":
        sync_idx = np.arange(net.NE, dtype=int)
    elif sync_on_population.upper() == "ALL":
        sync_idx = np.arange(N, dtype=int)
    else:
        raise ValueError("sync_on_population must be 'E' or 'ALL'")
    Xsync, _, _ = build_binned_spike_matrix(
        spk_times=spike_times, neuron_indices=sync_idx, t_start_ms=t_start_ms,
        t_end_ms=t_end_ms, bin_ms=sync_bin_ms, binary=sync_binary,
    )
    sync_corr, n_valid_sync = mean_pairwise_zero_lag_corr(Xsync)
    sync_time_ms, sync_corr_time, _ = compute_time_resolved_sync_corr(
        spike_times=spike_times, neuron_indices=sync_idx, t_start_ms=t_start_ms,
        t_end_ms=t_end_ms, bin_ms=sync_bin_ms, window_ms=sync_time_window_ms,
        step_ms=sync_time_step_ms, binary=sync_binary,
    )

    bursts_all = detect_bursts(spts, dt_ms=spts_dt_ms, window_ms=10.0, moving_ms=5.0,
                               threshold=burst_threshold, max_duration_ms=250.0)
    bursts = filter_bursts_by_window(bursts_all, t_start_ms=t_start_ms, t_end_ms=t_end_ms,
                                     mode=burst_filter_mode)
    max_frequency = max_mean_rate_100ms_from_spts(
        spts, dt_ms=spts_dt_ms, N_neurons=N, t_start_ms=t_start_ms, t_end_ms=t_end_ms,
        window_ms=100.0, step_ms=1.0,
    )

    out = {
        "U": float(U), "U_E": U_E, "U_I": U_I, "g_ampar": float(net.g_ampar),
        "N": int(N), "NE": int(net.NE), "NI": int(net.NI),
        "mean_burst_duration": float(mean_burst_duration_from_bursts(bursts)),
        "mean_burst_frequency": float(burst_rate_frequency(bursts, t_start_ms, t_end_ms)),
        "max_frequency": float(max_frequency),
        "CV": float(cv_pop) if np.isfinite(cv_pop) else np.nan,
        "mean_firing_rate": float(rate_hz),
        "sync_corr": float(sync_corr) if np.isfinite(sync_corr) else np.nan,
        "sync_n_valid": int(n_valid_sync),
        "n_bursts": int(len(bursts)),
        "bursts": bursts,
        "spike_times": spike_times,
        "r_times": t_ms,
        "r_trace": r_trace,
        "tracked_synapses": [dict(s) for s in tracked_synapses],
        "sync_time_ms": sync_time_ms,
        "sync_corr_time": sync_corr_time,
    }
    if vm_neurons is not None:
        idx = np.asarray(vm_neurons, dtype=int)
        out["vm_neuron_idx"] = idx
        out["vm_t_ms"] = t_ms
        out["vm_traces"] = np.asarray(v_mat[:, idx], dtype=float).T
    return out


METRIC_COLUMNS = ["mean_burst_duration", "mean_burst_frequency", "max_frequency",
                  "CV", "mean_firing_rate", "sync_corr", "n_bursts", "sync_n_valid"]


def _metrics_table(results: List[Dict[str, Any]], extra: List[str]) -> pd.DataFrame:
    return pd.DataFrame([{k: r[k] for k in extra + METRIC_COLUMNS} for r in results])


# ======================================================================
# sweeps
# ======================================================================

def sweep_U(intrinsic: Dict[str, float], synaptic: Dict[str, float], U_list: Sequence[float],
            u_mode: str = "common", U_I: float = 0.3, network: Optional[Dict[str, Any]] = None,
            n_track_synapses: int = 1, synapse_seed: int = 0, synapse_population: str = "ALL",
            n_vm_neurons: int = 2, vm_seed: int = 0, **analysis):
    """Simulate the U values of U_list in order with one network.

    network : keyword arguments of build_network (seed, p_ee, p_ei, p_ie, p_ii, ...)
    analysis : keyword arguments of analyze_one_condition (defaults: ANALYSIS_DEFAULTS)
    Returns (results, metrics DataFrame sorted by U, tracked synapses, Vm neuron indices).
    """
    kw = dict(ANALYSIS_DEFAULTS)
    kw.update(analysis)
    net = build_network(intrinsic, synaptic, **(network or {}))
    tracked = choose_tracked_synapses(net, n_track=n_track_synapses, seed=synapse_seed,
                                      synapse_population=synapse_population)
    vm_neurons = choose_vm_neurons(net.NE, n_vm_neurons=n_vm_neurons, vm_seed=vm_seed)
    results = []
    for U in U_list:
        print(f"  simulating U={float(U):g} ({u_mode}) ...", flush=True)
        results.append(analyze_one_condition(net, float(U), tracked, u_mode=u_mode, U_I=U_I,
                                             vm_neurons=vm_neurons, **kw))
    df = _metrics_table(results, ["U", "U_E", "U_I"]).sort_values("U").reset_index(drop=True)
    return results, df, tracked, vm_neurons


def record_vm_fresh_network(intrinsic: Dict[str, float], synaptic: Dict[str, float],
                            g_ampar: float, U: float, vm_neurons: Sequence[int],
                            network: Optional[Dict[str, Any]] = None, u_mode: str = "common",
                            U_I: float = 0.3, T_ms: float = 11500.0, dt_ms: float = 0.1,
                            record_every: int = 1):
    """Membrane potentials of `vm_neurons` from a NEW network object (fresh noise stream)
    simulated once at (g_ampar, U). Used for the Vm row of the low-g_AMPA column,
    as in the original analysis. Returns (t_ms, traces of shape (n_neurons, n_time))."""
    net = build_network(intrinsic, synaptic, **(network or {}))
    net.set_network_params({"g_ampar": float(g_ampar)})
    set_release_probability(net, U, u_mode=u_mode, U_I=U_I)
    t_ms, v_mat = net.run_fixed_step(T_ms=T_ms, dt_ms=dt_ms, record_every=record_every, reset=True)
    idx = np.asarray(vm_neurons, dtype=int)
    return np.asarray(t_ms, dtype=float), np.asarray(v_mat[:, idx], dtype=float).T


def sweep_g_ampar(intrinsic: Dict[str, float], synaptic: Dict[str, float], U_fixed: float = 0.3,
                  scale_min: float = 0.6, scale_max: float = 1.2, n_g: int = 5,
                  n_run: Optional[int] = None, u_mode: str = "common", U_I: float = 0.3,
                  network: Optional[Dict[str, Any]] = None, n_track_synapses: int = 1,
                  synapse_seed: int = 0, synapse_population: str = "ALL",
                  vm_fresh_for: Sequence[int] = (), n_vm_neurons: int = 2, vm_seed: int = 0,
                  **analysis):
    """Simulate g_AMPA = g_AMPA(hit) * linspace(scale_min, scale_max, n_g) in order with one
    network at fixed U.

    n_run : simulate only the first n_run values (identical to the first n_run results of
        the full sweep, because the noise stream continues in list order)
    vm_fresh_for : indices (into the g list) for which Vm traces are additionally recorded
        from a fresh network (record_vm_fresh_network), as in the original analysis
    Returns (results, metrics DataFrame, tracked synapses, Vm neuron indices).
    """
    kw = dict(ANALYSIS_DEFAULTS)
    kw.update(analysis)
    net = build_network(intrinsic, synaptic, **(network or {}))
    base_g = float(synaptic["g_ampar"])
    scales = np.linspace(float(scale_min), float(scale_max), int(n_g))
    g_values = base_g * scales
    tracked = choose_tracked_synapses(net, n_track=n_track_synapses, seed=synapse_seed,
                                      synapse_population=synapse_population)
    vm_neurons = choose_vm_neurons(net.NE, n_vm_neurons=n_vm_neurons, vm_seed=vm_seed)
    n_run = len(g_values) if n_run is None else int(n_run)

    results = []
    for i, (g, s) in enumerate(zip(g_values[:n_run], scales[:n_run])):
        print(f"  simulating g_AMPA={g:.4f} ({s:.2f} x) at U={U_fixed:g} ...", flush=True)
        net.set_network_params({"g_ampar": float(g)})
        res = analyze_one_condition(net, float(U_fixed), tracked, u_mode=u_mode, U_I=U_I, **kw)
        res.update(g_ampar=float(g), g_ampar_scale=float(s), base_g_ampar=base_g,
                   U_fixed=float(U_fixed))
        if i in set(vm_fresh_for):
            print(f"  fresh network for Vm at g_AMPA={g:.4f} ...", flush=True)
            res["vm_t_ms"], res["vm_traces"] = record_vm_fresh_network(
                intrinsic, synaptic, float(g), float(U_fixed), vm_neurons, network=network,
                u_mode=u_mode, U_I=U_I, T_ms=kw["T_ms"], dt_ms=kw["dt_ms"],
                record_every=kw["record_every"])
            res["vm_neuron_idx"] = vm_neurons
        results.append(res)
    df = _metrics_table(results, ["g_ampar", "g_ampar_scale", "U_fixed"])
    df = df.sort_values("g_ampar").reset_index(drop=True)
    return results, df, tracked, vm_neurons
