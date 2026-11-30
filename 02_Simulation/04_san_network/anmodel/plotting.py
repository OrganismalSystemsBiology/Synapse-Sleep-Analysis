# -*- coding: utf-8 -*-
"""
Plotting functions of san_network_figures.ipynb (original matplotlib styles of the analysis
notebooks; figures are saved as SVG).

    plot_network_graph       node-edge graph of the 64 E + 16 I network
    plot_raster_rate_r       raster | 10 ms population rate + tracked R(t), one row per condition
    plot_raster_and_vm       raster and Vm of the selected E neurons, per condition
    plot_raster_rate_r_vm    raster | rate + R(t), and Vm, per g_AMPA value
    plot_metrics             six metrics against U or g_AMPA (3 x 2 panels)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from .metrics import (build_binned_spike_matrix, flatten_spike_times,
                      mean_pairwise_zero_lag_corr, population_rate_series_binned)
from .network_analysis import format_synapse_label


def _save(fig, path: Optional[Path]) -> None:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        print(f"saved: {path}")


# ======================================================================
# Network graph
# ======================================================================

def plot_network_graph(net, layout_seed: int = 0, figsize=(13, 13), node_size_E: int = 120,
                       node_size_I: int = 160, edge_alpha_E: float = 0.25,
                       edge_alpha_I: float = 0.35, edge_width_scale: float = 8.0,
                       arrows: bool = True, path: Optional[Path] = None):
    """Node-edge graph (networkx spring layout, seed `layout_seed`); edge width ~ weight."""
    import networkx as nx

    G = nx.DiGraph()
    for i in range(net.N):
        G.add_node(i, node_type="E" if i < net.NE else "I")
    rows, cols = np.where(net.W_E > 0)
    for pre, post in zip(rows, cols):
        G.add_edge(int(pre), int(post), weight=float(net.W_E[pre, post]), kind="E")
    rows, cols = np.where(net.W_I > 0)
    for pre, post in zip(rows, cols):
        G.add_edge(int(net.NE + pre), int(post), weight=float(net.W_I[pre, post]), kind="I")

    pos = nx.spring_layout(G, seed=layout_seed, k=1.2 / np.sqrt(max(net.N, 1)), iterations=200)
    fig, ax = plt.subplots(figsize=figsize)

    e_nodes = [n for n, d in G.nodes(data=True) if d["node_type"] == "E"]
    i_nodes = [n for n, d in G.nodes(data=True) if d["node_type"] == "I"]
    e_edges = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "E"]
    i_edges = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "I"]
    e_widths = [max(0.3, G[u][v]["weight"] * edge_width_scale) for (u, v) in e_edges]
    i_widths = [max(0.3, G[u][v]["weight"] * edge_width_scale) for (u, v) in i_edges]

    nx.draw_networkx_edges(G, pos, edgelist=e_edges, width=e_widths, edge_color="tab:orange",
                           alpha=edge_alpha_E, arrows=arrows, arrowsize=8, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=i_edges, width=i_widths, edge_color="tab:purple",
                           alpha=edge_alpha_I, arrows=arrows, arrowsize=8, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=e_nodes, node_color="tab:blue", node_size=node_size_E,
                           node_shape="o", edgecolors="k", linewidths=0.3,
                           label=f"Excitatory (n={len(e_nodes)})", ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=i_nodes, node_color="tab:red", node_size=node_size_I,
                           node_shape="s", edgecolors="k", linewidths=0.4,
                           label=f"Inhibitory (n={len(i_nodes)})", ax=ax)
    ax.plot([], [], color="tab:orange", lw=2, label="E-origin edges")
    ax.plot([], [], color="tab:purple", lw=2, label="I-origin edges")
    ax.set_title(f"SAN network graph | N={net.N} (E={net.NE}, I={net.NI})\n"
                 f"E edges={len(e_edges)}, I edges={len(i_edges)}")
    ax.legend(loc="best")
    ax.set_axis_off()
    plt.tight_layout()
    _save(fig, path)
    return fig


# ======================================================================
# Rasters, population rate, R(t) and Vm
# ======================================================================

def _raster_vlines(ax, spike_times, t0, t1):
    for n_idx in range(len(spike_times)):
        st = np.asarray(spike_times[n_idx], dtype=float)
        st = st[(st >= t0) & (st <= t1)]
        if st.size > 0:
            ax.vlines(st, n_idx, n_idx + 0.8, lw=0.5, rasterized=True)


def _rate_and_r(ax_rate, res, synapse_labels, t0, t1, rate_bin_ms):
    """10 ms population mean rate (left axis, -10..260 Hz) and R(t) of the first tracked
    synapse (right axis, orange)."""
    ax_r = ax_rate.twinx()
    t_rate, y_rate = population_rate_series_binned(
        spike_times=res["spike_times"], N=int(res["N"]), t_start_ms=t0, t_end_ms=t1,
        bin_ms=rate_bin_ms, normalize_by_neuron=True)
    if y_rate.size > 0:
        ax_rate.step(t_rate, y_rate, where="mid", lw=1.4,
                     label=f"pop mean rate ({rate_bin_ms:.0f} ms bin)")
    t_r = np.asarray(res["r_times"], dtype=float)
    r_trace = np.asarray(res["r_trace"], dtype=float)
    if r_trace.size > 0 and t_r.size > 0:
        mask = (t_r >= t0) & (t_r <= t1)
        ax_r.plot(t_r[mask], r_trace[0, mask], lw=1.0, c="tab:orange", label=synapse_labels[0])
    ax_rate.set_xlim(t0, t1)
    ax_rate.set_xlabel("time (ms)")
    ax_rate.set_ylabel(f"population mean rate (Hz/neuron, {rate_bin_ms:.0f} ms bin)")
    ax_rate.set_ylim(-10, 260)
    ax_r.set_ylabel("R(t)")
    ax_r.set_ylim(-0.02, 1.02)
    return ax_r


def plot_raster_rate_r(results: List[Dict[str, Any]], tracked_synapses: List[Dict[str, Any]],
                       raster_tlim_ms: Tuple[float, float] = (1500.0, 6500.0),
                       combined_tlim_ms: Tuple[float, float] = (1500.0, 6500.0),
                       rate_bin_ms: float = 10.0, path: Optional[Path] = None):
    """One row per condition: raster (left), population rate + tracked R(t) (right)."""
    n = len(results)
    labels = [format_synapse_label(s) for s in tracked_synapses]
    fig = plt.figure(figsize=(16, 4.8 * n))
    outer = gridspec.GridSpec(n, 2, width_ratios=[1.0, 1.0], wspace=0.30, hspace=0.42)
    for i, res in enumerate(results):
        U_E, U_I = float(res["U_E"]), float(res["U_I"])
        ax = fig.add_subplot(outer[i, 0])
        _raster_vlines(ax, res["spike_times"], *raster_tlim_ms)
        ax.axhline(int(res["NE"]) - 0.5, ls="--", lw=0.8, alpha=0.5)
        ax.set_xlim(*raster_tlim_ms)
        ax.set_ylim(0, int(res["N"]))
        ax.set_ylabel("neuron")
        ax.set_xlabel("time (ms)")
        ax.set_title(f"U_E={U_E:.3f}, U_I={U_I:.3f} raster", pad=10)
        ax.grid(True, alpha=0.2)

        ax_rate = fig.add_subplot(outer[i, 1])
        _rate_and_r(ax_rate, res, labels, *combined_tlim_ms, rate_bin_ms)
        ax_rate.set_title(f"U_E={U_E:.3f}, U_I={U_I:.3f}: {rate_bin_ms:.0f} ms-binned firing rate"
                          " + tracked R(t)", pad=10)
    fig.suptitle(f"Raster / {rate_bin_ms:.0f} ms-binned firing rate / tracked synapse resource R(t)",
                 y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    _save(fig, path)
    return fig


def plot_raster_and_vm(results: List[Dict[str, Any]], eval_window_ms=(1500.0, 6500.0),
                       sync_bin_ms: float = 5.0, vm_lw: float = 0.8, raster_height: float = 4.2,
                       vm_height: float = 4.2, figsize_width: float = 14, path: Optional[Path] = None):
    """Per condition: raster (dots, E and x I) and the membrane potentials of the selected
    excitatory neurons (results must contain vm_t_ms / vm_traces / vm_neuron_idx)."""
    vm_idx = np.asarray(results[0]["vm_neuron_idx"], dtype=int)
    n_vm = len(vm_idx)
    ratios = ([raster_height] + [vm_height] * n_vm) * len(results)
    fig, axes = plt.subplots(len(ratios), 1, sharex=False,
                             figsize=(figsize_width, sum(ratios) * 1.4),
                             gridspec_kw={"height_ratios": ratios})
    axes = np.atleast_1d(axes)
    t0, t1 = eval_window_ms
    for u_i, res in enumerate(results):
        base = u_i * (1 + n_vm)
        ax_raster = axes[base]
        N, NE = int(res["N"]), int(res["NE"])
        for i in range(N):
            ts = np.asarray(res["spike_times"][i], dtype=float)
            if ts.size == 0:
                continue
            if i < NE:
                ax_raster.scatter(ts, np.full_like(ts, i), s=1)
            else:
                ax_raster.scatter(ts, np.full_like(ts, i), s=1, marker="x")
        ax_raster.set_ylabel("neuron")
        ax_raster.set_ylim(-1, N)
        X, _, _ = build_binned_spike_matrix(res["spike_times"], np.arange(N), t0, t1,
                                            bin_ms=sync_bin_ms, binary=True)
        sync_corr, _ = mean_pairwise_zero_lag_corr(X)
        n_spk = flatten_spike_times(res["spike_times"], t0, t1).size
        ax_raster.set_title(f"Raster (U_E={res['U_E']:.2f}) | MFR={n_spk / (N * (t1 - t0) / 1000.0):.3f} Hz"
                            f" | ALL-sync-corr({sync_bin_ms:.1f}ms)={sync_corr:.3f}"
                            f" | eval=[{t0:.0f},{t1:.0f}]ms")
        ax_raster.axvspan(t0, t1, color="k", alpha=0.04, lw=0)
        for k in range(n_vm):
            ax_vm = axes[base + 1 + k]
            ax_vm.plot(res["vm_t_ms"], res["vm_traces"][k], lw=vm_lw)
            ax_vm.axvspan(t0, t1, color="k", alpha=0.04, lw=0)
            ax_vm.set_ylabel(f"E{vm_idx[k]}\nVm")
            ax_vm.set_ylim(-85, 40)
            ax_vm.set_xlim(t0, t1)
            if k == 0:
                ax_vm.set_title("Membrane potentials of fixed excitatory neurons "
                                f"(same indices across U: {vm_idx.tolist()})")
        axes[base + n_vm].set_xlabel("time (ms)")
    plt.tight_layout()
    _save(fig, path)
    return fig


def plot_raster_rate_r_vm(results: List[Dict[str, Any]], tracked_synapses: List[Dict[str, Any]],
                          tlim_ms: Tuple[float, float] = (1500.0, 6500.0), rate_bin_ms: float = 10.0,
                          vm_lw: float = 0.8, vm_ylim=(-85.0, 40.0), vm_thr_line: Optional[float] = -20.0,
                          raster_height: float = 4.2, vm_height: float = 2.0,
                          path: Optional[Path] = None):
    """Per g_AMPA value: raster | rate + R(t) on top, Vm of the selected E neurons below
    (Vm only for results that contain vm_traces)."""
    res_sorted = sorted(results, key=lambda r: r["g_ampar"])
    labels = [format_synapse_label(s) for s in tracked_synapses]
    n_vm = max([np.asarray(r.get("vm_traces", np.empty((0, 0)))).shape[0] for r in res_sorted])
    fig = plt.figure(figsize=(16, max(4.5, len(res_sorted) * (raster_height + vm_height * n_vm) * 1.4)))
    outer = gridspec.GridSpec(len(res_sorted), 1, hspace=0.42)
    t0, t1 = tlim_ms
    for i, res in enumerate(res_sorted):
        g, s, U = float(res["g_ampar"]), float(res["g_ampar_scale"]), float(res["U_fixed"])
        inner = gridspec.GridSpecFromSubplotSpec(1 + n_vm, 2, subplot_spec=outer[i],
                                                 width_ratios=[1.0, 1.0],
                                                 height_ratios=[raster_height] + [vm_height] * n_vm,
                                                 wspace=0.30, hspace=0.28)
        ax = fig.add_subplot(inner[0, 0])
        _raster_vlines(ax, res["spike_times"], t0, t1)
        ax.axhline(int(res["NE"]) - 0.5, ls="--", lw=0.8, alpha=0.5)
        ax.set_xlim(t0, t1)
        ax.set_ylim(0, int(res["N"]))
        ax.set_ylabel("neuron")
        ax.set_xlabel("time (ms)")
        ax.set_title(f"Raster | U={U:.3f}, g_ampar={g:.5f} ({s:.2f}x) | CV={res['CV']:.3f}, "
                     f"rate={res['mean_firing_rate']:.3f} Hz, sync_corr={res['sync_corr']:.3f}", pad=10)
        ax_rate = fig.add_subplot(inner[0, 1])
        _rate_and_r(ax_rate, res, labels, t0, t1, rate_bin_ms)
        ax_rate.set_title(f"Rate + tracked R(t) | U={U:.3f}, g_ampar={g:.5f} ({s:.2f}x)", pad=10)
        vm_traces = np.asarray(res.get("vm_traces", np.empty((0, 0))), dtype=float)
        for k in range(n_vm):
            ax_vm = fig.add_subplot(inner[1 + k, :])
            if vm_traces.ndim == 2 and k < vm_traces.shape[0]:
                t_vm = np.asarray(res["vm_t_ms"], dtype=float)
                mask = (t_vm >= t0) & (t_vm <= t1)
                ax_vm.plot(t_vm[mask], vm_traces[k, mask], lw=vm_lw)
                ax_vm.set_ylabel(f"E{int(res['vm_neuron_idx'][k])}\nVm")
            else:
                ax_vm.text(0.5, 0.5, "Vm not recorded", transform=ax_vm.transAxes,
                           ha="center", va="center")
                ax_vm.set_ylabel("Vm")
            ax_vm.set_xlim(t0, t1)
            ax_vm.set_ylim(vm_ylim)
            if vm_thr_line is not None:
                ax_vm.axhline(float(vm_thr_line), ls="--", lw=0.6, alpha=0.5)
            ax_vm.axvspan(t0, t1, color="k", alpha=0.03, lw=0)
            if k == 0:
                ax_vm.set_title("Membrane potentials of fixed excitatory neurons "
                                f"| g_ampar={g:.5f} ({s:.2f}x)")
            ax_vm.set_xlabel("time (ms)" if k == n_vm - 1 else "")
    fig.suptitle("g_ampar sweep at fixed U: raster, firing rate, synaptic R(t), and Vm", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    _save(fig, path)
    return fig


# ======================================================================
# Metrics against U or g_AMPA
# ======================================================================

def plot_metrics(df: pd.DataFrame, x_col: str, xlabel: str, title: Optional[str] = None,
                 path: Optional[Path] = None):
    """Six metrics against x_col (3 x 2 panels, 12 x 12 inch)."""
    df = df.sort_values(x_col).reset_index(drop=True)
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True)
    axes = axes.ravel()
    metrics = [
        ("mean_burst_duration", "mean burst duration (ms)"),
        ("mean_burst_frequency", "burst occurrence frequency (Hz)"),
        ("max_frequency", "max firing rate in 100 ms window (Hz/neuron)"),
        ("CV", "CV"),
        ("mean_firing_rate", "mean firing rate (Hz/neuron)"),
        ("sync_corr", "sync_corr"),
    ]
    for ax, (col, ylabel) in zip(axes, metrics):
        ax.plot(df[x_col], df[col], marker="o")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[-2].set_xlabel(xlabel)
    axes[-1].set_xlabel(xlabel)
    if title is not None:
        fig.suptitle(title, y=0.995)
    fig.tight_layout()
    _save(fig, path)
    return fig
