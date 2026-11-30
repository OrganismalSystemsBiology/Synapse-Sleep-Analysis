#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimum number of coincident presynaptic spikes (K_min) required to drive a
postsynaptic LIF neuron to threshold, as a function of the release probability U
and the synaptic weight w.

Model (reduced single-neuron assay)
-----------------------------------
One postsynaptic LIF neuron receives K presynaptic spikes that arrive
simultaneously at t = 10 ms:

    dV/dt = (V_hold - V) / tau_m + w * s * (E_E - V)
    ds/dt = -s / tau_s,       s -> s + K * U * r0   at the input time

    tau_m = 20 ms, tau_s = 3 ms, E_E = 0 mV, V_th = -55 mV
    (identical to the recurrent LIF network), V_hold = -58.3 mV,
    r0 = 1 (fully recovered vesicle resource),
    forward Euler, dt = 0.1 ms, 100 ms per trial, no reset.

The response is scored by whether the peak of V reaches V_th.
K_min is the smallest K (1 <= K <= K_max = 400) that reaches threshold; it is
NaN if no K <= K_max does.

The holding potential V_hold = -58.3 mV is a depolarized level that stands in
for the background conductance of the full recurrent network (the original
analysis notes that holding the neuron at E_L = -65 mV is overly strict). At
this level, K_min = 2 for the representative synchronous condition
(U = 0.13, w = 0.160; "Low w") and K_min = 1 for the desynchronous Standard
condition (U = 0.13, w = 0.213).

Search strategy: by default K_min is found by binary search over K. Because the
peak depolarization increases monotonically with K, this returns the same
K_min as a sequential search (K = 1, 2, 3, ...), which is available with
--search sequential.

Grid used for the published panel
---------------------------------
U = w = 0.01, 0.02, ..., 0.25 (absolute values, 25 x 25 grid), with both axes
on a log10 scale and the axis limits set to [0.01, 0.25].

Inputs
------
None (all parameters are defined below or given on the command line).

Outputs (default folder: outputs/minimum_coincident_input/ next to this file)
-----------------------------------------------------------------------------
    min_coincident_input_heatmap_log10.svg   heatmap (vector)
    min_coincident_input_heatmap_log10.png   heatmap (300 dpi preview)
    min_coincident_input_grid.csv            long table (U, gE, r0, V_hold_mV, Vth_mV, K_min)
    min_coincident_input_pivot.csv           K_min matrix (rows U, columns w)
    target_condition_check.csv               K_min at (U, w) = (0.13, 0.160) and (0.13, 0.213)
    summary.txt                              settings and the two K_min values

Usage
-----
    python minimum_coincident_input.py
    python minimum_coincident_input.py --search sequential \
        --out_dir outputs/minimum_coincident_input_sequential

Runtime: about 10 s on one CPU core (either search strategy); memory < 200 MB.
Dependencies: numpy, pandas, matplotlib.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd


# ============================================================
# Model constants (identical to the recurrent LIF network)
# ============================================================
dt = 0.1          # integration time step (ms)
tau_m = 20.0      # membrane time constant (ms)
Vth = -55.0       # spike threshold (mV)
tau_s_E = 3.0     # decay time constant of the synaptic gating variable s (ms)
Erev_E = 0.0      # excitatory reversal potential (mV)

TRIAL_DURATION_MS = 100.0   # duration of one assay trial (ms)
INPUT_TIME_MS = 10.0        # arrival time of the K coincident spikes (ms)
R0 = 1.0                    # available vesicle resource at the input time

# ============================================================
# Analysis settings used for the published panel
# ============================================================
V_HOLD_MV = -58.3   # holding potential of the reduced assay (mV)
K_MAX = 400         # largest number of coincident inputs tested

# Representative conditions (U, w).
TARGET_U = 0.13
TARGET_GE_SYNC = 0.160     # "Low w" condition (synchronous)
TARGET_GE_DESYNC = 0.213   # Standard condition (desynchronous)

# Absolute U and w values: 0.01, 0.02, ..., 0.25 (25 values each).
U_VALUES = np.round(np.arange(0.01, 0.26, 0.01), 2)
GE_VALUES = np.round(np.arange(0.01, 0.26, 0.01), 2)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs" / "minimum_coincident_input"


# ============================================================
# Reduced EPSP assay
# ============================================================
def simulate_coincident_epsp(
    *,
    K: int,
    U: float,
    gE: float,
    r0: float = R0,
    V_hold: float = V_HOLD_MV,
    Vth_local: float = Vth,
) -> Dict[str, object]:
    """Simulate the membrane response to K synchronous presynaptic spikes.

    All K inputs share the same U, gE (= w) and r0, so the lumped gating
    variable s is incremented by K * U * r0 at the input time. The resting
    (leak) potential and the initial potential are both V_hold. No reset is
    applied; the trial is scored by whether V reaches Vth_local.
    """
    n_steps = int(round(TRIAL_DURATION_MS / dt))
    t = np.arange(n_steps, dtype=float) * dt

    V = np.full(n_steps, float(V_hold), dtype=float)
    s_total = 0.0
    spiked = False
    spike_step = int(round(INPUT_TIME_MS / dt))

    for k in range(1, n_steps):
        s_total -= s_total * (dt / tau_s_E)

        if k == spike_step:
            s_total += int(K) * float(U) * float(r0)

        Isyn = float(gE) * s_total * (Erev_E - V[k - 1])
        dV = ((V_hold - V[k - 1]) / tau_m + Isyn) * dt
        V[k] = V[k - 1] + dV

        if V[k] >= Vth_local:
            spiked = True

    peak_V = float(np.max(V))

    return {
        "t": t,
        "V": V,
        "peak_V": peak_V,
        "reached_threshold": bool(spiked or peak_V >= Vth_local),
    }


def reaches_threshold(K: int, U: float, gE: float, V_hold: float, Vth_local: float) -> bool:
    """Return True if K synchronous presynaptic spikes drive V to threshold."""
    result = simulate_coincident_epsp(
        K=int(K),
        U=float(U),
        gE=float(gE),
        r0=R0,
        V_hold=float(V_hold),
        Vth_local=float(Vth_local),
    )
    return bool(result["reached_threshold"])


def find_min_coincident_K_binary(
    U: float,
    gE: float,
    K_max: int,
    V_hold: float,
    Vth_local: float,
) -> float:
    """Find K_min by binary search over K (used for the published panel).

    Returns NaN if even K_max coincident inputs do not reach threshold.
    """
    if not np.isfinite(U) or not np.isfinite(gE):
        raise ValueError("U and gE must be finite.")
    if U <= 0.0 or gE <= 0.0:
        return np.nan
    if V_hold >= Vth_local:
        raise ValueError("V_hold must be below Vth_local.")
    if K_max < 1:
        raise ValueError("K_max must be >= 1.")

    if not reaches_threshold(K_max, U, gE, V_hold, Vth_local):
        return np.nan

    if reaches_threshold(1, U, gE, V_hold, Vth_local):
        return 1.0

    lower = 1       # does not reach threshold
    upper = K_max   # reaches threshold

    while upper - lower > 1:
        middle = (lower + upper) // 2
        if reaches_threshold(middle, U, gE, V_hold, Vth_local):
            upper = middle
        else:
            lower = middle

    return float(upper)


def find_min_coincident_K_sequential(
    U: float,
    gE: float,
    K_max: int,
    V_hold: float,
    Vth_local: float,
) -> float:
    """Find K_min by testing K = 1, 2, ..., K_max in turn.

    Returns NaN if no K <= K_max reaches threshold.
    """
    if not (float(V_hold) < float(Vth_local)):
        raise ValueError("V_hold must be below Vth_local.")

    for K in range(1, int(K_max) + 1):
        if reaches_threshold(K, U, gE, V_hold, Vth_local):
            return float(K)

    return np.nan


SEARCH_FUNCTIONS = {
    "binary": find_min_coincident_K_binary,
    "sequential": find_min_coincident_K_sequential,
}


def compute_min_K_grid(
    U_values: Sequence[float],
    gE_values: Sequence[float],
    *,
    K_max: int,
    V_hold: float,
    Vth_local: float,
    search: str = "binary",
) -> pd.DataFrame:
    """Compute K_min on the U x w grid and return it as a long table."""
    find_K = SEARCH_FUNCTIONS[search]

    U_values = np.sort(np.unique(np.asarray(U_values, dtype=float)))
    gE_values = np.sort(np.unique(np.asarray(gE_values, dtype=float)))

    if U_values.size == 0 or gE_values.size == 0:
        raise ValueError("U_values and gE_values must not be empty.")
    if np.any(U_values <= 0.0) or np.any(gE_values <= 0.0):
        raise ValueError("All U and gE values must be positive for log10 axes.")

    rows: List[Dict[str, float]] = []
    total = int(U_values.size * gE_values.size)
    count = 0

    for U in U_values:
        for gE in gE_values:
            count += 1
            if count % 100 == 0 or count == total:
                print(f"progress: {count}/{total}")

            K_min = find_K(
                float(U),
                float(gE),
                int(K_max),
                float(V_hold),
                float(Vth_local),
            )

            rows.append(
                {
                    "U": float(U),
                    "gE": float(gE),
                    "r0": R0,
                    "V_hold_mV": float(V_hold),
                    "Vth_mV": float(Vth_local),
                    "K_min": float(K_min) if np.isfinite(K_min) else np.nan,
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# Plotting on base-10 logarithmic axes
# ============================================================
def centers_to_log_edges(values: np.ndarray) -> np.ndarray:
    """Convert positive cell-centre coordinates to cell edges for a log axis.

    Internal edges are geometric means of neighbouring centres, so that each
    heatmap cell is centred on its value in log10 coordinates.
    """
    values = np.sort(np.unique(np.asarray(values, dtype=float)))

    if values.size == 0:
        raise ValueError("Axis values are empty.")
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("Logarithmic-axis values must be finite and positive.")

    if values.size == 1:
        factor = np.sqrt(10.0)
        return np.array([values[0] / factor, values[0] * factor], dtype=float)

    log_values = np.log10(values)
    log_midpoints = 0.5 * (log_values[:-1] + log_values[1:])

    first_log_edge = log_values[0] - 0.5 * (log_values[1] - log_values[0])
    last_log_edge = log_values[-1] + 0.5 * (log_values[-1] - log_values[-2])

    log_edges = np.concatenate(([first_log_edge], log_midpoints, [last_log_edge]))
    return np.power(10.0, log_edges)


def decimal_log_tick_formatter(value: float, position: int) -> str:
    """Label log-axis ticks with decimal values (0.02, 0.05, 0.1) instead of 10^x."""
    del position
    if not np.isfinite(value) or value <= 0.0:
        return ""

    if value < 0.1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    if value < 1.0:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:g}"


def plot_min_K_heatmap_log10(
    df_K: pd.DataFrame,
    *,
    png_path: Path,
    svg_path: Path,
    K_fill: float,
    V_hold: float,
) -> pd.DataFrame:
    """Draw K_min with U (y) and w = gE (x) on base-10 logarithmic axes.

    Grid points without a threshold crossing (NaN) are drawn with the value
    K_fill. The plot has no legend; the colour bar defines K_min.
    Returns the K_min matrix (rows U, columns gE).
    """
    required = {"U", "gE", "K_min"}
    missing = required.difference(df_K.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df_K.loc[:, ["U", "gE", "K_min"]].copy()
    data["U"] = pd.to_numeric(data["U"], errors="raise")
    data["gE"] = pd.to_numeric(data["gE"], errors="raise")
    data["K_min"] = pd.to_numeric(data["K_min"], errors="coerce")

    if np.any(data["U"].to_numpy() <= 0.0):
        raise ValueError("All U values must be positive for a log10 y-axis.")
    if np.any(data["gE"].to_numpy() <= 0.0):
        raise ValueError("All gE values must be positive for a log10 x-axis.")

    U_values = np.sort(data["U"].unique().astype(float))
    gE_values = np.sort(data["gE"].unique().astype(float))

    pivot = (
        data.pivot_table(index="U", columns="gE", values="K_min", aggfunc="mean")
        .reindex(index=U_values, columns=gE_values)
    )

    raw_values = pivot.to_numpy(dtype=float)
    finite_values = raw_values[np.isfinite(raw_values)]
    has_nan = bool(np.any(~np.isfinite(raw_values)))

    if finite_values.size == 0:
        raise RuntimeError("No finite K_min value was found.")

    plot_values = np.where(np.isfinite(raw_values), raw_values, float(K_fill))

    vmin = min(1.0, float(np.min(finite_values)))
    vmax = float(np.max(finite_values))
    if has_nan:
        vmax = max(vmax, float(K_fill))
    if np.isclose(vmin, vmax):
        vmin = vmax - 0.5

    x_edges = centers_to_log_edges(gE_values)
    y_edges = centers_to_log_edges(U_values)

    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        plot_values,
        shading="flat",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xscale("log", base=10)
    ax.set_yscale("log", base=10)

    # The axis limits are the outermost grid values (0.01 and 0.25 for the
    # published panel), so the outermost cells are shown at half width.
    ax.set_xlim(float(gE_values.min()), float(gE_values.max()))
    ax.set_ylim(float(U_values.min()), float(U_values.max()))

    major_locator = LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=20)
    minor_locator = LogLocator(base=10.0, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0), numticks=100)

    ax.xaxis.set_major_locator(major_locator)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=20))
    ax.xaxis.set_minor_locator(minor_locator)
    ax.yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0), numticks=100)
    )

    ax.xaxis.set_major_formatter(FuncFormatter(decimal_log_tick_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(decimal_log_tick_formatter))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.tick_params(axis="both", which="major", labelsize=15, length=6)
    ax.tick_params(axis="both", which="minor", length=3)

    ax.set_xlabel(r"Synaptic weight, $w$ ($=g_E$; log$_{10}$ scale)", fontsize=17)
    ax.set_ylabel(r"Release probability, $U$ (log$_{10}$ scale)", fontsize=17)
    ax.set_title(
        "Minimum coincident presynaptic spikes required\n"
        rf"($V_{{hold}}={V_hold:g}$ mV)",
        fontsize=15,
    )

    cbar = fig.colorbar(mesh, ax=ax, pad=0.025)
    colorbar_label = r"Minimum coincident inputs, $K_{\min}$"
    if has_nan:
        colorbar_label += f"\n(no spike up to K_max shown as {K_fill:g})"
    cbar.set_label(colorbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    cbar.locator = MaxNLocator(nbins=7, integer=True)
    cbar.update_ticks()

    fig.tight_layout()

    png_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"saved: {png_path}")
    print(f"saved: {svg_path}")

    return pivot


# ============================================================
# Main
# ============================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimum number of coincident presynaptic spikes (K_min) "
        "over a grid of release probability U and synaptic weight w."
    )
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Output folder (default: outputs/minimum_coincident_input).")
    parser.add_argument("--u_values", type=float, nargs="+", default=None,
                        help="U grid (default: 0.01, 0.02, ..., 0.25).")
    parser.add_argument("--w_values", type=float, nargs="+", default=None,
                        help="w (= gE) grid (default: 0.01, 0.02, ..., 0.25).")
    parser.add_argument("--k_max", type=int, default=K_MAX,
                        help="Largest number of coincident inputs tested (default: 400).")
    parser.add_argument("--v_hold", type=float, default=V_HOLD_MV,
                        help="Holding potential of the assay in mV (default: -58.3).")
    parser.add_argument("--search", choices=sorted(SEARCH_FUNCTIONS), default="binary",
                        help="K_min search strategy; both give identical results "
                        "(default: binary).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    U_values = U_VALUES if args.u_values is None else np.asarray(args.u_values, dtype=float)
    gE_values = GE_VALUES if args.w_values is None else np.asarray(args.w_values, dtype=float)
    find_K = SEARCH_FUNCTIONS[args.search]

    df_K = compute_min_K_grid(
        U_values,
        gE_values,
        K_max=int(args.k_max),
        V_hold=float(args.v_hold),
        Vth_local=float(Vth),
        search=args.search,
    )

    csv_path = out_dir / "min_coincident_input_grid.csv"
    df_K.to_csv(csv_path, index=False)
    print(f"saved: {csv_path}")

    check_df = pd.DataFrame(
        [
            {
                "U": TARGET_U,
                "gE": gE_target,
                "V_hold_mV": float(args.v_hold),
                "K_min": find_K(TARGET_U, gE_target, int(args.k_max), float(args.v_hold), float(Vth)),
            }
            for gE_target in (TARGET_GE_SYNC, TARGET_GE_DESYNC)
        ]
    )

    check_path = out_dir / "target_condition_check.csv"
    check_df.to_csv(check_path, index=False)
    print(f"saved: {check_path}")

    pivot = plot_min_K_heatmap_log10(
        df_K,
        png_path=out_dir / "min_coincident_input_heatmap_log10.png",
        svg_path=out_dir / "min_coincident_input_heatmap_log10.svg",
        K_fill=float(args.k_max),
        V_hold=float(args.v_hold),
    )

    pivot_path = out_dir / "min_coincident_input_pivot.csv"
    pivot.to_csv(pivot_path)
    print(f"saved: {pivot_path}")

    summary = (
        f"V_hold = {float(args.v_hold)} mV\n"
        f"U sampled range = {np.min(U_values):.2f} to {np.max(U_values):.2f} ({len(np.unique(U_values))} values)\n"
        f"w sampled range = {np.min(gE_values):.2f} to {np.max(gE_values):.2f} ({len(np.unique(gE_values))} values)\n"
        f"K_max = {int(args.k_max)}, search = {args.search}\n"
        "x-axis = w (base-10 logarithmic scale)\n"
        "y-axis = U (base-10 logarithmic scale)\n"
        "colorbar = K_min\n"
        f"K_min at U={TARGET_U}, w={TARGET_GE_SYNC:.3f} = {check_df.iloc[0]['K_min']:.0f}\n"
        f"K_min at U={TARGET_U}, w={TARGET_GE_DESYNC:.3f} = {check_df.iloc[1]['K_min']:.0f}\n"
    )

    summary_path = out_dir / "summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
