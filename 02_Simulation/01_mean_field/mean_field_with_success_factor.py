#!/usr/bin/env python3
"""
Three-variable mean-field model with a spike-initiation success factor ``a``
(axon initial segment, AIS).

Computations
------------
map     Oscillation frequency of the population firing rate over the (a, U) plane
        (U and a each from 0 to 1.0 in 30 steps; w fixed at 4.5 mV).
        Non-oscillatory points are stored as NaN and drawn with the lowest
        viridis colour (shown as 0 Hz in the figure).
traces  Representative firing-rate (f) and vesicle-resource (r) time courses for
        Standard (U = 0.6, a = 0.6), Low U (U = 0.4, a = 0.6) and
        Low a (U = 0.6, a = 0.4).

Model
-----
    ds/dt = -s / tau_s + U * r * f
    dr/dt = (1 - r) / tau_rec - U * r * f
    df/dt = (-f + F_I(mu)) / tau_f
    mu    = E_L + I0 + K * (a * w) * s

s: synaptic activation, r: available vesicle resource, f: population firing rate (Hz).
F_I is the Siegert transfer function of a noisy leaky integrate-and-fire neuron
(input noise sigma0), tabulated once on a 1201-point grid of mu in [-95, -15] mV and
linearly interpolated. The success factor a scales only the postsynaptic recurrent
drive entering F_I through mu; it does not enter the release/depletion terms of
ds/dt or dr/dt. Integration: classical 4th-order Runge-Kutta, dt = 1 ms, T = 15 s,
initial state s = 0, r = 1, f = 10 Hz; s, r and f are clipped to [0, 80], [0, 1.2]
and [0, 400] when the right-hand side is evaluated and after every step.

Parameters used for the published panels:
    K = 60, w = 4.5 mV, tau_s = 0.04 s, tau_rec = 0.789 s, tau_f = 0.02 s,
    E_L = -65 mV, I0 = 10.0 mV, sigma0 = 5.13 mV, V_th = -45 mV, V_r = -65 mV,
    tau_m = 0.02 s, tau_ref = 0.002 s.

Oscillation detection (map; same rule as in mean_field_model.ipynb):
analysis window = last 10 s of the f trajectory; local maxima are kept when they
exceed min(f) + 0.3 * (max(f) - min(f)); a point is oscillatory when >= 6 peaks
remain, the global peak-to-trough amplitude is >= 1.5 Hz and the median per-cycle
amplitude is >= 0.75 Hz. Frequency = median of 1 / (inter-peak interval).

Outputs (default: ./outputs/ next to this script)
-------------------------------------------------
outputs/success_factor_frequency_map/
    mean_field_U_a_frequency_map.svg / .png
    frequency_map_long.csv          (U, a, frequency_hz, is_oscillatory,
                                     median_cycle_amplitude_hz, n_thresholded_peaks)
    frequency_matrix.csv            (rows: U, columns: a)
    model_equations_and_parameters.txt
outputs/success_factor_f_r_traces/
    <label>_f_r_K60_U<U>_a<a>_w4p5.svg / .png
    <label>_trace_K60_U<U>_a<a>_w4p5.csv   (time_sec, s, r, f_hz)

Usage
-----
    python3 mean_field_with_success_factor.py            # map and traces
    python3 mean_field_with_success_factor.py map        # (U, a) frequency map only
    python3 mean_field_with_success_factor.py traces     # f and r time courses only
    python3 mean_field_with_success_factor.py traces \
        --trace-conditions "Standard:0.6:0.6,Low_U:0.4:0.6,Low_a:0.6:0.4"

Runtime: about 20 s for map and traces together (single CPU core).
Dependencies: numpy, scipy, matplotlib (tested with Python 3.8, numpy 1.22,
scipy 1.8, matplotlib 3.7).
"""

from __future__ import annotations

import argparse
from math import pi, sqrt
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import erfcx  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTDIR = SCRIPT_DIR / "outputs"

# np.trapezoid exists from NumPy 2.0; np.trapz is the identical routine in NumPy 1.x.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# Model parameters (see the module docstring).
MODEL_PARAMS = dict(
    K=60,
    tau_s=0.04,
    tau_rec=0.789,
    tau_f=0.02,
    E_L=-65.0,
    I0=10.0,
    sigma0=5.13,
    sigma1=0.0,  # not used by the model; kept so the parameter listing matches the original run
    V_th=-45.0,
    V_r=-65.0,
    tau_m=0.02,
    tau_ref=0.002,
)

# Conditions of the time courses: (label, U, a).
PUBLISHED_TRACE_CONDITIONS = [
    ("Standard", 0.6, 0.6),
    ("Low_U", 0.4, 0.6),
    ("Low_a", 0.6, 0.4),
]

# Clipping bounds applied to the state variables.
S_MAX = 80.0
R_MAX = 1.2
F_MAX = 400.0


# ============================================================
# Transfer function
# ============================================================
def lif_rate_siegert(mu: float, sigma: float, p: dict, n: int = 28) -> float:
    """Siegert firing rate (Hz) of a noisy LIF neuron for one mean input mu (mV)."""
    sigma = float(max(sigma, 1e-9))
    lower = (p["V_r"] - mu) / sigma
    upper = (p["V_th"] - mu) / sigma

    if upper > 10.0 and lower > 10.0:
        return 0.0
    if upper < -10.0 and lower < -10.0:
        return 1.0 / p["tau_ref"]

    u = np.linspace(lower, upper, n, dtype=float)
    integral = _trapezoid(erfcx(-u), u)
    t_isi = p["tau_ref"] + p["tau_m"] * sqrt(pi) * integral
    return max(0.0, 1.0 / t_isi) if t_isi > 0.0 else 0.0


def build_fi_lut(p: dict):
    """Tabulate F_I(mu) once and return a vectorized linear interpolator."""
    mu_grid = np.linspace(-95.0, -15.0, 1201, dtype=float)
    fi_grid = np.array(
        [lif_rate_siegert(mu, p["sigma0"], p) for mu in mu_grid],
        dtype=float,
    )

    def fi(mu):
        mu_clip = np.clip(mu, mu_grid[0], mu_grid[-1])
        return np.interp(mu_clip, mu_grid, fi_grid)

    return fi


# ============================================================
# Frequency map: (a, U) grid integration and oscillation analysis
# ============================================================
def rhs_grid(s, r, f, *, p: dict, fi, U: np.ndarray, A: np.ndarray, w_fixed: float):
    """Right-hand side evaluated on the full U x a grid at once."""
    s_eval = np.clip(s, 0.0, S_MAX)
    r_eval = np.clip(r, 0.0, R_MAX)
    f_eval = np.clip(f, 0.0, F_MAX)

    mu = p["E_L"] + p["I0"] + p["K"] * (A * w_fixed) * s_eval
    f_out = fi(mu)

    ds = -s_eval / p["tau_s"] + U * r_eval * f_eval
    dr = (1.0 - r_eval) / p["tau_rec"] - U * r_eval * f_eval
    df = (-f_eval + f_out) / p["tau_f"]
    return ds, dr, df


def simulate_aU_grid(
    p: dict,
    fi,
    U_vals: np.ndarray,
    a_vals: np.ndarray,
    *,
    w_fixed: float,
    T: float,
    dt: float,
    last_seconds: float,
) -> np.ndarray:
    """RK4 integration of all (U, a) points simultaneously.

    Returns f(t) for the last ``last_seconds`` (shape: time x n_U x n_a, float32).
    """
    U = U_vals[:, None]
    A = a_vals[None, :]

    shape = (len(U_vals), len(a_vals))
    s = np.zeros(shape, dtype=float)
    r = np.ones(shape, dtype=float)
    f = np.full(shape, 10.0, dtype=float)

    n_steps = int(round(T / dt))
    keep_steps = int(round(last_seconds / dt)) + 1
    keep_start = max(0, n_steps - keep_steps + 1)

    f_hist = np.empty((n_steps - keep_start + 1, *shape), dtype=np.float32)
    hist_i = 0

    kw = dict(p=p, fi=fi, U=U, A=A, w_fixed=w_fixed)
    for k in range(n_steps):
        k1s, k1r, k1f = rhs_grid(s, r, f, **kw)
        k2s, k2r, k2f = rhs_grid(s + 0.5 * dt * k1s, r + 0.5 * dt * k1r, f + 0.5 * dt * k1f, **kw)
        k3s, k3r, k3f = rhs_grid(s + 0.5 * dt * k2s, r + 0.5 * dt * k2r, f + 0.5 * dt * k2f, **kw)
        k4s, k4r, k4f = rhs_grid(s + dt * k3s, r + dt * k3r, f + dt * k3f, **kw)

        s = np.clip(s + (dt / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s), 0.0, S_MAX)
        r = np.clip(r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), 0.0, R_MAX)
        f = np.clip(f + (dt / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f), 0.0, F_MAX)

        # Step k advances the state to time (k + 1) * dt.
        if (k + 1) >= keep_start:
            f_hist[hist_i] = f
            hist_i += 1

        if (k + 1) % max(1, n_steps // 10) == 0:
            print(f"[map] {100.0 * (k + 1) / n_steps:5.1f}%")

    return f_hist[:hist_i]


def analyze_oscillations(f_hist: np.ndarray, *, dt: float, min_peaks: int, amp_thr: float):
    """Classify each (U, a) trajectory as oscillatory or not and estimate its frequency.

    Returns
    -------
    freq_map   : oscillation frequency (Hz), NaN for non-oscillatory points
    osc_map    : boolean oscillation mask
    amp_map    : median per-cycle amplitude (Hz)
    npeaks_map : number of thresholded peaks in the analysis window
    """
    nU, nA = f_hist.shape[1:]
    freq_map = np.full((nU, nA), np.nan, dtype=float)
    osc_map = np.zeros((nU, nA), dtype=bool)
    amp_map = np.full((nU, nA), np.nan, dtype=float)
    npeaks_map = np.zeros((nU, nA), dtype=int)

    for iU in range(nU):
        for iA in range(nA):
            ff = np.asarray(f_hist[:, iU, iA], dtype=float)
            if ff.size < 200:
                continue

            d = np.diff(ff)
            peak_idx = np.where((d[:-1] > 0.0) & (d[1:] <= 0.0))[0] + 1
            if peak_idx.size < 4:
                npeaks_map[iU, iA] = int(peak_idx.size)
                continue

            amp_global = float(ff.max() - ff.min())
            peak_height_thr = float(ff.min() + 0.3 * amp_global)
            peak_idx = peak_idx[ff[peak_idx] >= peak_height_thr]
            npeaks_map[iU, iA] = int(peak_idx.size)

            if peak_idx.size < 4:
                continue

            cycle_amps = []
            for k in range(peak_idx.size - 1):
                i0, i1 = int(peak_idx[k]), int(peak_idx[k + 1])
                if i1 <= i0 + 3:
                    continue
                seg = ff[i0 : i1 + 1]
                cycle_amps.append(float(seg.max() - seg.min()))

            if len(cycle_amps) < 3:
                continue

            amp_med = float(np.median(cycle_amps))
            amp_map[iU, iA] = amp_med

            is_osc = (
                peak_idx.size >= min_peaks
                and amp_global >= amp_thr
                and amp_med >= 0.5 * amp_thr
            )
            if not is_osc:
                continue

            periods = np.diff(peak_idx.astype(float)) * dt
            periods = periods[periods > 1e-6]
            if periods.size == 0:
                continue

            freq_map[iU, iA] = float(np.median(1.0 / periods))
            osc_map[iU, iA] = True

    return freq_map, osc_map, amp_map, npeaks_map


def plot_frequency_map(
    freq_map: np.ndarray,
    *,
    a_vals: np.ndarray,
    U_vals: np.ndarray,
    p: dict,
    w_fixed: float,
    T: float,
    outdir: Path,
    show: bool,
):
    """Frequency heat map; NaN (non-oscillatory) points use the lowest viridis colour."""
    data = np.ma.masked_invalid(freq_map)

    viridis_cmap = plt.get_cmap("viridis").copy()
    viridis_cmap.set_bad(color=viridis_cmap(0.0))

    if np.isfinite(freq_map).any():
        vmin = 0.0
        vmax = float(np.nanpercentile(freq_map, 99))
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin + 1.0
    else:
        vmin, vmax = 0.0, 1.0

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        data,
        origin="lower",
        aspect="auto",
        extent=(a_vals[0], a_vals[-1], U_vals[0], U_vals[-1]),
        cmap=viridis_cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Oscillation frequency (Hz)  [lowest colour = non-oscillatory]")

    ax.set_xlabel("a")
    ax.set_ylabel("U")
    ax.set_title(
        f"Mean-field oscillation frequency, T={T:g} s "
        f"(w={w_fixed:g} mV, tau_s={p['tau_s'] * 1e3:.0f} ms, K={p['K']})"
    )
    fig.tight_layout()

    svg_path = outdir / "mean_field_U_a_frequency_map.svg"
    png_path = outdir / "mean_field_U_a_frequency_map.png"
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return svg_path, png_path, vmin, vmax


def save_map_results(
    outdir: Path,
    *,
    U_vals: np.ndarray,
    a_vals: np.ndarray,
    freq_map: np.ndarray,
    osc_map: np.ndarray,
    amp_map: np.ndarray,
    npeaks_map: np.ndarray,
    p: dict,
    w_fixed: float,
    T: float,
    dt: float,
    last_seconds: float,
    min_peaks: int,
    amp_thr: float,
):
    """Write the frequency-map data (long table, matrix) and a parameter listing."""
    rows = []
    for iU, U in enumerate(U_vals):
        for iA, a in enumerate(a_vals):
            rows.append(
                (U, a, freq_map[iU, iA], int(osc_map[iU, iA]), amp_map[iU, iA], npeaks_map[iU, iA])
            )

    long_path = outdir / "frequency_map_long.csv"
    np.savetxt(
        long_path,
        np.asarray(rows, dtype=float),
        delimiter=",",
        header="U,a,frequency_hz,is_oscillatory,median_cycle_amplitude_hz,n_thresholded_peaks",
        comments="",
    )

    matrix_path = outdir / "frequency_matrix.csv"
    header = "U," + ",".join(f"a={a:.10g}" for a in a_vals)
    np.savetxt(matrix_path, np.column_stack([U_vals, freq_map]), delimiter=",", header=header, comments="")

    info_path = outdir / "model_equations_and_parameters.txt"
    with info_path.open("w", encoding="utf-8") as fh:
        fh.write("MODEL\n")
        fh.write("ds/dt = -s/tau_s + U*r*f\n")
        fh.write("dr/dt = (1-r)/tau_rec - U*r*f\n")
        fh.write("df/dt = (-f + F_I(mu))/tau_f\n")
        fh.write("mu = E_L + I0 + K*(a*w)*s\n\n")
        fh.write("The success factor a is applied to the postsynaptic recurrent drive only;\n")
        fh.write("it is not applied to ds/dt or dr/dt.\n\n")
        fh.write("PARAMETERS\n")
        for key, value in p.items():
            fh.write(f"{key} = {value}\n")
        fh.write(f"w_fixed = {w_fixed}\n")
        fh.write(f"T = {T}\n")
        fh.write(f"dt = {dt}\n")
        fh.write(f"last_seconds = {last_seconds}\n")
        fh.write(f"min_peaks = {min_peaks}\n")
        fh.write(f"amp_thr = {amp_thr}\n")
        fh.write(f"U_min = {U_vals[0]}\n")
        fh.write(f"U_max = {U_vals[-1]}\n")
        fh.write(f"n_U = {len(U_vals)}\n")
        fh.write(f"a_min = {a_vals[0]}\n")
        fh.write(f"a_max = {a_vals[-1]}\n")
        fh.write(f"n_a = {len(a_vals)}\n")

    return long_path, matrix_path, info_path


def run_frequency_map(args, p: dict, fi) -> None:
    """Frequency map: integrate the (U, a) grid, detect oscillations, plot and save."""
    outdir = Path(args.outdir) / "success_factor_frequency_map"
    outdir.mkdir(parents=True, exist_ok=True)

    U_vals = np.linspace(args.U_min, args.U_max, args.n_U, dtype=float)
    a_vals = np.linspace(args.a_min, args.a_max, args.n_a, dtype=float)
    print(
        f"[map] U=[{U_vals[0]}, {U_vals[-1]}], n_U={len(U_vals)}; "
        f"a=[{a_vals[0]}, {a_vals[-1]}], n_a={len(a_vals)}; w={args.w} mV"
    )

    f_hist = simulate_aU_grid(
        p, fi, U_vals, a_vals, w_fixed=args.w, T=args.T, dt=args.dt, last_seconds=args.last_seconds
    )
    freq_map, osc_map, amp_map, npeaks_map = analyze_oscillations(
        f_hist, dt=args.dt, min_peaks=args.min_peaks, amp_thr=args.amp_thr
    )
    svg_path, png_path, vmin, vmax = plot_frequency_map(
        freq_map, a_vals=a_vals, U_vals=U_vals, p=p, w_fixed=args.w, T=args.T, outdir=outdir, show=args.show
    )
    paths = save_map_results(
        outdir,
        U_vals=U_vals,
        a_vals=a_vals,
        freq_map=freq_map,
        osc_map=osc_map,
        amp_map=amp_map,
        npeaks_map=npeaks_map,
        p=p,
        w_fixed=args.w,
        T=args.T,
        dt=args.dt,
        last_seconds=args.last_seconds,
        min_peaks=args.min_peaks,
        amp_thr=args.amp_thr,
    )

    print(f"[map] oscillatory points: {int(np.count_nonzero(osc_map))}/{int(osc_map.size)}")
    print(f"[map] colour scale: vmin={vmin:.6g}, vmax={vmax:.6g} Hz")
    for path in (svg_path, png_path, *paths):
        print("  saved:", path)


# ============================================================
# Time courses of single (U, a) conditions
# ============================================================
def rhs_single(s: float, r: float, f: float, *, p: dict, fi, U: float, a: float, w_fixed: float):
    """Right-hand side for one (U, a) condition (scalar version of rhs_grid)."""
    s_eval = float(np.clip(s, 0.0, S_MAX))
    r_eval = float(np.clip(r, 0.0, R_MAX))
    f_eval = float(np.clip(f, 0.0, F_MAX))

    mu = p["E_L"] + p["I0"] + p["K"] * (a * w_fixed) * s_eval
    f_out = float(fi(mu))

    ds = -s_eval / p["tau_s"] + U * r_eval * f_eval
    dr = (1.0 - r_eval) / p["tau_rec"] - U * r_eval * f_eval
    df = (-f_eval + f_out) / p["tau_f"]
    return ds, dr, df


def simulate_single_aU(
    p: dict,
    fi,
    *,
    U: float,
    a: float,
    w_fixed: float,
    T: float,
    dt: float,
    s0: float = 0.0,
    r0: float = 1.0,
    f0: float = 10.0,
):
    """RK4 simulation of one (U, a) condition from 0 to T seconds.

    Returns t, s, r, f as 1-D arrays of length round(T / dt) + 1.
    """
    n_steps = int(round(T / dt))
    t = np.arange(n_steps + 1, dtype=float) * dt
    s = np.empty(n_steps + 1, dtype=float)
    r = np.empty(n_steps + 1, dtype=float)
    f = np.empty(n_steps + 1, dtype=float)
    s[0], r[0], f[0] = s0, r0, f0

    kw = dict(p=p, fi=fi, U=U, a=a, w_fixed=w_fixed)
    for k in range(n_steps):
        sk, rk, fk = s[k], r[k], f[k]
        k1s, k1r, k1f = rhs_single(sk, rk, fk, **kw)
        k2s, k2r, k2f = rhs_single(sk + 0.5 * dt * k1s, rk + 0.5 * dt * k1r, fk + 0.5 * dt * k1f, **kw)
        k3s, k3r, k3f = rhs_single(sk + 0.5 * dt * k2s, rk + 0.5 * dt * k2r, fk + 0.5 * dt * k2f, **kw)
        k4s, k4r, k4f = rhs_single(sk + dt * k3s, rk + dt * k3r, fk + dt * k3f, **kw)

        s[k + 1] = np.clip(sk + (dt / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s), 0.0, S_MAX)
        r[k + 1] = np.clip(rk + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), 0.0, R_MAX)
        f[k + 1] = np.clip(fk + (dt / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f), 0.0, F_MAX)

    return t, s, r, f


def number_to_filename_tag(value: float) -> str:
    """Filename-safe number: 0.2 -> '0p2', -0.5 -> 'm0p5'."""
    return f"{value:g}".replace("-", "m").replace(".", "p")


def plot_fr_trace(
    t: np.ndarray,
    f: np.ndarray,
    r: np.ndarray,
    *,
    label: str,
    U: float,
    a: float,
    w_fixed: float,
    p: dict,
    outdir: Path,
    stem: str,
    xlim: Tuple[float, float],
    f_ylim: Optional[Tuple[float, float]],
    r_ylim: Optional[Tuple[float, float]],
    show: bool = False,
):
    """Time-course figure: f on the left y-axis (blue) and r on the right y-axis (orange)."""
    fig, ax1 = plt.subplots(figsize=(8, 4))

    line_f = ax1.plot(t, f, color="tab:blue", linewidth=1.8, label="f (Hz)")
    ax1.set_xlabel("Time (sec)")
    ax1.set_ylabel("f (Hz)", color="black")
    ax1.tick_params(axis="y", labelcolor="black")
    if f_ylim is not None:
        ax1.set_ylim(*f_ylim)
    ax1.set_xlim(*xlim)

    ax2 = ax1.twinx()
    line_r = ax2.plot(t, r, color="tab:orange", linewidth=1.8, label="r")
    ax2.set_ylabel("r", color="black")
    ax2.tick_params(axis="y", labelcolor="black")
    if r_ylim is not None:
        ax2.set_ylim(*r_ylim)

    lines = line_f + line_r
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper right", frameon=False)
    ax1.set_title(
        f"{label.replace('_', ' ')}: 3-variable mean-field model\n"
        f"K={p['K']}, U={U:g}, a={a:g}, w={w_fixed:g} mV"
    )
    fig.tight_layout()

    svg_path = outdir / f"{stem}.svg"
    png_path = outdir / f"{stem}.png"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)
    return svg_path, png_path


def parse_trace_conditions(text: Optional[str]) -> List[Tuple[str, float, float]]:
    """Parse 'label:U:a,label:U:a,...' (label optional: 'U:a')."""
    if text is None:
        return list(PUBLISHED_TRACE_CONDITIONS)
    out = []
    for i, item in enumerate(x.strip() for x in text.split(",") if x.strip()):
        parts = item.split(":")
        if len(parts) == 3:
            out.append((parts[0], float(parts[1]), float(parts[2])))
        elif len(parts) == 2:
            out.append((f"condition{i + 1}", float(parts[0]), float(parts[1])))
        else:
            raise ValueError(f"Cannot parse trace condition '{item}' (expected label:U:a or U:a).")
    return out


def run_traces(args, p: dict, fi) -> None:
    """Time courses: simulate and plot the selected (U, a) conditions."""
    outdir = Path(args.outdir) / "success_factor_f_r_traces"
    outdir.mkdir(parents=True, exist_ok=True)

    for label, U_sel, a_sel in parse_trace_conditions(args.trace_conditions):
        print(f"[traces] {label}: U={U_sel:g}, a={a_sel:g}, w={args.w:g} mV")
        t, s, r, f = simulate_single_aU(p, fi, U=U_sel, a=a_sel, w_fixed=args.w, T=args.T, dt=args.dt)

        tag = (
            f"K{p['K']}_U{number_to_filename_tag(U_sel)}"
            f"_a{number_to_filename_tag(a_sel)}_w{number_to_filename_tag(args.w)}"
        )
        svg_path, png_path = plot_fr_trace(
            t,
            f,
            r,
            label=label,
            U=U_sel,
            a=a_sel,
            w_fixed=args.w,
            p=p,
            outdir=outdir,
            stem=f"{label}_f_r_{tag}",
            xlim=tuple(args.trace_xlim),
            f_ylim=tuple(args.trace_f_ylim),
            r_ylim=(0.0, 1.0),
            show=args.show,
        )
        csv_path = outdir / f"{label}_trace_{tag}.csv"
        np.savetxt(
            csv_path,
            np.column_stack([t, s, r, f]),
            delimiter=",",
            header="time_sec,s,r,f_hz",
            comments="",
        )
        for path in (svg_path, png_path, csv_path):
            print("  saved:", path)


# ============================================================
# Command line
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser(
        description="Mean-field model with spike-initiation success factor a: (U, a) frequency "
        "map and f / r time courses."
    )
    ap.add_argument(
        "panel",
        nargs="?",
        default="all",
        choices=["all", "map", "traces"],
        help="'map' = (U, a) frequency map, 'traces' = f and r time courses, 'all' = both (default).",
    )
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Output root directory.")
    ap.add_argument("--show", action="store_true", help="Show figures interactively.")

    ap.add_argument("--w", type=float, default=4.5, help="Recurrent weight w (mV).")
    ap.add_argument("--T", type=float, default=15.0, help="Simulated time (s).")
    ap.add_argument("--dt", type=float, default=0.001, help="RK4 time step (s).")

    g_map = ap.add_argument_group("map")
    g_map.add_argument("--n_a", type=int, default=30)
    g_map.add_argument("--n_U", type=int, default=30)
    g_map.add_argument("--a_min", type=float, default=0.0)
    g_map.add_argument("--a_max", type=float, default=1.0)
    g_map.add_argument("--U_min", type=float, default=0.0)
    g_map.add_argument("--U_max", type=float, default=1.0)
    g_map.add_argument("--last_seconds", type=float, default=10.0, help="Analysis window (s).")
    g_map.add_argument("--min_peaks", type=int, default=6)
    g_map.add_argument("--amp_thr", type=float, default=1.5, help="Global amplitude threshold (Hz).")

    g_tr = ap.add_argument_group("traces")
    g_tr.add_argument(
        "--trace-conditions",
        type=str,
        default=None,
        help="Comma-separated 'label:U:a' items. Default: "
        + ",".join(f"{lab}:{u:g}:{a:g}" for lab, u, a in PUBLISHED_TRACE_CONDITIONS),
    )
    g_tr.add_argument("--trace-xlim", type=float, nargs=2, default=(6.0, 12.0), help="Time window shown (s).")
    g_tr.add_argument("--trace-f-ylim", type=float, nargs=2, default=(0.0, 40.0), help="f axis limits (Hz).")
    return ap.parse_args()


def main():
    args = parse_args()

    if args.n_a < 2 or args.n_U < 2:
        raise ValueError("--n_a and --n_U must both be >= 2")
    if args.a_max <= args.a_min:
        raise ValueError("--a_max must be larger than --a_min")
    if args.U_max <= args.U_min:
        raise ValueError("--U_max must be larger than --U_min")
    if args.T <= 0.0 or args.dt <= 0.0:
        raise ValueError("--T and --dt must be positive")
    if args.last_seconds <= 0.0 or args.last_seconds > args.T:
        raise ValueError("--last_seconds must satisfy 0 < last_seconds <= T")

    p = dict(MODEL_PARAMS)
    print("Model: ds/dt = -s/tau_s + U*r*f; dr/dt = (1-r)/tau_rec - U*r*f;")
    print("       df/dt = (-f + F_I(E_L + I0 + K*(a*w)*s))/tau_f")
    print("Parameters:", p)

    fi = build_fi_lut(p)
    if args.panel in ("all", "map"):
        run_frequency_map(args, p, fi)
    if args.panel in ("all", "traces"):
        run_traces(args, p, fi)


if __name__ == "__main__":
    main()
