#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 of the SAN network screen:
search of synaptic/noise parameters that make a SAN network switch from synchronized to
desynchronized firing as the synaptic release probability U increases.

Model (anmodel.networks.SANVesicleNetwork via anmodel.models.NET_SAN_STP)
    64 excitatory + 16 inhibitory SAN neurons with the intrinsic parameters of one SWS-like
    set from step 1; AMPA synapses from E and GABA_A synapses from I neurons; connection
    probabilities p_EE = 0.2, p_EI = 0.4, p_IE = 0.5, p_II = 0.5 (weights 1 / in-degree);
    per-synapse short-term depression (tau_rec,E = 800 ms, tau_rec,I = 400 ms); OU noise per
    neuron; explicit Euler, dt = 0.1 ms, 11.5 s per simulation, voltage recorded every 1 ms.
    Network seed = intrinsic_id (connectivity + noise); synaptic parameters from
    default_rng(intrinsic_id + 12345): g_AMPA, g_GABA ~ 10^U(-2, 2), tau_noise ~ U(3, 10) ms,
    sigma_noise ~ U(0, 0.05). Up to 200 parameter trials per intrinsic set; after a hit the
    search moves to the next set.

Hit criterion (window 1.5-11.5 s; CV of the population spike count in 50 ms windows,
step 50 ms; CV0 = 1 / sqrt(N * rate * 0.05 s)): a run of >= 2 consecutive valid U values
whose CV decreases by >= 0.01 per step and that contains a high-synchrony point and a
low-synchrony point.

    --preset published (default; run 2026_3_10 that produced the representative network)
        U in {0.05, 0.1, 0.3, 0.5, 0.7, 0.9}, the same U for E and I synapses,
        CV and rate of the E population (N = 64), high: CV >= 1.8 CV0, low: CV <= 1.3 CV0.
    --preset excitatory_only_cv_sync
        U_E in {0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7} with U_I = 0.3, CV over all 80
        neurons, high additionally needs sync_corr >= 0.15 and low sync_corr <= 0.05
        (mean pairwise zero-lag correlation of 5 ms binary spike trains).

Inputs
    --intrinsic: pickles (or folders searched recursively) written by
    san_single_neuron_search.py. The concatenation of the sorted files defines intrinsic_id.
Outputs
    <out-dir>/U_TRANS_params/<date>_NET_SAN_STP_ULIST_<fname>/U_TRANS_<date>_core<core>.pickle
    with two pickled objects: number of trials and the DataFrame of hits (intrinsic and
    synaptic parameters, intrinsic_id, core, transition segment and per-U metrics); written
    every hour and at the end. Row 0 of core 4 of the published run is
    ../parameters/san_network_representative.json.

Usage
    python san_network_search.py --intrinsic outputs/san_single_neuron_search      # published
    python san_network_search.py --intrinsic <folder> --preset excitatory_only_cv_sync --ncore 10
    python san_network_search.py --intrinsic <folder> --ncore 1 --max-intrinsic 1 --trials 1 \\
        --T-ms 600 --eval-window 100 600 --seed 1                                  # quick test

Runtime / CPU
    one 11.5 s simulation takes about 2 min on one core (pure-Python Euler loop), i.e.
    about 12 min per trial with 6 U values; the published run used 15 cores for 72 h.
    As in the original code each core shuffles the intrinsic sets with its own seed and
    takes every ncore-th one, so cores can repeat sets (--partition-intrinsic avoids this).
    Without --seed the per-core seeds are random.
"""

import os

for _var in ("OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

from anmodel.search import SynOnlyUListSearch  # noqa: E402

HERE = Path(__file__).resolve().parent

PRESETS = {
    "published": dict(U_list=[0.05, 0.1, 0.3, 0.5, 0.7, 0.9], criterion="cv", u_mode="common",
                      cv_on_population="E"),
    "excitatory_only_cv_sync": dict(U_list=[0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7],
                                    criterion="cv_sync", u_mode="excitatory_only",
                                    cv_on_population="ALL"),
}


def collect_pickles(paths):
    """Files are used as given; folders are searched recursively for *.pickle."""
    files = []
    for p in paths:
        p = Path(p)
        files.extend(sorted(str(f) for f in p.rglob("*.pickle")) if p.is_dir() else [str(p)])
    if not files:
        raise SystemExit(f"no intrinsic pickle files found in {paths}")
    return files


def parse_args():
    p = argparse.ArgumentParser(
        description="SAN network search for U-dependent synchronized -> desynchronized "
                    "transitions (step 2 of the SAN network screen).")
    p.add_argument("--intrinsic", nargs="+",
                   default=[str(HERE / "outputs" / "san_single_neuron_search")],
                   help="intrinsic pickles or folders (default: outputs/san_single_neuron_search)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="published",
                   help="criterion preset (default: published = run 2026_3_10)")
    p.add_argument("--U-list", type=float, nargs="+", default=None, help="override the U values")
    p.add_argument("--criterion", choices=["cv", "cv_sync"], default=None, help="override the criterion")
    p.add_argument("--u-mode", choices=["common", "excitatory_only"], default=None,
                   help="override: same U for E and I, or U = U_E with U_I fixed")
    p.add_argument("--U-I", type=float, default=0.3, help="U_I for --u-mode excitatory_only (0.3)")
    p.add_argument("--cv-population", choices=["E", "ALL"], default=None, help="override CV population")
    p.add_argument("--ncore", type=int, default=15, help="worker processes (published: 15)")
    p.add_argument("--hours", type=float, default=72.0, help="wall-clock duration (published: 72)")
    p.add_argument("--trials", type=int, default=200, help="synaptic trials per intrinsic set (200)")
    p.add_argument("--max-intrinsic", type=int, default=None, help="use only the first N shuffled sets")
    p.add_argument("--max-iter", type=int, default=None, help="stop each worker after N trials (tests)")
    p.add_argument("--NE", type=int, default=64)
    p.add_argument("--NI", type=int, default=16)
    p.add_argument("--p", type=float, nargs=4, default=[0.2, 0.4, 0.5, 0.5],
                   metavar=("P_EE", "P_EI", "P_IE", "P_II"), help="connection probabilities")
    p.add_argument("--T-ms", type=float, default=11500.0, help="simulated duration (ms)")
    p.add_argument("--eval-window", type=float, nargs=2, default=[1500.0, 11500.0],
                   metavar=("T0", "T1"), help="evaluation window (ms)")
    p.add_argument("--cv-w-ms", type=float, default=50.0)
    p.add_argument("--moving-ms", type=float, default=50.0)
    p.add_argument("--sync-factor", type=float, default=1.8)
    p.add_argument("--desync-factor", type=float, default=1.3)
    p.add_argument("--sync-corr-hi", type=float, default=0.15)
    p.add_argument("--sync-corr-lo", type=float, default=0.05)
    p.add_argument("--decrease-eps", type=float, default=0.01)
    p.add_argument("--min-rate", type=float, default=0.1, help="minimum rate (Hz) of a valid point")
    p.add_argument("--net-seed-base", type=int, default=0)
    p.add_argument("--fname", default="SAN", help="tag of the output folder")
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs" / "san_network_search",
                   help="output folder (default: outputs/san_network_search next to this script)")
    p.add_argument("--seed", type=int, default=None, help="seed of the per-core seeds")
    p.add_argument("--partition-intrinsic", action="store_true",
                   help="cores process disjoint intrinsic subsets (not done in the published run)")
    return p.parse_args()


def main():
    a = parse_args()
    cfg = dict(PRESETS[a.preset])
    for key, val in (("U_list", a.U_list), ("criterion", a.criterion), ("u_mode", a.u_mode),
                     ("cv_on_population", a.cv_population)):
        if val is not None:
            cfg[key] = val
    search = SynOnlyUListSearch(
        intrinsic_sources=collect_pickles(a.intrinsic), U_I_fixed=a.U_I, fname=a.fname,
        out_dir=a.out_dir, ncore=a.ncore, hr=a.hours, NE=a.NE, NI=a.NI, dt_ms=0.1, T_ms=a.T_ms,
        net_seed_base=a.net_seed_base, syn_trials_per_intrinsic=a.trials,
        max_intrinsic=a.max_intrinsic, p_ee=a.p[0], p_ei=a.p[1], p_ie=a.p[2], p_ii=a.p[3],
        eval_window_ms=tuple(a.eval_window), cv_w_ms=a.cv_w_ms, moving_ms=a.moving_ms,
        sync_factor=a.sync_factor, desync_factor=a.desync_factor, sync_corr_hi=a.sync_corr_hi,
        sync_corr_lo=a.sync_corr_lo, decrease_eps=a.decrease_eps, min_rate_hz=a.min_rate,
        partition_intrinsic=a.partition_intrinsic, max_iter=a.max_iter, **cfg)
    search.multi_singleprocess(seed=a.seed)
    print(f"results in {a.out_dir}")


if __name__ == "__main__":
    main()
