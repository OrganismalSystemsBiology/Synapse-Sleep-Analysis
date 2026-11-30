#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 of the SAN network screen:
random search of single-neuron SAN parameter sets that produce SWS-like burst firing.

Model
    Simplified averaged-neuron (SAN) model (Yoshida et al., 2018): leak, delayed-rectifier
    K (KvHH), voltage-gated Ca (Cav), Ca-dependent K (KCa), persistent Na (NaP) and a Ca
    pump; three ODEs (v, n, [Ca]) integrated with scipy.integrate.odeint
    (atol = rtol = 1e-5) for 10 s and sampled at 10 kHz (anmodel.models.Xmodel).
    Random parameters: g_leak, g_kvhh, g_cav, g_kca, g_nap ~ 10^U(-2, 2);
    t_ca ~ 10^U(1, 3) ms (legacy global NumPy generator, seeded per core).
    The second half of the trace (5 s) is classified with anmodel.analysis.WaveCheck and
    the parameter set is kept when the pattern is 'SWS'.

Published run
    2026_3_10, 15 cores, 48 h (original files: averaged_neuron_modelDB/ipynb/san_sws_search.py
    with package anmodel_pre2). Its 15 pickles were the input of san_network_search.py; the
    representative network uses intrinsic set no. 74 of their concatenation.

Inputs
    none
Outputs
    <out-dir>/SWS_params/<date>_SAN_ex/SWS_<date>_<core>.pickle per core, containing two
    pickled objects: the number of iterations and a DataFrame of the SWS parameter sets
    (columns g_leak, g_kvhh, g_cav, g_kca, g_nap, t_ca; t_ca is stored as a one-element
    array, as in the original files). Files are written every hour; with --save-at-end
    also when the search stops.

Usage
    python san_single_neuron_search.py                                  # published: 15 cores, 48 h
    python san_single_neuron_search.py --ncore 8 --hours 2 --seed 1 --save-at-end
    python san_single_neuron_search.py --ncore 2 --max-iter 20 --seed 1   # quick test (~10 s)

Runtime / CPU
    about 0.2-1 s per parameter set on one core; one worker process per core.
    Without --seed the per-core seeds are random; with --seed a run can be repeated
    (up to the wall-clock stop).
"""

import os

for _var in ("OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

from anmodel.search import RandomParamSearch  # noqa: E402

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(
        description="Random search of SAN single-neuron parameters with SWS-like firing "
                    "(step 1 of the SAN network screen).")
    p.add_argument("--ncore", type=int, default=15, help="worker processes (published: 15)")
    p.add_argument("--hours", type=float, default=48.0, help="wall-clock duration (published: 48)")
    p.add_argument("--samp-freq", type=int, default=10000, help="sampling frequency in Hz (10000)")
    p.add_argument("--samp-len", type=int, default=10, help="simulated duration in s (10)")
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs" / "san_single_neuron_search",
                   help="output folder (default: outputs/san_single_neuron_search next to this script)")
    p.add_argument("--seed", type=int, default=None,
                   help="seed of the per-core seeds (default: unseeded)")
    p.add_argument("--save-at-end", action="store_true",
                   help="also save when the search stops")
    p.add_argument("--max-iter", type=int, default=None,
                   help="stop every worker after this many parameter sets (tests); results are saved")
    p.add_argument("--verbose", action="store_true", help="print the pattern of every parameter set")
    return p.parse_args()


def main():
    a = parse_args()
    search = RandomParamSearch(pattern="SWS", ncore=a.ncore, hr=a.hours, samp_freq=a.samp_freq,
                               samp_len=a.samp_len, model_name="SAN_ex", out_dir=a.out_dir,
                               save_at_end=a.save_at_end, max_iter=a.max_iter, verbose=a.verbose)
    search.multi_singleprocess(seed=a.seed)
    print(f"results in {a.out_dir}")


if __name__ == "__main__":
    main()
