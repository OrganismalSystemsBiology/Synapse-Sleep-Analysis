# -*- coding: utf-8 -*-
"""
Random parameter searches of the SAN model.

RandomParamSearch
    Step 1, single neuron. Random SAN intrinsic parameters (log-uniform) are simulated
    with odeint and kept when the trace is classified as SWS-like (analysis.WaveCheck).

SynOnlyUListSearch
    Step 2, network. Every SWS-like intrinsic set is embedded in a 64 E + 16 I network
    (models.NET_SAN_STP). For up to `syn_trials_per_intrinsic` random synaptic/noise
    parameter sets, the network is simulated at every U of `U_list` and a hit is stored
    when the population spike-count CV shows a synchronized -> desynchronized
    transition with increasing U (see `criterion`). After a hit the search moves on to
    the next intrinsic set.

Both searches run one worker process per core, stop after `hr` hours (wall clock) and
pickle their results as two objects: the number of iterations, then a DataFrame.

Reproducibility
    The per-core seeds are drawn from the global NumPy generator, which is not seeded
    unless `seed` is given to multi_singleprocess().
"""

import glob
import os
import pickle
import traceback
import warnings
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from time import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from . import analysis
from . import models
from .metrics import (cv0_from_rate, evaluate_population_cv,
                      evaluate_population_cv_and_sync_corr,
                      find_decreasing_segment_with_dynamic_thresholds)


INTRINSIC_KEYS = ["g_leak", "g_kvhh", "g_cav", "g_kca", "g_nap", "t_ca"]


def _draw_core_seeds(ncore: int, seed: Optional[int]) -> List[int]:
    """Per-core seeds drawn as in the original code (np.random.randint(0, 2**16 - 1));
    the global generator is seeded first when `seed` is not None."""
    if seed is not None:
        np.random.seed(int(seed))
    return [int(np.random.randint(0, 2**16 - 1)) for _ in range(int(ncore))]


# ======================================================================
# step 1: single-neuron search
# ======================================================================

class RandomParamSearch:
    """Random search of SAN intrinsic parameters that produce SWS-like firing.

    Parameters
    ----------
    pattern : firing pattern to keep (WavePattern name), "SWS"
    ncore : number of worker processes
    hr : wall-clock duration of the search (hours)
    samp_freq : sampling frequency of the odeint solution (Hz)
    samp_len : simulated duration (s); the second half is classified
    channel_bool : channels of the X model (default: SAN)
    model_name : name used in the output folder
    out_dir : results are written to out_dir/<pattern>_params/<date>_<model_name>/
    save_at_end : also save when the search ends (otherwise results are saved every hour)
    max_iter : stop each worker after this many iterations (for tests)
    verbose : print the pattern of every iteration (as the original code did)
    """
    def __init__(self, pattern: str = 'SWS', ncore: int = 1, hr: float = 48,
                 samp_freq: int = 1000, samp_len: int = 10,
                 channel_bool: Optional[List[int]] = None, model_name: str = 'SAN_ex',
                 out_dir: Union[str, Path] = '.', save_at_end: bool = False,
                 max_iter: Optional[int] = None, verbose: bool = False) -> None:
        self.wave_check = analysis.WaveCheck(samp_freq=samp_freq)
        self.pattern = pattern
        self.ncore = int(ncore)
        self.hr = float(hr)
        self.samp_freq = samp_freq
        self.samp_len = samp_len
        self.model_name = model_name
        self.out_dir = Path(out_dir)
        self.save_at_end = bool(save_at_end)
        self.max_iter = max_iter
        self.verbose = bool(verbose)
        if channel_bool is None:
            channel_bool = models.SAN_CHANNEL_BOOL
        self.model = models.Xmodel(channel_bool)

    def result_dir(self, now: datetime) -> Path:
        """Output folder of a search started at `now`."""
        date = f'{now.year}_{now.month}_{now.day}'
        return self.out_dir / f'{self.pattern}_params' / f'{date}_{self.model_name}'

    def singleprocess(self, args: Tuple[int, datetime, float, int]) -> None:
        """Search on one core. args = (core, start datetime, start time(), seed)."""
        warnings.filterwarnings('ignore')
        core, now, time_start, rand_seed = args
        date = f'{now.year}_{now.month}_{now.day}'
        res_p = self.result_dir(now)
        res_p.mkdir(parents=True, exist_ok=True)
        save_p = res_p / f'{self.pattern}_{date}_{core}.pickle'

        def save(niter, param_df):
            with open(str(save_p), "wb") as f:
                pickle.dump(niter, f)
                pickle.dump(param_df, f)

        param_df = pd.DataFrame([])
        niter = 0
        st = time()  # start of the current hour
        np.random.seed(rand_seed)

        while True:
            niter += 1
            new_params = pd.DataFrame.from_dict(self.model.set_rand_params(), orient='index').T
            try:
                s, info = self.model.run_odeint(self.samp_freq, self.samp_len)
                v = s[self.samp_freq * self.samp_len // 2:, 0]
                pattern = self.wave_check.pattern(v, int(self.samp_freq * self.samp_len // 2))
                if self.verbose:
                    print(pattern)
                if pattern.name == self.pattern:
                    param_df = pd.concat([param_df, new_params])
                    print(f'Core {core}: hit {len(param_df)} at iteration {niter}', flush=True)

                md = time()
                if (md - st) > 60 * 60:  # hourly save
                    st = time()
                    save(niter, param_df)
                    print(datetime.now(), f'Core {core}: {len(param_df)} {self.pattern} '
                          'parameter sets were pickled.', flush=True)

                if (md - time_start) > 60 * 60 * self.hr:
                    print(f'Core {core}: {self.hr} hours have passed, so parameter search '
                          'has terminated.', flush=True)
                    break
            except Exception:
                traceback.print_exc()

            if self.max_iter is not None and niter >= int(self.max_iter):
                break

        if self.save_at_end or self.max_iter is not None:
            save(niter, param_df)

    def multi_singleprocess(self, seed: Optional[int] = None) -> None:
        """Run `ncore` workers. `seed` (optional) seeds the draw of the per-core seeds."""
        now = datetime.now()
        time_start = time()
        args = [(core, now, time_start, s)
                for core, s in enumerate(_draw_core_seeds(self.ncore, seed))]
        print(f'Random search: using {self.ncore} cores to explore {self.pattern}', flush=True)
        with Pool(processes=self.ncore) as pool:
            pool.map(self.singleprocess, args)


# ======================================================================
# step 2: network search
# ======================================================================

class SynOnlyUListSearch:
    """Search of synaptic/noise parameters giving a U-dependent synchronized ->
    desynchronized transition in a SAN network with fixed intrinsic parameters.

    Parameters (defaults = settings of the run that produced the representative
    network, run 2026_3_10)
    ----------
    intrinsic_sources : pickle file(s) or folder(s) written by RandomParamSearch
    U_list : release probabilities simulated for every trial
    criterion :
        "cv"      : a point is high-synchrony if CV >= sync_factor * CV0 and
                    low-synchrony if CV <= desync_factor * CV0 (2026_3_10 run)
        "cv_sync" : additionally sync_corr >= sync_corr_hi (high) or
                    sync_corr <= sync_corr_lo (low)
    u_mode :
        "common"          : the same U for excitatory and inhibitory synapses
                            (2026_3_10 run)
        "excitatory_only" : U is U_E, inhibitory synapses use U_I_fixed
    cv_on_population : neurons used for CV and rate, "E" (2026_3_10 run) or "ALL"
    partition_intrinsic : if True all cores share one shuffle of the intrinsic sets, so
        the cores process disjoint subsets. In the original code every core shuffles
        with its own seed and takes every ncore-th set, so the subsets overlap.
    max_iter : stop each worker after this many trials (for tests)

    Notes
    -----
    With the defaults, CV and rate are those of the E population (CV0 with N = 64),
    sync_corr is not used, and a point is valid when CV and CV0 are finite and
    rate >= min_rate_hz. The representative network is stored in
    parameters/san_network_representative.json.
    """

    def __init__(self, intrinsic_sources: Union[str, List[str]],
                 U_list: Tuple[float, ...] = (0.05, 0.1, 0.3, 0.5, 0.7, 0.9),
                 criterion: str = "cv", u_mode: str = "common", U_I_fixed: float = 0.3,
                 pattern: str = "U_TRANS", fname: str = "SAN", out_dir: Union[str, Path] = ".",
                 ncore: int = 15, hr: float = 72, NE: int = 64, NI: int = 16,
                 dt_ms: float = 0.1, T_ms: float = 11500.0, net_seed_base: int = 0,
                 syn_trials_per_intrinsic: int = 200, max_intrinsic: Optional[int] = None,
                 shuffle_intrinsic: bool = True,
                 p_ee: float = 0.2, p_ei: float = 0.4, p_ie: float = 0.5, p_ii: float = 0.5,
                 eval_window_ms: Tuple[float, float] = (1500.0, 11500.0), thr_mV: float = -20.0,
                 cv_w_ms: float = 50.0, moving_ms: float = 50.0, cv_on_population: str = "E",
                 sync_bin_ms: float = 5.0, sync_binary: bool = True, sync_on_population: str = "ALL",
                 sync_corr_hi: float = 0.15, sync_corr_lo: float = 0.05,
                 sync_factor: float = 1.8, desync_factor: float = 1.3,
                 decrease_eps: float = 0.01, min_rate_hz: float = 0.1,
                 partition_intrinsic: bool = False, max_iter: Optional[int] = None) -> None:
        if criterion not in ("cv", "cv_sync"):
            raise ValueError("criterion must be 'cv' or 'cv_sync'")
        if u_mode not in ("common", "excitatory_only"):
            raise ValueError("u_mode must be 'common' or 'excitatory_only'")
        self.intrinsic_sources = intrinsic_sources
        self.U_list = [float(u) for u in U_list]
        self.criterion = criterion
        self.u_mode = u_mode
        self.U_I_fixed = float(U_I_fixed)
        self.pattern = pattern
        self.fname = fname
        self.out_dir = Path(out_dir)
        self.ncore = int(ncore)
        self.hr = float(hr)
        self.NE = int(NE)
        self.NI = int(NI)
        self.dt_ms = float(dt_ms)
        self.T_ms = float(T_ms)
        self.net_seed_base = int(net_seed_base)
        self.syn_trials_per_intrinsic = int(syn_trials_per_intrinsic)
        self.max_intrinsic = max_intrinsic
        self.shuffle_intrinsic = bool(shuffle_intrinsic)
        self.p_ee, self.p_ei, self.p_ie, self.p_ii = float(p_ee), float(p_ei), float(p_ie), float(p_ii)
        self.eval_window_ms = tuple(eval_window_ms)
        self.thr_mV = float(thr_mV)
        self.cv_w_ms = float(cv_w_ms)
        self.moving_ms = float(moving_ms)
        self.cv_on_population = str(cv_on_population).upper()
        self.sync_bin_ms = float(sync_bin_ms)
        self.sync_binary = bool(sync_binary)
        self.sync_on_population = str(sync_on_population).upper()
        self.sync_corr_hi = float(sync_corr_hi)
        self.sync_corr_lo = float(sync_corr_lo)
        self.sync_factor = float(sync_factor)
        self.desync_factor = float(desync_factor)
        self.decrease_eps = float(decrease_eps)
        self.min_rate_hz = float(min_rate_hz)
        self.partition_intrinsic = bool(partition_intrinsic)
        self.max_iter = max_iter

    # ------------------------------------------------------------------
    # input / output
    # ------------------------------------------------------------------
    @staticmethod
    def _read_one_pickle(path: str) -> pd.DataFrame:
        with open(path, "rb") as f:
            _ = pickle.load(f)
            df = pickle.load(f)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{path} does not contain a DataFrame as 2nd object.")
        return df

    def load_intrinsic_df(self) -> pd.DataFrame:
        """Concatenate the intrinsic sets of all source pickles (sorted file names);
        the row index of this table is the `intrinsic_id` of a hit."""
        paths: List[str] = []
        sources = [self.intrinsic_sources] if isinstance(self.intrinsic_sources, (str, Path)) \
            else list(self.intrinsic_sources)
        for s in sources:
            s = str(s)
            if os.path.isdir(s):
                paths.extend(sorted(glob.glob(os.path.join(s, "*.pickle"))))
            else:
                paths.append(s)
        if not isinstance(self.intrinsic_sources, (str, Path)):
            paths = sorted(list(dict.fromkeys(paths)))
        if len(paths) == 0:
            raise FileNotFoundError("No intrinsic pickle files found.")

        df = pd.concat([self._read_one_pickle(p) for p in paths], ignore_index=True)
        missing = [c for c in INTRINSIC_KEYS if c not in df.columns]
        if missing:
            raise KeyError(f"Intrinsic DataFrame misses columns: {missing}")
        return df.dropna(subset=INTRINSIC_KEYS).reset_index(drop=True)

    def result_dir(self, now: datetime) -> Path:
        """Output folder of a search started at `now`."""
        date = f"{now.year}_{now.month}_{now.day}"
        return self.out_dir / f"{self.pattern}_params" / f"{date}_NET_SAN_STP_ULIST_{self.fname}"

    @staticmethod
    def _u_tag(u: float) -> str:
        return f"{u}".replace(".", "p")

    # ------------------------------------------------------------------
    # one trial
    # ------------------------------------------------------------------
    def _set_U(self, model, u: float) -> None:
        if self.u_mode == "common":
            model.set_U(u)
        else:
            model.set_U_pair(u, self.U_I_fixed)

    def _evaluate_U(self, model, u: float) -> Dict[str, Any]:
        """Simulate one U value and return its metrics and high/low/valid flags."""
        self._set_U(model, u)
        cv_n_sel = self.NE if self.cv_on_population == "E" else (self.NE + self.NI)
        sync_corr, n_valid_sync = np.nan, 0
        try:
            v_mat, info = model.run_odeint(samp_freq=1000, samp_len=self.T_ms)
            dt_rec_ms = float(info.get("dt_ms", self.dt_ms)) * float(info.get("record_every", 1))
            if self.criterion == "cv":
                cv, rate = evaluate_population_cv(
                    v_mat=v_mat, dt_ms=dt_rec_ms, NE=self.NE, eval_window_ms=self.eval_window_ms,
                    thr_mV=self.thr_mV, cv_w_ms=self.cv_w_ms, moving_ms=self.moving_ms,
                    on_population=self.cv_on_population,
                )
            else:
                cv, rate, sync_corr, n_valid_sync = evaluate_population_cv_and_sync_corr(
                    v_mat=v_mat, dt_ms=dt_rec_ms, NE=self.NE, eval_window_ms=self.eval_window_ms,
                    thr_mV=self.thr_mV, cv_w_ms=self.cv_w_ms, moving_ms=self.moving_ms,
                    sync_bin_ms=self.sync_bin_ms, sync_binary=self.sync_binary,
                    cv_on_population=self.cv_on_population,
                    sync_on_population=self.sync_on_population,
                )
        except Exception:
            traceback.print_exc()
            cv, rate, sync_corr, n_valid_sync = np.nan, 0.0, np.nan, 0

        cv0 = cv0_from_rate(rate_hz=rate, NE=cv_n_sel, cv_w_ms=self.cv_w_ms)
        cv_hi_thr = self.sync_factor * cv0 if np.isfinite(cv0) else np.nan
        cv_lo_thr = self.desync_factor * cv0 if np.isfinite(cv0) else np.nan
        cv_hi_hit = bool(np.isfinite(cv) and np.isfinite(cv_hi_thr) and (cv >= cv_hi_thr))
        cv_lo_hit = bool(np.isfinite(cv) and np.isfinite(cv_lo_thr) and (cv <= cv_lo_thr))
        out = dict(cv=cv, rate=rate, cv0=cv0, cv_hi_thr=cv_hi_thr, cv_lo_thr=cv_lo_thr)

        if self.criterion == "cv":
            out.update(
                hi=cv_hi_hit, lo=cv_lo_hit,
                valid=bool(np.isfinite(cv) and np.isfinite(cv0) and (rate >= self.min_rate_hz)),
            )
        else:
            corr_hi_hit = bool(np.isfinite(sync_corr) and (sync_corr >= self.sync_corr_hi))
            corr_lo_hit = bool(np.isfinite(sync_corr) and (sync_corr <= self.sync_corr_lo))
            out.update(
                sync_corr=sync_corr, n_valid_sync=int(n_valid_sync),
                cv_hi_hit=cv_hi_hit, cv_lo_hit=cv_lo_hit,
                corr_hi_hit=corr_hi_hit, corr_lo_hit=corr_lo_hit,
                hi=bool(cv_hi_hit and corr_hi_hit), lo=bool(cv_lo_hit and corr_lo_hit),
                valid=bool(np.isfinite(cv) and np.isfinite(cv0) and np.isfinite(sync_corr)
                           and (rate >= self.min_rate_hz) and (n_valid_sync >= 2)),
            )
        return out

    def _hit_row(self, intrinsic, syn, intrinsic_id, core, seg, per_u) -> Dict[str, Any]:
        """Hit-table row (same column layout as the original hit files)."""
        row: Dict[str, Any] = {}
        for k in INTRINSIC_KEYS:
            row[k] = float(intrinsic[k])
        for k in syn.keys():
            row[k] = float(syn[k])
        row["intrinsic_id"] = int(intrinsic_id)
        row["core"] = int(core)
        row.update(seg)
        i0, i1 = int(seg["start_idx"]), int(seg["end_idx"])
        row["U_start"] = float(self.U_list[i0])
        row["U_end"] = float(self.U_list[i1])

        def f(x):
            return float(x) if np.isfinite(x) else np.nan

        if self.criterion == "cv":
            for u, m in zip(self.U_list, per_u):
                tag = self._u_tag(u)
                row[f"cv_u{tag}"] = f(m["cv"])
                row[f"rate_u{tag}"] = float(m["rate"])
                row[f"cv0_u{tag}"] = f(m["cv0"])
                row[f"cv_hi_thr_u{tag}"] = f(m["cv_hi_thr"])
                row[f"cv_lo_thr_u{tag}"] = f(m["cv_lo_thr"])
                row[f"hi_hit_u{tag}"] = bool(m["hi"])
                row[f"lo_hit_u{tag}"] = bool(m["lo"])
                row[f"valid_u{tag}"] = bool(m["valid"])
            return row

        seg_sync = np.asarray([m["sync_corr"] for m in per_u[i0:i1 + 1]], dtype=float)
        row["seg_max_sync_corr"] = float(np.nanmax(seg_sync)) if seg_sync.size > 0 else np.nan
        row["seg_min_sync_corr"] = float(np.nanmin(seg_sync)) if seg_sync.size > 0 else np.nan
        row["cv_on_population"] = str(self.cv_on_population)
        row["sync_corr_hi"] = float(self.sync_corr_hi)
        row["sync_corr_lo"] = float(self.sync_corr_lo)
        row["sync_bin_ms"] = float(self.sync_bin_ms)
        row["sync_binary"] = bool(self.sync_binary)
        row["sync_on_population"] = str(self.sync_on_population)
        for u, m in zip(self.U_list, per_u):
            tag = self._u_tag(u)
            row[f"cv_u{tag}"] = f(m["cv"])
            row[f"rate_u{tag}"] = float(m["rate"])
            row[f"cv0_u{tag}"] = f(m["cv0"])
            row[f"cv_hi_thr_u{tag}"] = f(m["cv_hi_thr"])
            row[f"cv_lo_thr_u{tag}"] = f(m["cv_lo_thr"])
            row[f"sync_corr_u{tag}"] = f(m["sync_corr"])
            row[f"n_valid_sync_u{tag}"] = int(m["n_valid_sync"])
            row[f"cv_hi_hit_u{tag}"] = bool(m["cv_hi_hit"])
            row[f"cv_lo_hit_u{tag}"] = bool(m["cv_lo_hit"])
            row[f"corr_hi_hit_u{tag}"] = bool(m["corr_hi_hit"])
            row[f"corr_lo_hit_u{tag}"] = bool(m["corr_lo_hit"])
            row[f"hi_hit_u{tag}"] = bool(m["hi"])
            row[f"lo_hit_u{tag}"] = bool(m["lo"])
            row[f"valid_u{tag}"] = bool(m["valid"])
        return row

    # ------------------------------------------------------------------
    # workers
    # ------------------------------------------------------------------
    def singleprocess(self, args: Tuple[int, datetime, float, int]) -> None:
        """Search on one core. args = (core, start datetime, start time(), seed)."""
        warnings.filterwarnings('ignore')
        core, now, time_start, rand_seed = args
        intr_df = self.load_intrinsic_df()

        idx_all = np.arange(len(intr_df))
        if self.shuffle_intrinsic:
            rng = np.random.default_rng(int(rand_seed))
            rng.shuffle(idx_all)
        if self.max_intrinsic is not None:
            idx_all = idx_all[: int(self.max_intrinsic)]
        idx_core = idx_all[core::self.ncore]

        res_p = self.result_dir(now)
        res_p.mkdir(parents=True, exist_ok=True)
        date = f"{now.year}_{now.month}_{now.day}"
        save_p = res_p / f"{self.pattern}_{date}_core{core}.pickle"

        hit_df = pd.DataFrame([])
        niter = 0
        st = time()

        def save():
            with open(str(save_p), "wb") as f:
                pickle.dump(niter, f)
                pickle.dump(hit_df, f)

        for intrinsic_id in idx_core:
            intrinsic = intr_df.loc[int(intrinsic_id)].to_dict()
            model = models.NET_SAN_STP(
                NE=self.NE, NI=self.NI, net_seed=self.net_seed_base + int(intrinsic_id),
                p_ee=self.p_ee, p_ei=self.p_ei, p_ie=self.p_ie, p_ii=self.p_ii, dt_ms=self.dt_ms,
            )
            model.set_intrinsic_fixed(intrinsic)

            for _trial in range(self.syn_trials_per_intrinsic):
                niter += 1
                syn = model.gen_syn_params()
                model.set_syn_params(syn)

                per_u = [self._evaluate_U(model, u) for u in self.U_list]
                seg = find_decreasing_segment_with_dynamic_thresholds(
                    U_list=self.U_list,
                    cv_list=[m["cv"] for m in per_u],
                    valid_list=[m["valid"] for m in per_u],
                    hi_hit_list=[m["hi"] for m in per_u],
                    lo_hit_list=[m["lo"] for m in per_u],
                    decrease_eps=self.decrease_eps,
                )
                if seg is not None:
                    row = self._hit_row(intrinsic, syn, intrinsic_id, core, seg, per_u)
                    hit_df = pd.concat([hit_df, pd.DataFrame([row])], ignore_index=True)
                    print(f"[core {core}] HIT: intrinsic_id={intrinsic_id}, "
                          f"seg=({row['U_start']}->{row['U_end']})", flush=True)
                    break  # one hit per intrinsic set

                md = time()
                if (md - st) > 60 * 60:  # hourly save
                    st = time()
                    save()
                    print(datetime.now(), f"[core {core}] saved hits={len(hit_df)}", flush=True)
                if (md - time_start) > 60 * 60 * self.hr or \
                        (self.max_iter is not None and niter >= int(self.max_iter)):
                    print(f"[core {core}] time or iteration limit reached -> terminate.", flush=True)
                    save()
                    return

            md = time()
            if (md - st) > 60 * 60:
                st = time()
                save()
                print(datetime.now(), f"[core {core}] saved hits={len(hit_df)}", flush=True)
            if (md - time_start) > 60 * 60 * self.hr or \
                    (self.max_iter is not None and niter >= int(self.max_iter)):
                print(f"[core {core}] time or iteration limit reached -> terminate.", flush=True)
                save()
                return

        save()
        print(f"[core {core}] finished. total hits={len(hit_df)}", flush=True)

    def multi_singleprocess(self, seed: Optional[int] = None) -> None:
        """Run `ncore` workers. `seed` (optional) seeds the draw of the per-core seeds."""
        now = datetime.now()
        time_start = time()
        print(f"Syn-only U-list search: criterion={self.criterion}, u_mode={self.u_mode}, "
              f"ncore={self.ncore}, hr={self.hr}, U_list={self.U_list}, "
              f"cv_on_population={self.cv_on_population}", flush=True)
        seeds = _draw_core_seeds(self.ncore, seed)
        if self.partition_intrinsic:
            seeds = [seeds[0]] * self.ncore
        args = [(core, now, float(time_start), s) for core, s in enumerate(seeds)]
        if self.ncore == 1:
            self.singleprocess(args[0])
            return
        with Pool(processes=self.ncore) as pool:
            pool.map(self.singleprocess, args)
