#!/usr/bin/env python3
"""
Fraction of the excitatory-only hit parameter sets that oscillate at 0.1-4 Hz,
as a function of the release probability U and the synaptic weight w (gE).

Two steps (subcommands):

  simulate  For every hit parameter set of the excitatory-only random search
            (hits/sample*/condition.json written by lif_random_search.py), simulate the
            80-neuron LIF network on a 50 x 50 grid of (U, w) while keeping the other
            parameters of the set (tau_rec, r_ext, mu_bg, sigma_bg) fixed, and detect
            oscillations of the population rate. Results are appended to
            <out_root>/sample<id>/grid_results.csv, so an interrupted run can be resumed.
  plot      Count, for each grid point, the parameter sets whose population rate
            oscillates (osc == 1) with a frequency of 0.1-4 Hz and draw the fraction of
            parameter sets as a heatmap (the published panel).

Model and analysis are identical to lif_random_search.py (functions imported from it):
80 excitatory LIF neurons, p = 0.2, vesicle depletion with U and tau_rec, Poisson input and
OU background, dt = 0.1 ms, T = 11.5 s, analysis window 1.5-11.5 s. U is applied to all
recurrent synapses and to the external input (pulse size w * U / 2). The oscillation
frequency is estimated from the 5-ms population rate (peak intervals, else autocorrelation,
else Welch spectrum) with the same detection thresholds as in the search. Every grid point
has its own deterministic noise seed (run seed, sample id, grid indices, parameters).

Grid used for the published panel (see the run configuration stored with the original
results): U = linspace(0.001, 1.0, 50) and w = linspace(0.001, 4.0, 50), run seed 1.
These are the defaults.

Usage
-----
    # 1) grid simulations (about 3.25 million 11.5-s simulations, 10-40 s each on one core)
    python hit_oscillation_fraction_map.py simulate \
        --hit_root outputs/lif_random_search_e_only/seed_1/hits \
        --out_root outputs/hit_U_w_grid --n_proc 15

    # 2) heatmap
    python hit_oscillation_fraction_map.py plot --root outputs/hit_U_w_grid \
        --out_dir outputs/hit_oscillation_fraction_map

    # Using the original result folders instead:
    #   --hit_root <LIF>/random_search_Eonly_syncorr3/seed_1/hits
    #   --root     <LIF>/random_search_Eonly_syncorr3/seed_1/hit_grid_U_gE_osc50

Outputs
-------
simulate: <out_root>/sample<id>/grid_results.csv, source_condition.json,
          <out_root>/run_config.json, <out_root>/all_grid_results.csv
plot:     <out_dir>/osc_fraction_0p1_4Hz_U_w_heatmap.svg (+ .png)
          <out_dir>/osc_fraction_0p1_4Hz_matrix.csv   (rows U, columns w)
          <out_dir>/osc_count_0p1_4Hz_matrix.csv
          <out_dir>/osc_0p1_4Hz_long_summary.csv
          <out_dir>/plot_config.json

Runtime: the published grid took about 3 weeks with 15 worker processes; plotting takes a
few minutes (one CSV file per hit parameter set).

Requirements: Python >= 3.8, numpy, scipy, pandas, matplotlib; lif_random_search.py in the
same folder.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import lif_random_search as lrs  # noqa: E402

SPEC = lrs.NETWORKS["e_only"]
N = SPEC.n

# Published grid
DEFAULT_U_MIN, DEFAULT_U_MAX, DEFAULT_N_U = 0.001, 1.0, 50
DEFAULT_GE_MIN, DEFAULT_GE_MAX, DEFAULT_N_GE = 0.001, 4.0, 50
DEFAULT_FREQ_MIN, DEFAULT_FREQ_MAX = 0.1, 4.0


@dataclass(frozen=True)
class HitCond:
    """Fixed parameters of one hit parameter set (w and U are replaced by the grid values)."""
    sample_id: int
    g_E_base_original: float
    tau_rec_E: float
    ext_rate: float
    bg_mu: float
    bg_std: float
    condition_json: str


def sample_tag(sample_id: int) -> str:
    return f"sample{int(sample_id):06d}"


def seed_from_grid(cond: HitCond, *, base_seed: int, u_idx: int, gE_idx: int,
                   Uex: float, gE: float) -> int:
    """Deterministic noise seed of one grid point (independent of processing order)."""
    def q(x: float, scale: int) -> int:
        return int(round(float(x) * scale))

    return lrs.seed_mix([
        int(base_seed),
        int(cond.sample_id),
        int(u_idx),
        int(gE_idx),
        q(Uex, 10**6),
        q(gE, 10**6),
        q(cond.tau_rec_E, 10**2),
        q(cond.ext_rate, 10**3),
        q(cond.bg_mu, 10**7),
        q(cond.bg_std, 10**7),
    ])


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _json_float(x: Any) -> Any:
    """CSV-safe scalar (non-finite floats become NaN)."""
    if isinstance(x, (np.floating, float)):
        xf = float(x)
        return xf if np.isfinite(xf) else np.nan
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


# ============================================================
# simulate: one grid point
# ============================================================

ROW_COLUMNS = [
    "status", "error", "condition_json",
    "sample_id", "source_gE_base", "tau_rec_E", "ext_rate", "bg_mu", "bg_std",
    "u_idx", "gE_idx", "Uex", "gE",
    "osc", "osc_freq", "osc_method",
    "freq_time", "freq_acf", "freq_psd", "n_peaks", "acf_peak", "snr_db", "Q",
    "amp_rob", "rel_amp",
    "mean_freq", "max_freq_per_100ms_total", "rate_hz",
    "cv", "cv0", "cv_ratio", "sync_corr", "sync_n_valid", "total_spikes",
    "elapsed_sec",
]

_POSTS_OF: List[np.ndarray] = []


def _posts_of() -> List[np.ndarray]:
    """Fixed connectivity (same seed as the random search), built once per process."""
    if not _POSTS_OF:
        _POSTS_OF.extend(lrs.build_connectivity(SPEC))
    return _POSTS_OF


def run_one_grid(task: Dict[str, Any]) -> Dict[str, Any]:
    """Simulate one (U, w) grid point of one hit parameter set and return its result row."""
    t0 = time.time()
    cond = HitCond(**{k: task[k] for k in HitCond.__dataclass_fields__})
    u_idx = int(task["u_idx"])
    gE_idx = int(task["gE_idx"])
    Uex = float(task["Uex"])
    gE_base = float(task["gE"])
    base_seed = int(task["seed"])

    row: Dict[str, Any] = {
        "status": "err",
        "error": "",
        "condition_json": cond.condition_json,
        "sample_id": cond.sample_id,
        "source_gE_base": cond.g_E_base_original,
        "tau_rec_E": cond.tau_rec_E,
        "ext_rate": cond.ext_rate,
        "bg_mu": cond.bg_mu,
        "bg_std": cond.bg_std,
        "u_idx": u_idx,
        "gE_idx": gE_idx,
        "Uex": Uex,
        "gE": gE_base,
    }

    try:
        rng = np.random.default_rng(
            seed_from_grid(cond, base_seed=base_seed, u_idx=u_idx, gE_idx=gE_idx, Uex=Uex, gE=gE_base)
        )

        # Weight and background scaled exactly as in the random search (factor 1 for N = 80)
        g_E_eff = float(gE_base) * (SPEC.n_exc_ref - 1) / max(1, (N - 1))
        grid_cond = lrs.CondEOnly(sample_id=cond.sample_id, g_E_base=gE_base, tau_rec_E=cond.tau_rec_E,
                                  ext_rate=cond.ext_rate, bg_mu=cond.bg_mu, bg_std=cond.bg_std)
        mu_ge, std_ge, mu_gi, std_gi = lrs.background_arrays(SPEC, grid_cond)

        spike_times = lrs.simulate_network(
            rng=rng,
            posts_of=_posts_of(),
            USE_col=np.full(N, Uex, dtype=np.float32),
            tau_rec_col=np.full(N, cond.tau_rec_E, dtype=np.float32),
            tau_fac_col=np.full(N, lrs.TAU_FAC_E, dtype=np.float32),
            tau_s_col=np.full(N, lrs.TAU_S_E, dtype=np.float32),
            g_col=np.full(N, g_E_eff, dtype=np.float32),
            Erev_col=np.full(N, lrs.EREV_E, dtype=np.float32),
            p_ext=np.full(N, cond.ext_rate * (lrs.DT * 1e-3), dtype=np.float32),
            ext_gain=g_E_eff * (0.5 * float(Uex)),
            mu_ge=mu_ge, std_ge=std_ge, mu_gi=mu_gi, std_gi=std_gi,
        )

        spts = lrs.spike_times_to_binary(spike_times, T_ms=lrs.T_MS, dt_ms=lrs.DT).astype(np.uint8)

        cv_pop, rate_hz = lrs.evaluate_population_cv_from_spts(
            spts,
            N_sel=N,
            dt_ms=lrs.DT,
            t_start_ms=lrs.T_START_MS,
            t_end_ms=lrs.T_END_MS,
            cv_w_ms=lrs.CV_W_MS,
            moving_ms=lrs.MOVING_MS,
        )
        cv0 = lrs.cv0_from_rate(rate_hz=rate_hz, N_sel=N, cv_w_ms=lrs.CV_W_MS)
        cv_ratio = cv_pop / cv0 if np.isfinite(cv_pop) and np.isfinite(cv0) and cv0 > 0.0 else np.nan

        Xsync, _, _ = lrs.build_binned_spike_matrix(
            spk_times=spike_times,
            neuron_indices=np.arange(N, dtype=int),
            t_start_ms=lrs.T_START_MS,
            t_end_ms=lrs.T_END_MS,
            bin_ms=lrs.SYNC_BIN_MS,
            binary=lrs.SYNC_BINARY,
        )
        sync_corr, n_valid_sync = lrs.mean_pairwise_zero_lag_corr(Xsync)

        dur_s_total = lrs.T_MS * 1e-3
        mean_freq = float(np.mean([len(spike_times[i]) / dur_s_total for i in range(N)]))
        total_spikes = int(sum(len(x) for x in spike_times))

        _, _, max_freq_100ms, _, _ = lrs.pop_total_rate_and_max(
            spts,
            dt_ms=lrs.DT,
            group_mask=np.ones(N, dtype=bool),
            window_ms=100.0,
            step_ms=1.0,
            t_start_ms=lrs.T_START_MS,
            t_end_ms=lrs.T_END_MS,
        )

        t_rate, rate_hz_trace = lrs.population_rate_hz_from_spts(
            spts, Nn=N, dt_ms=lrs.DT, bin_ms=5.0, smooth_ms=0.0,
        )
        is_osc, f_osc, osc_info = lrs.detect_oscillation_and_freq(t_rate, rate_hz_trace, lrs.OSC_DETECTION_CFG)

        row.update({
            "status": "ok",
            "osc": int(bool(is_osc)),
            "osc_freq": float(f_osc) if np.isfinite(f_osc) else np.nan,
            "osc_method": str(osc_info.get("method", "none")),
            "freq_time": _safe_float(osc_info.get("freq_time", np.nan)),
            "freq_acf": _safe_float(osc_info.get("freq_acf", np.nan)),
            "freq_psd": _safe_float(osc_info.get("freq_psd", np.nan)),
            "n_peaks": int(osc_info.get("n_peaks", 0)),
            "acf_peak": _safe_float(osc_info.get("acf_peak", np.nan)),
            "snr_db": _safe_float(osc_info.get("snr_db", np.nan)),
            "Q": _safe_float(osc_info.get("Q", np.nan)),
            "amp_rob": _safe_float(osc_info.get("amp_rob", np.nan)),
            "rel_amp": _safe_float(osc_info.get("rel_amp", np.nan)),
            "mean_freq": mean_freq,
            "max_freq_per_100ms_total": float(max_freq_100ms),
            "rate_hz": float(rate_hz),
            "cv": float(cv_pop) if np.isfinite(cv_pop) else np.nan,
            "cv0": float(cv0) if np.isfinite(cv0) else np.nan,
            "cv_ratio": float(cv_ratio) if np.isfinite(cv_ratio) else np.nan,
            "sync_corr": float(sync_corr) if np.isfinite(sync_corr) else np.nan,
            "sync_n_valid": int(n_valid_sync),
            "total_spikes": total_spikes,
            "elapsed_sec": float(time.time() - t0),
        })
        return {k: _json_float(v) for k, v in row.items()}

    except Exception as e:
        row["status"] = "err"
        row["error"] = repr(e) + "\n" + traceback.format_exc(limit=5)
        row["elapsed_sec"] = float(time.time() - t0)
        for k in ROW_COLUMNS:
            row.setdefault(k, np.nan)
        return {k: _json_float(v) for k, v in row.items()}


# ============================================================
# simulate: input, resume and output handling
# ============================================================

def read_hit_conditions(hit_root: Path) -> List[HitCond]:
    """Read sample*/condition.json files written by the random search."""
    condition_paths = sorted(hit_root.glob("*/condition.json"))
    if not condition_paths:
        condition_paths = sorted(hit_root.glob("**/condition.json"))

    conds: List[HitCond] = []
    seen = set()
    for path in condition_paths:
        with open(path, "r", encoding="utf-8") as f:
            params = json.load(f).get("params", {})
        if not params:
            continue
        sample_id = int(params["sample_id"])
        key = (sample_id, str(path.resolve()))
        if key in seen:
            continue
        seen.add(key)
        conds.append(HitCond(
            sample_id=sample_id,
            g_E_base_original=float(params["g_E_base"]),
            tau_rec_E=float(params["tau_rec_E"]),
            ext_rate=float(params["ext_rate"]),
            bg_mu=float(params["bg_mu"]),
            bg_std=float(params["bg_std"]),
            condition_json=str(path),
        ))
    conds.sort(key=lambda c: c.sample_id)
    return conds


def result_csv_for_sample(out_root: Path, sample_id: int) -> Path:
    return out_root / sample_tag(sample_id) / "grid_results.csv"


def read_completed_pairs(csv_path: Path, *, rerun_errors: bool) -> Set[Tuple[int, int]]:
    """Grid points already present in a per-sample result file."""
    if not csv_path.exists():
        return set()
    try:
        df = pd.read_csv(csv_path, usecols=["u_idx", "gE_idx", "status"])
    except Exception:
        return set()
    if rerun_errors:
        df = df[df["status"].astype(str) == "ok"]
    return set((int(r.u_idx), int(r.gE_idx)) for r in df.itertuples(index=False))


def append_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_COLUMNS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, np.nan) for k in ROW_COLUMNS})
        f.flush()
        os.fsync(f.fileno())


def cleanup_and_sort_sample_csv(csv_path: Path) -> None:
    """Keep the latest row per grid point and sort by (u_idx, gE_idx)."""
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return
    df["_row_order"] = np.arange(len(df))
    df = df.sort_values("_row_order").drop_duplicates(["u_idx", "gE_idx"], keep="last")
    df = df.drop(columns=["_row_order"])
    df = df.sort_values(["u_idx", "gE_idx"]).reset_index(drop=True)
    tmp = csv_path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, csv_path)


def build_tasks(conds: List[HitCond], U_values: np.ndarray, gE_values: np.ndarray, *,
                out_root: Path, seed: int, overwrite: bool, rerun_errors: bool,
                u_indices=None, ge_indices=None) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for cond in conds:
        sample_dir = out_root / sample_tag(cond.sample_id)
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_csv = sample_dir / "grid_results.csv"
        if overwrite and sample_csv.exists():
            sample_csv.unlink()
        completed = read_completed_pairs(sample_csv, rerun_errors=rerun_errors)

        with open(sample_dir / "source_condition.json", "w", encoding="utf-8") as f:
            json.dump(asdict(cond), f, ensure_ascii=False, indent=2)

        for u_idx, Uex in enumerate(U_values):
            if u_indices is not None and u_idx not in u_indices:
                continue
            for gE_idx, gE in enumerate(gE_values):
                if ge_indices is not None and gE_idx not in ge_indices:
                    continue
                if (u_idx, gE_idx) in completed:
                    continue
                task = asdict(cond)
                task.update({"u_idx": int(u_idx), "gE_idx": int(gE_idx), "Uex": float(Uex),
                             "gE": float(gE), "seed": int(seed)})
                tasks.append(task)
    return tasks


def write_run_config(out_root: Path, *, args: argparse.Namespace, U_values: np.ndarray,
                     gE_values: np.ndarray, n_conditions: int, n_tasks: int) -> None:
    cfg = {
        "seed": int(args.seed),
        "hit_root": str(args.hit_root),
        "out_root": str(args.out_root),
        "n_conditions": int(n_conditions),
        "n_tasks_remaining_at_start": int(n_tasks),
        "U_values": [float(x) for x in U_values],
        "gE_values": [float(x) for x in gE_values],
        "osc_profile": "very_loose",
        "n_proc": int(args.n_proc),
        "overwrite": bool(args.overwrite),
        "rerun_errors": bool(args.rerun_errors),
        "model_constants": {
            "N": N,
            "T_ms": lrs.T_MS,
            "dt": lrs.DT,
            "t_start_ms": lrs.T_START_MS,
            "t_end_ms": lrs.T_END_MS,
            "cv_w_ms": lrs.CV_W_MS,
            "moving_ms": lrs.MOVING_MS,
            "p_conn": SPEC.p_ee,
            "connectivity_seed": lrs.CONNECTIVITY_SEED,
            "EL": lrs.EL,
            "Vreset": lrs.VRESET,
            "tau_m": lrs.TAU_M,
            "refrac_ms": lrs.REFRAC_MS,
            "Vth": lrs.VTH,
            "tau_fac_E": lrs.TAU_FAC_E,
            "tau_s_E": lrs.TAU_S_E,
            "Erev_E": lrs.EREV_E,
            "Erev_I_bg": lrs.EREV_I,
            "BG_OU_CFG": asdict(lrs.BG_OU_CFG),
            "SYNC_BIN_MS": lrs.SYNC_BIN_MS,
            "SYNC_BINARY": lrs.SYNC_BINARY,
            "SYNC_ON_POPULATION": SPEC.sync_population,
        },
        "osc_cfg": lrs.OSC_DETECTION_CFG,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def combine_outputs(out_root: Path, conds: List[HitCond]) -> Path:
    dfs = []
    for c in conds:
        p = result_csv_for_sample(out_root, c.sample_id)
        if not p.exists():
            continue
        cleanup_and_sort_sample_csv(p)
        try:
            dfs.append(pd.read_csv(p))
        except Exception:
            print(f"[warning] failed to read {p}", file=sys.stderr)
    out_csv = out_root / "all_grid_results.csv"
    if dfs:
        all_df = pd.concat(dfs, ignore_index=True)
        all_df = all_df.sort_values(["sample_id", "u_idx", "gE_idx"]).reset_index(drop=True)
        all_df.to_csv(out_csv, index=False)
    else:
        pd.DataFrame(columns=ROW_COLUMNS).to_csv(out_csv, index=False)
    return out_csv


def cmd_simulate(args: argparse.Namespace) -> None:
    U_values = np.linspace(float(args.u_min), float(args.u_max), int(args.n_u))
    gE_values = np.linspace(float(args.ge_min), float(args.ge_max), int(args.n_ge))

    if not args.hit_root.exists():
        raise FileNotFoundError(f"--hit_root does not exist: {args.hit_root}")
    conds = read_hit_conditions(args.hit_root)
    if args.sample_ids is not None:
        wanted = set(args.sample_ids)
        conds = [c for c in conds if c.sample_id in wanted]
    if not conds:
        raise RuntimeError(f"No condition.json files found under {args.hit_root}")

    tasks = build_tasks(
        conds, U_values, gE_values,
        out_root=args.out_root, seed=args.seed,
        overwrite=bool(args.overwrite), rerun_errors=bool(args.rerun_errors),
        u_indices=None if args.u_indices is None else set(args.u_indices),
        ge_indices=None if args.ge_indices is None else set(args.ge_indices),
    )
    write_run_config(args.out_root, args=args, U_values=U_values, gE_values=gE_values,
                     n_conditions=len(conds), n_tasks=len(tasks))

    print(f"[input] hit_root={args.hit_root}  n_conditions={len(conds)}")
    print(f"[grid] U: {len(U_values)} values {U_values[0]:.6g}-{U_values[-1]:.6g}; "
          f"w: {len(gE_values)} values {gE_values[0]:.6g}-{gE_values[-1]:.6g}")
    print(f"[resume] remaining_tasks={len(tasks)}")
    print(f"[output] out_root={args.out_root}")

    if tasks:
        t_start = time.time()
        n_ok = n_err = 0
        ctx = get_context(args.start_method)
        with ctx.Pool(processes=args.n_proc, maxtasksperchild=50) as pool:
            for i, row in enumerate(pool.imap_unordered(run_one_grid, tasks, chunksize=1), start=1):
                append_row(result_csv_for_sample(args.out_root, int(row["sample_id"])), row)
                if row.get("status") == "ok":
                    n_ok += 1
                else:
                    n_err += 1
                if i % 10 == 0 or i == len(tasks):
                    elapsed = time.time() - t_start
                    print(f"[progress] done={i}/{len(tasks)} ok={n_ok} err={n_err} "
                          f"sample={row['sample_id']} U={float(row.get('Uex', np.nan)):.4g} "
                          f"w={float(row.get('gE', np.nan)):.4g} osc={row.get('osc', np.nan)} "
                          f"freq={float(row.get('osc_freq', np.nan)):.4g} "
                          f"rate={i / elapsed if elapsed > 0 else float('nan'):.3f} sims/s", flush=True)

    out_csv = combine_outputs(args.out_root, conds)
    print(f"[done] combined CSV: {out_csv}")


# ============================================================
# plot
# ============================================================

REQUIRED_COLUMNS = ["status", "sample_id", "u_idx", "gE_idx", "Uex", "gE", "osc", "osc_freq"]


def find_grid_csvs(root: Path) -> List[Path]:
    paths = sorted(root.glob("sample*/grid_results.csv"))
    if not paths:
        paths = sorted(root.glob("**/grid_results.csv"))
    return [p for p in paths if p.name == "grid_results.csv" and p.parent.name.startswith("sample")]


def read_one_grid_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, usecols=lambda c: c in REQUIRED_COLUMNS)
    except Exception as e:
        print(f"[warning] failed to read {path}: {e}")
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print(f"[warning] skip {path}; missing columns: {missing}")
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    # Keep the latest row if a grid point was rerun
    df["_row_order"] = np.arange(len(df), dtype=int)
    df = df.sort_values("_row_order").drop_duplicates(["sample_id", "u_idx", "gE_idx"], keep="last")
    return df.drop(columns=["_row_order"])


def read_all_results(root: Path) -> pd.DataFrame:
    paths = find_grid_csvs(root)
    if not paths:
        raise FileNotFoundError(f"No sample*/grid_results.csv files found under: {root}")

    dfs = []
    for i, path in enumerate(paths, start=1):
        df = read_one_grid_csv(path)
        if len(df) > 0:
            dfs.append(df)
        if i % 100 == 0:
            print(f"[read] {i}/{len(paths)} files")
    if not dfs:
        raise RuntimeError("No valid grid_results.csv files were loaded.")

    all_df = pd.concat(dfs, ignore_index=True)
    for c in ["sample_id", "u_idx", "gE_idx", "osc", "Uex", "gE", "osc_freq"]:
        all_df[c] = pd.to_numeric(all_df[c], errors="coerce")
    all_df["status"] = all_df["status"].astype(str)

    all_df = all_df.dropna(subset=["sample_id", "u_idx", "gE_idx", "Uex", "gE"])
    for c in ["sample_id", "u_idx", "gE_idx"]:
        all_df[c] = all_df[c].astype(int)

    all_df["_global_order"] = np.arange(len(all_df), dtype=int)
    all_df = (
        all_df.sort_values("_global_order")
        .drop_duplicates(["sample_id", "u_idx", "gE_idx"], keep="last")
        .drop(columns=["_global_order"])
        .reset_index(drop=True)
    )
    return all_df


def make_count_tables(df: pd.DataFrame, *, freq_min: float, freq_max: float):
    """Count / fraction of parameter sets with osc == 1, status ok and freq in [freq_min, freq_max]."""
    valid = np.isfinite(df["osc_freq"].to_numpy(dtype=float))
    valid &= df["osc_freq"].between(freq_min, freq_max, inclusive="both").to_numpy()
    valid &= (df["status"].astype(str).to_numpy() == "ok")
    valid &= (pd.to_numeric(df["osc"], errors="coerce").fillna(0).astype(int).to_numpy() == 1)

    df2 = df.copy()
    df2["in_freq_band"] = valid.astype(int)

    grid = (
        df2[["u_idx", "gE_idx", "Uex", "gE"]]
        .drop_duplicates(["u_idx", "gE_idx"])
        .sort_values(["u_idx", "gE_idx"])
        .reset_index(drop=True)
    )
    u_table = grid[["u_idx", "Uex"]].drop_duplicates().sort_values("u_idx")
    ge_table = grid[["gE_idx", "gE"]].drop_duplicates().sort_values("gE_idx")
    u_indices = u_table["u_idx"].to_numpy(dtype=int)
    ge_indices = ge_table["gE_idx"].to_numpy(dtype=int)
    u_values = u_table["Uex"].to_numpy(dtype=float)
    ge_values = ge_table["gE"].to_numpy(dtype=float)

    # Numerator: parameter sets in the frequency band; denominator: parameter sets with a result
    hit_counts = (
        df2[df2["in_freq_band"] == 1]
        .groupby(["u_idx", "gE_idx"])["sample_id"].nunique()
        .rename("count_freq_band").reset_index()
    )
    total_counts = (
        df2.groupby(["u_idx", "gE_idx"])["sample_id"].nunique()
        .rename("n_samples_available").reset_index()
    )

    summary = grid.merge(total_counts, on=["u_idx", "gE_idx"], how="left")
    summary = summary.merge(hit_counts, on=["u_idx", "gE_idx"], how="left")
    summary["n_samples_available"] = summary["n_samples_available"].fillna(0).astype(int)
    summary["count_freq_band"] = summary["count_freq_band"].fillna(0).astype(int)
    summary["fraction_freq_band"] = np.where(
        summary["n_samples_available"] > 0,
        summary["count_freq_band"] / summary["n_samples_available"],
        np.nan,
    )

    count_matrix = np.zeros((len(u_indices), len(ge_indices)), dtype=float)
    fraction_matrix = np.full((len(u_indices), len(ge_indices)), np.nan, dtype=float)
    u_pos = {idx: i for i, idx in enumerate(u_indices)}
    ge_pos = {idx: j for j, idx in enumerate(ge_indices)}
    for r in summary.itertuples(index=False):
        i = u_pos[int(r.u_idx)]
        j = ge_pos[int(r.gE_idx)]
        count_matrix[i, j] = float(r.count_freq_band)
        fraction_matrix[i, j] = float(r.fraction_freq_band) if np.isfinite(r.fraction_freq_band) else np.nan

    count_df = pd.DataFrame(count_matrix, index=u_values, columns=ge_values)
    count_df.index.name = "Uex"
    count_df.columns.name = "gE"
    fraction_df = pd.DataFrame(fraction_matrix, index=u_values, columns=ge_values)
    fraction_df.index.name = "Uex"
    fraction_df.columns.name = "gE"
    return summary, count_df, fraction_df, u_values, ge_values, fraction_matrix


def centers_to_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5], dtype=float)
    mids = 0.5 * (values[:-1] + values[1:])
    first = values[0] - (mids[0] - values[0])
    last = values[-1] + (values[-1] - mids[-1])
    return np.concatenate([[first], mids, [last]])


def plot_heatmap(mat: np.ndarray, *, u_values: np.ndarray, ge_values: np.ndarray, title: str,
                 cbar_label: str, out_png: Path, out_svg: Path, dpi: int, vmin=None, vmax=None) -> None:
    """Heatmap with U on the y-axis and w (gE) on the x-axis (default colormap: viridis)."""
    ge_edges = centers_to_edges(ge_values)
    u_edges = centers_to_edges(u_values)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    mesh = ax.pcolormesh(
        ge_edges, u_edges, mat,
        shading="auto", vmin=vmin, vmax=vmax,
        edgecolors="none", linewidth=0, antialiased=False,
    )
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label(cbar_label)

    ax.set_xlabel("gE")
    ax.set_ylabel("U")
    ax.set_title(title)
    ax.grid(False)

    if len(ge_values) > 8:
        tick_idx = np.linspace(0, len(ge_values) - 1, 6).round().astype(int)
        ax.set_xticks(ge_values[tick_idx])
    if len(u_values) > 8:
        tick_idx = np.linspace(0, len(u_values) - 1, 6).round().astype(int)
        ax.set_yticks(u_values[tick_idx])

    ax.set_xlim(float(ge_edges[0]), float(ge_edges[-1]))
    ax.set_ylim(float(u_edges[0]), float(u_edges[-1]))
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    fig.savefig(out_svg)
    plt.close(fig)


def cmd_plot(args: argparse.Namespace) -> None:
    root = args.root
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    freq_min, freq_max = float(args.freq_min), float(args.freq_max)
    if freq_max < freq_min:
        raise ValueError("--freq_max must be >= --freq_min")

    print(f"[input] root={root}")
    print(f"[criterion] status == ok, osc == 1, osc_freq in [{freq_min}, {freq_max}] Hz")
    df = read_all_results(root)
    n_samples = df["sample_id"].nunique()
    print(f"[loaded] rows={len(df):,}, unique_samples={n_samples:,}")

    summary, count_df, fraction_df, u_values, ge_values, frac_mat = make_count_tables(
        df, freq_min=freq_min, freq_max=freq_max)

    band = f"{freq_min:g}_{freq_max:g}Hz".replace(".", "p")
    fraction_csv = out_dir / f"osc_fraction_{band}_matrix.csv"
    count_csv = out_dir / f"osc_count_{band}_matrix.csv"
    summary_csv = out_dir / f"osc_{band}_long_summary.csv"
    fraction_df.to_csv(fraction_csv)
    count_df.to_csv(count_csv)
    summary.to_csv(summary_csv, index=False)

    fig_svg = out_dir / f"osc_fraction_{band}_U_w_heatmap.svg"
    fig_png = out_dir / f"osc_fraction_{band}_U_w_heatmap.png"
    plot_heatmap(
        frac_mat, u_values=u_values, ge_values=ge_values,
        title=f"Fraction of samples with oscillation frequency {freq_min:g}-{freq_max:g} Hz",
        cbar_label="Fraction of available parameter sets",
        out_png=fig_png, out_svg=fig_svg, dpi=int(args.dpi), vmin=0, vmax=None,
    )

    config = {
        "root": str(root),
        "out_dir": str(out_dir),
        "freq_min": freq_min,
        "freq_max": freq_max,
        "require_status_ok": True,
        "require_osc": True,
        "n_rows_loaded": int(len(df)),
        "n_unique_samples_loaded": int(n_samples),
        "n_U_values": int(len(u_values)),
        "n_gE_values": int(len(ge_values)),
        "U_values": [float(x) for x in u_values],
        "gE_values": [float(x) for x in ge_values],
        "outputs": [str(p) for p in (fig_svg, fig_png, fraction_csv, count_csv, summary_csv)],
    }
    with open(out_dir / "plot_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    for p in config["outputs"]:
        print(f"[saved] {p}")


# ============================================================
# Command line
# ============================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="Simulate the (U, w) grid for every hit parameter set.")
    s.add_argument("--hit_root", type=Path,
                   default=SCRIPT_DIR / "outputs" / "lif_random_search_e_only" / "seed_1" / "hits",
                   help="Folder with sample*/condition.json of the excitatory-only search "
                        "(default: outputs/lif_random_search_e_only/seed_1/hits).")
    s.add_argument("--out_root", type=Path, default=SCRIPT_DIR / "outputs" / "hit_U_w_grid",
                   help="Output folder for the grid results (default: outputs/hit_U_w_grid).")
    s.add_argument("--seed", type=int, default=1, help="Run seed of the grid noise (published: 1).")
    s.add_argument("--u_min", type=float, default=DEFAULT_U_MIN, help="Smallest U of the grid (published: 0.001).")
    s.add_argument("--u_max", type=float, default=DEFAULT_U_MAX, help="Largest U of the grid (published: 1.0).")
    s.add_argument("--n_u", type=int, default=DEFAULT_N_U, help="Number of U values (published: 50).")
    s.add_argument("--ge_min", type=float, default=DEFAULT_GE_MIN, help="Smallest w of the grid (published: 0.001).")
    s.add_argument("--ge_max", type=float, default=DEFAULT_GE_MAX, help="Largest w of the grid (published: 4.0).")
    s.add_argument("--n_ge", type=int, default=DEFAULT_N_GE, help="Number of w values (published: 50).")
    s.add_argument("--sample_ids", type=int, nargs="+", default=None,
                   help="Only these hit parameter sets (default: all).")
    s.add_argument("--u_indices", type=int, nargs="+", default=None,
                   help="Only these U grid indices (for tests; default: all).")
    s.add_argument("--ge_indices", type=int, nargs="+", default=None,
                   help="Only these w grid indices (for tests; default: all).")
    s.add_argument("--n_proc", type=int, default=15, help="Number of worker processes.")
    s.add_argument("--start_method", choices=["fork", "spawn", "forkserver"], default="fork",
                   help="Multiprocessing start method.")
    s.add_argument("--overwrite", action="store_true",
                   help="Delete existing per-sample results and recompute.")
    s.add_argument("--rerun_errors", action="store_true",
                   help="When resuming, recompute grid points whose status is 'err'.")
    s.set_defaults(func=cmd_simulate)

    q = sub.add_parser("plot", help="Draw the oscillation-fraction heatmap from the grid results.")
    q.add_argument("--root", type=Path, default=SCRIPT_DIR / "outputs" / "hit_U_w_grid",
                   help="Folder with sample*/grid_results.csv (default: outputs/hit_U_w_grid).")
    q.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "hit_oscillation_fraction_map",
                   help="Output folder for the figure and tables (default: outputs/hit_oscillation_fraction_map).")
    q.add_argument("--freq_min", type=float, default=DEFAULT_FREQ_MIN, help="Lower frequency bound (Hz).")
    q.add_argument("--freq_max", type=float, default=DEFAULT_FREQ_MAX, help="Upper frequency bound (Hz).")
    q.add_argument("--dpi", type=int, default=300, help="Resolution of the PNG.")
    q.set_defaults(func=cmd_plot)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
