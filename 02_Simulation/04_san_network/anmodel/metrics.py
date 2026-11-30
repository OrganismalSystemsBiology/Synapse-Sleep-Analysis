# -*- coding: utf-8 -*-
"""
Spike-train metrics used by the network search and by san_network_figures.ipynb.

Search metrics (computed from a voltage matrix v_mat of shape (time, neurons)):
    evaluate_population_cv, evaluate_population_cv_and_sync_corr, cv0_from_rate,
    find_decreasing_segment_with_dynamic_thresholds

Representative-network metrics (computed from spike times / binary spike matrices):
    spike_times_to_binary, evaluate_population_cv_from_spts, build_binned_spike_matrix,
    mean_pairwise_zero_lag_corr, compute_time_resolved_sync_corr, detect_bursts,
    filter_bursts_by_window, burst_rate_frequency, mean_burst_duration_from_bursts,
    max_mean_rate_100ms_from_spts, population_rate_series_binned
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ======================================================================
# spike detection and binning
# ======================================================================

def detect_spikes_upcross(v, t_ms, thresh=-20.0):
    """Spike times = times t_ms[k] at which v crosses `thresh` upwards (v[k-1] < thr <= v[k])."""
    v = np.asarray(v, dtype=float)
    t_ms = np.asarray(t_ms, dtype=float)
    v0 = v[:-1]
    v1 = v[1:]
    idx = np.where((v0 < thresh) & (v1 >= thresh))[0] + 1
    return t_ms[idx]


def flatten_spike_times(spk_times, t_start_ms=None, t_end_ms=None):
    """Sorted spike times of all neurons within [t_start_ms, t_end_ms)."""
    arrs = []
    for ts in spk_times:
        ts = np.asarray(ts, dtype=float)
        if ts.size == 0:
            continue
        if t_start_ms is not None:
            ts = ts[ts >= t_start_ms]
        if t_end_ms is not None:
            ts = ts[ts < t_end_ms]
        if ts.size > 0:
            arrs.append(ts)
    if len(arrs) == 0:
        return np.empty(0, dtype=float)
    out = np.concatenate(arrs)
    out.sort()
    return out


def spike_times_to_binary(spike_times, T_ms=3000.0, dt_ms=0.1, dtype=np.uint8):
    """Binary spike matrix (neurons x floor(T_ms / dt_ms) bins); bin index = rint(t / dt_ms)."""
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


def build_binned_spike_matrix(spk_times, neuron_indices, t_start_ms, t_end_ms,
                              bin_ms=5.0, binary=True):
    """Neurons x time-bins matrix of spike counts (binary=True: 0/1) in [t_start_ms, t_end_ms).

    Returns (X, edges, centers).
    """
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

    Rows with zero variance are excluded. Returns (mean correlation, number of rows used).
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


# ======================================================================
# search metrics (from voltage matrices)
# ======================================================================

def _population_indices(NE: int, N: int, on_population: str = "ALL") -> np.ndarray:
    """Neuron indices of the excitatory ("E") or of all ("ALL") neurons."""
    on_population = str(on_population).upper()
    if on_population == "E":
        return np.arange(NE, dtype=int)
    if on_population == "ALL":
        return np.arange(N, dtype=int)
    raise ValueError("on_population must be 'E' or 'ALL'")


def cv0_from_rate(rate_hz: float, NE: int, cv_w_ms: float) -> float:
    """Expected CV of an asynchronous (independent Poisson) population:
    CV0 = 1 / sqrt(N_sel * rate_hz * cv_w_ms / 1000).

    `NE` is the number of neurons used for the CV (N_sel), not necessarily NE.
    """
    lam = float(NE) * float(rate_hz) * (float(cv_w_ms) / 1000.0)
    if not np.isfinite(lam) or lam <= 0.0:
        return np.nan
    return float(1.0 / np.sqrt(lam))


def evaluate_population_cv(v_mat: np.ndarray, dt_ms: float, NE: int,
                           eval_window_ms: Tuple[float, float] = (2000.0, 12000.0),
                           thr_mV: float = -20.0, cv_w_ms: float = 50.0,
                           moving_ms: float = 50.0, on_population: str = "ALL") -> Tuple[float, float]:
    """CV of the population spike count in cv_w_ms windows advanced by moving_ms.

    Spikes are upward crossings of thr_mV between consecutive samples of v_mat
    (time, neurons), counted at the time of the second sample, within
    [t0, t1) with t1 clipped to the last sample time.

    Returns (cv, rate_hz): rate_hz is the mean firing rate per neuron of the selected
    population ("E" or "ALL").
    """
    T, N = v_mat.shape
    if NE <= 0 or NE > N:
        return np.nan, 0.0
    if T < 3:
        return np.nan, 0.0

    sel_idx = _population_indices(NE=NE, N=N, on_population=on_population)
    N_sel = len(sel_idx)
    if N_sel <= 0:
        return np.nan, 0.0

    t0, t1 = float(eval_window_ms[0]), float(eval_window_ms[1])
    t_max = (T - 1) * float(dt_ms)
    t0 = max(0.0, min(t0, t_max))
    t1 = max(0.0, min(t1, t_max))
    if t1 <= t0:
        return np.nan, 0.0

    v0 = v_mat[:-1, :]
    v1 = v_mat[1:, :]
    cross = (v0 < thr_mV) & (v1 >= thr_mV)

    t_cross = np.arange(1, T, dtype=float) * float(dt_ms)
    mask = (t_cross >= t0) & (t_cross < t1)
    if not np.any(mask):
        return np.nan, 0.0

    cross_sel = cross[:, sel_idx]
    cross_win = cross_sel[mask, :]
    pop_counts_dt = cross_win.sum(axis=1).astype(np.float64)

    dur_s = (t1 - t0) / 1000.0
    total_spikes = float(pop_counts_dt.sum())
    rate_hz = total_spikes / (max(dur_s, 1e-12) * float(N_sel))

    win_steps = max(1, int(round(cv_w_ms / float(dt_ms))))
    step_steps = max(1, int(round(moving_ms / float(dt_ms))))
    L = pop_counts_dt.size
    if L < win_steps + 1:
        return np.nan, rate_hz

    starts = np.arange(0, L - win_steps + 1, step_steps, dtype=int)
    if starts.size < 2:
        return np.nan, rate_hz

    csum = np.concatenate([[0.0], np.cumsum(pop_counts_dt)])
    win_sums = csum[starts + win_steps] - csum[starts]

    m = float(win_sums.mean())
    if m <= 0.0:
        cv = 0.0
    else:
        cv = float(win_sums.std(ddof=0) / m)
    return cv, rate_hz


def evaluate_population_cv_and_sync_corr(v_mat: np.ndarray, dt_ms: float, NE: int,
                                         eval_window_ms: Tuple[float, float] = (2000.0, 12000.0),
                                         thr_mV: float = -20.0, cv_w_ms: float = 50.0,
                                         moving_ms: float = 50.0, sync_bin_ms: float = 5.0,
                                         sync_binary: bool = True, cv_on_population: str = "ALL",
                                         sync_on_population: str = "ALL") -> Tuple[float, float, float, int]:
    """Population spike-count CV (as evaluate_population_cv) and the mean pairwise
    zero-lag correlation of sync_bin_ms-binned spike trains.

    Returns (cv, rate_hz, sync_corr, n_valid_sync).
    """
    T, N = v_mat.shape
    if NE <= 0 or NE > N:
        return np.nan, 0.0, np.nan, 0
    if T < 3:
        return np.nan, 0.0, np.nan, 0

    cv_neurons = _population_indices(NE=NE, N=N, on_population=cv_on_population)
    sync_neurons = _population_indices(NE=NE, N=N, on_population=sync_on_population)
    if len(cv_neurons) == 0 or len(sync_neurons) == 0:
        return np.nan, 0.0, np.nan, 0

    t0, t1 = float(eval_window_ms[0]), float(eval_window_ms[1])
    t_max = (T - 1) * float(dt_ms)
    t0 = max(0.0, min(t0, t_max))
    t1 = max(0.0, min(t1, t_max))
    if t1 <= t0:
        return np.nan, 0.0, np.nan, 0

    v0 = v_mat[:-1, :]
    v1 = v_mat[1:, :]
    cross = (v0 < thr_mV) & (v1 >= thr_mV)
    t_cross = np.arange(1, T, dtype=float) * float(dt_ms)

    mask = (t_cross >= t0) & (t_cross < t1)
    if not np.any(mask):
        return np.nan, 0.0, np.nan, 0

    # CV
    cross_win = cross[mask, :]
    pop_counts_dt = cross_win[:, cv_neurons].sum(axis=1).astype(np.float64)

    dur_s = (t1 - t0) / 1000.0
    total_spikes = float(pop_counts_dt.sum())
    rate_hz = total_spikes / (max(dur_s, 1e-12) * float(len(cv_neurons)))

    win_steps = max(1, int(round(cv_w_ms / float(dt_ms))))
    step_steps = max(1, int(round(moving_ms / float(dt_ms))))
    L = pop_counts_dt.size
    if L < win_steps + 1:
        cv = np.nan
    else:
        starts = np.arange(0, L - win_steps + 1, step_steps, dtype=int)
        if starts.size < 2:
            cv = np.nan
        else:
            csum = np.concatenate([[0.0], np.cumsum(pop_counts_dt)])
            win_sums = csum[starts + win_steps] - csum[starts]
            m = float(win_sums.mean())
            if m <= 0.0:
                cv = 0.0
            else:
                cv = float(win_sums.std(ddof=0) / m)

    # pairwise synchrony
    spk_times = [t_cross[mask & cross[:, i]] for i in range(N)]
    Xsync, _, _ = build_binned_spike_matrix(
        spk_times=spk_times, neuron_indices=sync_neurons, t_start_ms=t0, t_end_ms=t1,
        bin_ms=sync_bin_ms, binary=sync_binary,
    )
    sync_corr, n_valid_sync = mean_pairwise_zero_lag_corr(Xsync)
    return cv, rate_hz, sync_corr, n_valid_sync


def find_decreasing_segment_with_dynamic_thresholds(U_list: List[float], cv_list: List[float],
                                                    valid_list: List[bool], hi_hit_list: List[bool],
                                                    lo_hit_list: List[bool],
                                                    decrease_eps: float = 0.01) -> Optional[Dict[str, Any]]:
    """Find the contiguous U segment [i..j] (j >= i + 1) of valid points in which
    cv[k + 1] <= cv[k] - decrease_eps and that contains at least one high-synchrony
    and one low-synchrony point. Among such segments the one with the largest
    drop cv[i] - cv[j] is returned as dict(start_idx, end_idx, drop, max_cv, min_cv),
    or None if there is none.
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
                seg_cv = cv_list[i:j + 1]
                seg_hi = hi_hit_list[i:j + 1]
                seg_lo = lo_hit_list[i:j + 1]
                if (any(seg_hi)) and (any(seg_lo)):
                    drop = float(cv_list[i] - cv_list[j])
                    if drop > best_drop:
                        best_drop = drop
                        best = {
                            "start_idx": i,
                            "end_idx": j,
                            "drop": drop,
                            "max_cv": float(np.nanmax(seg_cv)),
                            "min_cv": float(np.nanmin(seg_cv)),
                        }
    return best


# ======================================================================
# representative-network metrics (from spike times / binary spike matrices)
# ======================================================================

def evaluate_population_cv_from_spts(spts: np.ndarray, *, N_sel: int, dt_ms: float,
                                     t_start_ms: float, t_end_ms: float, cv_w_ms: float,
                                     moving_ms: float) -> Tuple[float, float]:
    """CV of the population spike count (cv_w_ms windows advanced by moving_ms) and the
    mean firing rate per neuron, from a binary spike matrix (neurons x bins)."""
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


def compute_time_resolved_sync_corr(spike_times, neuron_indices, t_start_ms: float,
                                    t_end_ms: float, *, bin_ms: float = 5.0,
                                    window_ms: float = 200.0, step_ms: float = 50.0,
                                    binary: bool = True):
    """Mean pairwise zero-lag correlation in sliding windows (window_ms, step_ms) of
    bin_ms-binned spike trains. Returns (window centres, correlations, n_valid)."""
    X, edges, _ = build_binned_spike_matrix(
        spk_times=spike_times, neuron_indices=neuron_indices, t_start_ms=t_start_ms,
        t_end_ms=t_end_ms, bin_ms=bin_ms, binary=binary,
    )
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        return np.empty(0, dtype=float), np.empty(0, dtype=float), np.empty(0, dtype=int)

    win_bins = max(int(round(window_ms / bin_ms)), 1)
    step_bins = max(int(round(step_ms / bin_ms)), 1)
    nbins = X.shape[1]
    if nbins < win_bins:
        corr, n_valid = mean_pairwise_zero_lag_corr(X)
        t_mid = 0.5 * (t_start_ms + t_end_ms)
        return (np.asarray([t_mid], dtype=float), np.asarray([corr], dtype=float),
                np.asarray([n_valid], dtype=int))

    t_centers, corr_vals, n_valid_vals = [], [], []
    for start_bin in range(0, nbins - win_bins + 1, step_bins):
        end_bin = start_bin + win_bins
        corr, n_valid = mean_pairwise_zero_lag_corr(X[:, start_bin:end_bin])
        t_centers.append(float(0.5 * (edges[start_bin] + edges[end_bin])))
        corr_vals.append(float(corr) if np.isfinite(corr) else np.nan)
        n_valid_vals.append(int(n_valid))
    return (np.asarray(t_centers, dtype=float), np.asarray(corr_vals, dtype=float),
            np.asarray(n_valid_vals, dtype=int))


def detect_bursts(spikes, dt_ms=0.1, window_ms=10.0, moving_ms=5.0, threshold=80,
                  merge_adjacent=True, max_duration_ms=250.0):
    """Population bursts: windows of window_ms (advanced by moving_ms) containing more
    than `threshold` spikes of all neurons; adjacent/overlapping windows are merged and
    bursts longer than max_duration_ms are discarded. Returns a list of [start_ms, end_ms]."""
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


def filter_bursts_by_window(bursts, t_start_ms: float, t_end_ms: float, mode: str = "center"):
    """Keep bursts whose centre ("center") or any part ("overlap") lies in [t_start_ms, t_end_ms)."""
    if bursts is None or len(bursts) == 0:
        return []
    selected = []
    for b in bursts:
        s_ms, e_ms = float(b[0]), float(b[1])
        if mode == "center":
            c_ms = 0.5 * (s_ms + e_ms)
            if (c_ms >= t_start_ms) and (c_ms < t_end_ms):
                selected.append([s_ms, e_ms])
        elif mode == "overlap":
            if (e_ms > t_start_ms) and (s_ms < t_end_ms):
                selected.append([s_ms, e_ms])
        else:
            raise ValueError("mode must be 'center' or 'overlap'.")
    return selected


def burst_rate_frequency(bursts, t_start_ms: float, t_end_ms: float):
    """Burst occurrence rate (Hz) = number of bursts / window duration."""
    dur_s = (float(t_end_ms) - float(t_start_ms)) * 1e-3
    if dur_s <= 0.0:
        return 0.0
    if bursts is None:
        return 0.0
    return float(len(bursts) / dur_s)


def mean_burst_duration_from_bursts(bursts):
    """Mean burst duration (ms); 0 if there is no burst."""
    if bursts is None or len(bursts) == 0:
        return 0.0
    durs = []
    for b in bursts:
        s_ms, e_ms = float(b[0]), float(b[1])
        if e_ms > s_ms:
            durs.append(e_ms - s_ms)
    if len(durs) == 0:
        return 0.0
    return float(np.mean(durs))


def max_mean_rate_100ms_from_spts(spts, *, dt_ms: float, N_neurons: int, t_start_ms: float,
                                  t_end_ms: float, window_ms: float = 100.0, step_ms: float = 1.0):
    """Maximum population rate per neuron (Hz) in window_ms windows advanced by step_ms
    within [t_start_ms, t_end_ms)."""
    spts = np.asarray(spts)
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

    pop_spikes = spts[:, start_idx:end_idx].sum(axis=0).astype(np.int64)
    if pop_spikes.size < w:
        raise ValueError(f"segment too short: L={pop_spikes.size}, window={w}")

    cs = np.concatenate(([0], np.cumsum(pop_spikes, dtype=np.int64)))
    counts = (cs[w:] - cs[:-w])[::step]
    rate_total = counts / (window_ms * 1e-3)
    max_total = float(rate_total[int(np.argmax(rate_total))])
    if N_neurons <= 0:
        return np.nan
    return float(max_total / float(N_neurons))


def population_rate_series_binned(spike_times, N: int, t_start_ms: float, t_end_ms: float,
                                  bin_ms: float = 50.0, normalize_by_neuron: bool = True):
    """Population firing rate in bin_ms bins (Hz per neuron if normalize_by_neuron).
    Returns (bin centres, rates)."""
    all_ts = flatten_spike_times(spike_times, t_start_ms=t_start_ms, t_end_ms=t_end_ms)
    if t_end_ms <= t_start_ms:
        return np.empty(0), np.empty(0)
    edges = np.arange(t_start_ms, t_end_ms + bin_ms, bin_ms, dtype=float)
    if edges.size < 2:
        edges = np.array([t_start_ms, t_end_ms], dtype=float)
    counts, _ = np.histogram(all_ts, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rate = counts.astype(float) / (bin_ms * 1e-3)
    if normalize_by_neuron:
        if N <= 0:
            rate[:] = np.nan
        else:
            rate = rate / float(N)
    return centers, rate.astype(float)
