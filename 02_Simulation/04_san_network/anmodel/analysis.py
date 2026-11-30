# -*- coding: utf-8 -*-
"""
Firing-pattern classifier used by the single-neuron (SAN) parameter search.

WaveCheck.pattern() labels a membrane-potential trace as SWS (slow-wave-sleep-like
burst firing), AWAKE, RESTING or EXCLUDED from its detrended power spectrum and its
spike count. The criteria are those of the search that produced the SAN intrinsic
parameter sets of the paper (package 'anmodel_pre2'); they are a modified version
of the published AN-model criteria (Tatsuki et al., 2016).
"""

from enum import Flag, auto

import numpy as np
from scipy import signal
from scipy.signal import periodogram


class WavePattern(Flag):
    """Firing-pattern labels."""
    SWS = auto()
    SWS_FEW_SPIKES = auto()
    AWAKE = auto()
    RESTING = auto()
    EXCLUDED = auto()
    ERROR = auto()


class WaveCheck:
    """Classify a membrane-potential trace into a WavePattern.

    Parameters
    ----------
    samp_freq : int
        sampling frequency of the trace (Hz)
    """
    def __init__(self, samp_freq: int = 1000) -> None:
        self.wave_pattern = WavePattern
        self.samp_freq = samp_freq
        self.freq_spike = FreqSpike(samp_freq=samp_freq)

    def pattern(self, v: np.ndarray, T) -> WavePattern:
        """Return the firing pattern of trace `v` that has T samples.

        Rules (ot = T / samp_freq is the trace length in s, maxfre the peak frequency
        of the periodogram of the detrended trace, numfire the spike count):
          - EXCLUDED if v contains inf/nan, min(v) > -30 mV or max(v) > 200 mV;
          - RESTING if maxfre < 0.2 Hz;
          - SWS if numfire > 5 * maxfre * ot and either numfire < 30 * ot, or
            30 * ot <= numfire < 100 * ot with min(v) < -30 mV (otherwise EXCLUDED);
          - AWAKE if numfire <= 2 * maxfre * ot;
          - EXCLUDED otherwise.
        """
        if np.any(np.isinf(v)) or np.any(np.isnan(v)):
            return self.wave_pattern.EXCLUDED
        detv: np.ndarray = signal.detrend(v)
        f: np.ndarray  # sample frequencies
        spw: np.ndarray  # power spectrum
        f, spw = periodogram(detv, fs=self.samp_freq)
        maxamp: float = max(spw)
        nummax: int = spw.tolist().index(maxamp)
        maxfre: float = f[nummax]
        numfire: int = self.freq_spike.count_spike(v)

        ot = float(T / self.samp_freq)  # s

        if np.min(v) > -30 or np.max(v) > 200:
            return self.wave_pattern.EXCLUDED
        elif maxfre < 0.2:
            return self.wave_pattern.RESTING
        elif (0.2 < maxfre) and (numfire > ot * 5 * maxfre):
            if numfire < 30 * ot:
                return self.wave_pattern.SWS
            elif numfire >= 30 * ot and np.min(v) < -30 and numfire < 100 * ot:
                return self.wave_pattern.SWS
            else:
                return self.wave_pattern.EXCLUDED
        elif (0.2 < maxfre) and numfire <= ot * 2 * maxfre:
            return self.wave_pattern.AWAKE
        else:
            return self.wave_pattern.EXCLUDED


class FreqSpike:
    """Spike counting helper.

    Parameters
    ----------
    samp_freq : int
        sampling frequency of the trace (Hz)
    """
    def __init__(self, samp_freq: int) -> None:
        self.samp_freq = samp_freq

    def count_spike(self, v: np.ndarray) -> int:
        """Count spikes as (number of -20 mV crossings between consecutive samples) // 2."""
        ntraverse: int = 0
        ms: int = 1  # compare consecutive samples
        for i in range(len(v) - 1):
            if (v[i] + 20) * (v[i + ms] + 20) < 0:
                ntraverse += 1
        nspike: int = int(ntraverse // 2)
        return nspike
