# -*- coding: utf-8 -*-
"""
Recurrent network of SAN neurons with depressing (vesicle-depletion) synapses.

SANVesicleNetwork
    NE excitatory + NI inhibitory SAN neurons (Leak, KvHH, Cav, KCa, NaP, Ca pump;
    identical intrinsic parameters for all neurons), AMPA synapses from E neurons
    and GABA_A synapses from I neurons, per-connection short-term depression and an
    Ornstein-Uhlenbeck (OU) noise current per neuron. Explicit Euler, dt = 0.1 ms.

    Per neuron:  v, n (KvHH), Ca, sA (AMPA gating), sG (GABA gating), eta (OU noise)
    Per synapse: R_E (NE x N) and R_I (NI x N) available resources.

    r_j = 1 / (1 + exp(-(v_j - 20) / 2))                       presynaptic activity
    dR_ij/dt = (1 - R_ij) / tau_rec - U * R_ij * r_i           depression
    drive_j = sum_i r_i * W_ij * U * R_ij                      (E and I separately)
    dsA_j/dt = 3.48 * driveE_j - sA_j / 2 ms ;  dsG_j/dt = 1.0 * driveI_j - sG_j / 10 ms
    d eta = -eta / tau_noise dt + sigma_noise * sqrt(2 dt / tau_noise) * N(0, 1)
    C dv/dt = -(SAN currents) - g_AMPA sA (v - 0) - g_GABA sG (v + 70) + eta

    Connectivity: Bernoulli(p) per ordered pair (no self connections by default);
    each weight is 1 / (number of inputs of the same type of the postsynaptic neuron).

Release probability (U)
    The network keeps separate U_E (excitatory synapses) and U_I (inhibitory synapses).
    set_U(U) sets U_E = U_I = U ("common U"); this is how the network search that
    produced the representative network and the published U sweep were run.
    set_U_E / set_U_I / set_U_pair change them separately (U_E sweep with U_I fixed).
    With U_E == U_I the update is bit-identical to the original common-U code.
"""

from typing import Dict, Tuple

import numpy as np

from . import channels
from . import params


def rate_proxy(v: float) -> float:
    """Presynaptic activity proxy (same sigmoid as the receptor f(V) of the AN model)."""
    return 1.0 / (1.0 + np.exp(-(v - 20.0) / 2.0))


class SANVesicleNetwork:
    """SAN network with depressing synapses and OU noise (see module docstring).

    Parameters
    ----------
    NE, NI : numbers of excitatory and inhibitory neurons
    seed : seed of the network generator. It draws the connectivity in __init__ and
        then the OU noise at every step, so successive simulations of the same object
        use successive noise segments.
    p_ee, p_ei, p_ie, p_ii : connection probabilities (pre -> post)
    allow_self : allow self connections
    """

    def __init__(self, NE: int = 16, NI: int = 4, seed: int = 0,
                 p_ee: float = 0.2, p_ei: float = 0.2, p_ie: float = 0.3, p_ii: float = 0.3,
                 allow_self: bool = False) -> None:
        self.NE = int(NE)
        self.NI = int(NI)
        self.N = self.NE + self.NI

        self.E_idx = np.arange(self.NE, dtype=int)
        self.I_idx = np.arange(self.NE, self.N, dtype=int)

        self.rng = np.random.default_rng(seed)
        self.const = params.Constants()

        # SAN intrinsic channels
        self.leak = channels.Leak()
        self.kvhh = channels.KvHH()
        self.cav = channels.Cav()
        self.kca = channels.KCa()
        self.nap = channels.NaP()
        self.set_intrinsic_params(params.TypicalParam().san_sws_ampagaba)

        # synapses, depression and noise (defaults; overwritten by set_network_params)
        self.g_ampar = 0.04
        self.g_gabar = 0.12
        self.tau_rec_e = 800.0
        self.tau_rec_i = 400.0
        self.tau_noise = 5.0
        self.sigma_noise = 0.03
        self.I_app = np.zeros(self.N, dtype=float)

        # connectivity (rows: presynaptic neurons, columns: postsynaptic neurons)
        self.W_E = self._make_W_E(p_ee, p_ei, allow_self)
        self.W_I = self._make_W_I(p_ie, p_ii, allow_self)

        # synaptic resources
        self.R_E = np.ones((self.NE, self.N), dtype=float)
        self.R_I = np.ones((self.NI, self.N), dtype=float)

        # release probabilities
        self.U_E = 0.1
        self.U_I = 0.1

        self.reset_state()

    # ------------------------------------------------------------------
    # release probability
    # ------------------------------------------------------------------
    def set_U(self, U: float) -> None:
        """Common release probability: U_E = U_I = U."""
        self.U_E = float(U)
        self.U_I = float(U)

    def set_U_E(self, U_E: float) -> None:
        """Release probability of excitatory synapses only."""
        self.U_E = float(U_E)

    def set_U_I(self, U_I: float) -> None:
        """Release probability of inhibitory synapses only."""
        self.U_I = float(U_I)

    def set_U_pair(self, U_E: float, U_I: float) -> None:
        """Set U_E and U_I."""
        self.set_U_E(U_E)
        self.set_U_I(U_I)

    # ------------------------------------------------------------------
    # connectivity
    # ------------------------------------------------------------------
    def _make_W_E(self, p_ee: float, p_ei: float, allow_self: bool) -> np.ndarray:
        """E -> all weights, shape (NE, N), normalised by the E in-degree."""
        W = np.zeros((self.NE, self.N), dtype=float)
        for j in range(self.NE):
            mask_ee = self.rng.random(self.NE) < p_ee
            if not allow_self:
                mask_ee[j] = False
            W[j, self.E_idx] = mask_ee.astype(float)

            mask_ei = self.rng.random(self.NI) < p_ei
            W[j, self.I_idx] = mask_ei.astype(float)

        indeg = W.sum(axis=0)
        indeg[indeg < 1.0] = 1.0
        W = W / indeg
        return W

    def _make_W_I(self, p_ie: float, p_ii: float, allow_self: bool) -> np.ndarray:
        """I -> all weights, shape (NI, N), normalised by the I in-degree."""
        W = np.zeros((self.NI, self.N), dtype=float)
        for k in range(self.NI):
            mask_ie = self.rng.random(self.NE) < p_ie
            W[k, self.E_idx] = mask_ie.astype(float)

            mask_ii = self.rng.random(self.NI) < p_ii
            if not allow_self:
                mask_ii[k] = False
            W[k, self.I_idx] = mask_ii.astype(float)

        indeg = W.sum(axis=0)
        indeg[indeg < 1.0] = 1.0
        W = W / indeg
        return W

    # ------------------------------------------------------------------
    # parameters and state
    # ------------------------------------------------------------------
    def set_intrinsic_params(self, p: Dict) -> None:
        """Set the SAN intrinsic parameters (g_leak, g_kvhh, g_cav, g_kca, g_nap, t_ca)."""
        self.leak.set_g(p["g_leak"])
        self.kvhh.set_g(p["g_kvhh"])
        self.cav.set_g(p["g_cav"])
        self.kca.set_g(p["g_kca"])
        self.nap.set_g(p["g_nap"])
        self.tau_ca = float(p["t_ca"])

    def set_network_params(self, p: Dict) -> None:
        """Set any of g_ampar, g_gabar, tau_rec_e, tau_rec_i, tau_noise, sigma_noise,
        I_app, U (common), U_E, U_I that are present in `p`."""
        for key in ("g_ampar", "g_gabar", "tau_rec_e", "tau_rec_i", "tau_noise", "sigma_noise"):
            if key in p:
                setattr(self, key, float(p[key]))
        if "U" in p:
            self.set_U(p["U"])
        if "U_E" in p:
            self.set_U_E(p["U_E"])
        if "U_I" in p:
            self.set_U_I(p["U_I"])
        if "I_app" in p:
            arr = np.asarray(p["I_app"], dtype=float)
            if arr.shape == ():
                self.I_app[:] = float(arr)
            else:
                assert arr.shape == (self.N,)
                self.I_app = arr.copy()

    def reset_state(self) -> None:
        """Reset all neurons to the SAN initial state and all resources to 1."""
        v0, n0, ca0 = self.const.san_ini
        self.v = np.full(self.N, v0, dtype=float)
        self.n = np.full(self.N, n0, dtype=float)
        self.ca = np.full(self.N, ca0, dtype=float)
        self.sA = np.zeros(self.N, dtype=float)
        self.sG = np.zeros(self.N, dtype=float)
        self.eta = np.zeros(self.N, dtype=float)
        self.R_E[:] = 1.0
        self.R_I[:] = 1.0

    # ------------------------------------------------------------------
    # integration
    # ------------------------------------------------------------------
    def step(self, t_ms: float, dt_ms: float) -> None:
        """One explicit Euler step of length dt_ms."""
        U_E = float(self.U_E)
        U_I = float(self.U_I)

        rE = np.array([rate_proxy(self.v[j]) for j in self.E_idx], dtype=float)
        rI = np.array([rate_proxy(self.v[j]) for j in self.I_idx], dtype=float)

        # short-term depression of the synaptic resources
        self.R_E += dt_ms * ((1.0 - self.R_E) / self.tau_rec_e - (U_E * self.R_E) * rE[:, None])
        self.R_I += dt_ms * ((1.0 - self.R_I) / self.tau_rec_i - (U_I * self.R_I) * rI[:, None])
        np.clip(self.R_E, 0.0, 1.0, out=self.R_E)
        np.clip(self.R_I, 0.0, 1.0, out=self.R_I)

        # postsynaptic drives
        driveE = rE @ (self.W_E * (U_E * self.R_E))
        driveI = rI @ (self.W_I * (U_I * self.R_I))

        # receptor gating
        dsA = self.const.s_a_ampar * driveE - self.sA / self.const.s_tau_ampar
        dsG = self.const.s_a_gabar * driveI - self.sG / self.const.s_tau_gabar
        self.sA += dt_ms * dsA
        self.sG += dt_ms * dsG
        self.sA[self.sA < 0.0] = 0.0
        self.sG[self.sG < 0.0] = 0.0

        # OU noise (one standard normal per neuron and step)
        if self.sigma_noise > 0.0:
            self.eta += (
                dt_ms * (-self.eta / self.tau_noise)
                + self.sigma_noise * np.sqrt(2.0 * dt_ms / self.tau_noise)
                * self.rng.standard_normal(self.N)
            )

        cm = self.const.cm
        area = self.const.area
        a_ca = self.const.a_ca

        for i in range(self.N):
            v = float(self.v[i])
            n = float(self.n[i])
            ca = float(self.ca[i])

            i_leak = self.leak.i(v)
            i_kvhh = self.kvhh.i(v, n=n)
            i_cav = self.cav.i(v)
            i_kca = self.kca.i(v, ca=ca)
            i_nap = self.nap.i(v)

            i_ampa = self.g_ampar * self.sA[i] * (v - self.const.vAMPAR)
            i_gaba = self.g_gabar * self.sG[i] * (v - self.const.vGABAR)

            dvdt = (
                (-10.0 * area * (i_leak + i_kvhh + i_cav + i_kca + i_nap))
                - (i_ampa + i_gaba)
                + self.I_app[i]
                + self.eta[i]
            ) / (10.0 * cm * area)

            dndt = self.kvhh.dndt(v=v, n=n)
            dCadt = -a_ca * (10.0 * area * i_cav) - ca / self.tau_ca

            self.v[i] = v + dt_ms * dvdt
            self.n[i] = n + dt_ms * dndt
            self.ca[i] = ca + dt_ms * dCadt

    def run_fixed_step(self, T_ms: float = 20000.0, dt_ms: float = 0.1,
                       record_every: int = 10, reset: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate T_ms; record v of all neurons after every `record_every` steps.

        Returns (t_ms, v_mat) with t_ms[k] = (k * record_every + 1) * dt_ms and
        v_mat of shape (n_records, N).
        """
        if reset:
            self.reset_state()

        nstep = int(np.round(T_ms / dt_ms))
        t_rec = []
        v_rec = []
        for k in range(nstep):
            t = (k + 1) * dt_ms
            self.step(t_ms=t, dt_ms=dt_ms)
            if (k % record_every) == 0:
                t_rec.append(t)
                v_rec.append(self.v.copy())

        return np.asarray(t_rec, dtype=float), np.vstack(v_rec)
