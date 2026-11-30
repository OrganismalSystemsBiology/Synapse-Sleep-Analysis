# -*- coding: utf-8 -*-
"""
Model classes used by the SAN parameter searches.

Xmodel
    Single averaged neuron built from an arbitrary subset of the AN-model channels
    (Tatsuki et al., 2016; Yoshida et al., 2018). With SAN_CHANNEL_BOOL it is the
    simplified averaged-neuron (SAN) model: leak, HH-type delayed-rectifier K (KvHH),
    voltage-gated Ca (Cav), Ca-dependent K (KCa), persistent Na (NaP) and a Ca pump,
    i.e. three ODEs (v, n_kvhh, Ca), integrated with scipy.integrate.odeint.
    Code identical to the published AN-model library (models.ANmodel + models.Xmodel)
    restricted to the methods used by the single-neuron search.

NET_SAN_STP
    Wrapper around networks.SANVesicleNetwork used by the network search: it draws
    random synaptic/noise parameters and runs one fixed-step simulation.
"""

import itertools
from typing import Dict, Iterator, List

import numpy as np
from scipy.integrate import odeint

from . import channels
from . import networks
from . import params


# Channel set of the SAN model, in the order
# [leak, nav, kvhh, kva, kvsi, cav, kca, nap, kir, ampar, nmdar, gabar, ca pump]
SAN_CHANNEL_BOOL = [1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1]


class Xmodel:
    """Single-neuron X model (arbitrary subset of AN-model channels).

    Parameters
    ----------
    channel_bool : list of 0/1
        channels included in the model, in the order
        [leak, nav, kvhh, kva, kvsi, cav, kca, nap, kir, ampar, nmdar, gabar, ca pump].
        SAN_CHANNEL_BOOL gives the SAN model.

    Notes
    -----
    Random parameters are drawn with the legacy global NumPy generator
    (np.random.rand), exactly as in the original search; seed it with np.random.seed.
    """
    def __init__(self, channel_bool: List) -> None:
        self.params = params.Constants()
        self.leak = channels.Leak()
        self.nav = channels.NavHH()
        self.kvhh = channels.KvHH()
        self.kva = channels.KvA()
        self.kvsi = channels.KvSI()
        self.cav = channels.Cav()
        self.nap = channels.NaP()
        self.kca = channels.KCa()
        self.kir = channels.KIR()
        self.ampar = channels.AMPAR()
        self.nmdar = channels.NMDAR()
        self.gabar = channels.GABAR()

        channel_name: List[str] = ['leak', 'nav', 'kvhh', 'kva', 'kvsi',
                                   'cav', 'nap', 'kca', 'kir',
                                   'ampar', 'nmdar', 'gabar', 'ca']
        channel_object: List = [self.leak, self.nav, self.kvhh, self.kva, self.kvsi,
                                self.cav, self.nap, self.kca, self.kir,
                                self.ampar, self.nmdar, self.gabar]
        self.channel_bool: Dict = dict(zip(channel_name, channel_bool))
        self.channel: Dict = dict(zip(channel_name[:-1], channel_object))

        self.ini: List = self.params.an_ini
        self.ode_list: List[str] = ['v', 'h_nav', 'n_kvhh', 'h_kva', 'm_kvsi',
                                    's_ampar', 'x_nmdar', 's_nmdar', 's_gabar', 'ca']
        for i, ode in enumerate(self.ode_list[1:-1]):
            if not self.channel_bool[ode[2:]]:
                self.ini[i + 1] = None
                self.ode_list[i + 1] = None
        if (not self.channel_bool['cav'] and not self.channel_bool['nmdar']
                and not self.channel_bool['ca']):
            self.ini[9] = None  # Ca
            self.ode_list[9] = None
        self.ini = [x for x in self.ini if x is not None]
        self.ode_list = [x for x in self.ode_list if x is not None]

    def gen_params(self) -> Dict:
        """Draw random parameters (log-uniform).

        channels: 10^-2 .. 10^2 mS/cm2; receptors: 10^-3 .. 10 ; Ca time constant
        t_ca: 10 .. 1000 ms. Returned as a dict in the channel order of `channel_bool`.
        """
        param_dict: Dict = {}

        gX_name: List[str] = ['g_leak', 'g_nav', 'g_kvhh', 'g_kva', 'g_kvsi',
                              'g_cav', 'g_kca', 'g_nap', 'g_kir']
        gX_name = list(itertools.compress(gX_name, list(self.channel_bool.values())[:9]))
        gX_log: np.ndarray = 4 * np.random.rand(len(gX_name)) - 2  # from -2 to 2
        gX: np.ndarray = (10 * np.ones(len(gX_name))) ** gX_log  # 0.01 ~ 100
        gX_itr: Iterator = zip(gX_name, gX)

        gR_name: List[str] = ['g_ampar', 'g_nmdar', 'g_gabar']
        gR_name = list(itertools.compress(gR_name, list(self.channel_bool.values())[9:12]))
        gR_log: np.ndarray = 4 * np.random.rand(len(gR_name)) - 3  # from -3 to 1
        gR: np.ndarray = (10 * np.ones(len(gR_name))) ** gR_log  # 0.001 ~ 10
        gR_itr: Iterator = zip(gR_name, gR)

        param_dict.update(gX_itr)
        param_dict.update(gR_itr)

        if self.channel_bool['ca']:
            tCa_log = 2 * np.random.rand(1) + 1  # from 1 to 3
            tCa = 10 ** tCa_log    # 10 ~ 1000 ms
            param_dict.update({'t_ca': tCa})

        return param_dict

    def set_params(self, params: Dict) -> None:
        """Set channel conductances (all keys but the last) and t_ca (last key)."""
        for channel_param in list(params.keys())[:-1]:
            channel_name: str = channel_param[2:]
            if self.channel_bool[channel_name]:
                self.channel[channel_name].set_g(params[channel_param])
            else:
                raise AttributeError('Model does not match parameter sets')

        if 't_ca' == list(params.keys())[-1]:
            self.tau_ca = params['t_ca']
        else:
            self.tau_ca = float('inf')

    def set_rand_params(self) -> Dict:
        """Draw random parameters, set them and return them."""
        new_params: Dict = self.gen_params()
        self.set_params(new_params)
        return new_params

    def dvdt(self, args: Dict) -> float:
        """dv/dt from the currents of the included channels and receptors."""
        i_leak = self.leak.i(args['v']) if self.channel_bool['leak'] else 0.
        i_nav = self.nav.i(args['v'], h=args['h_nav']) if self.channel_bool['nav'] else 0.
        i_kvhh = self.kvhh.i(args['v'], n=args['n_kvhh']) if self.channel_bool['kvhh'] else 0.
        i_kva = self.kva.i(args['v'], h=args['h_kva']) if self.channel_bool['kva'] else 0.
        i_kvsi = self.kvsi.i(args['v'], m=args['m_kvsi']) if self.channel_bool['kvsi'] else 0.
        i_cav = self.cav.i(args['v']) if self.channel_bool['cav'] else 0.
        i_kca = self.kca.i(args['v'], ca=args['ca']) if self.channel_bool['kca'] else 0.
        i_nap = self.nap.i(args['v']) if self.channel_bool['nap'] else 0.
        i_kir = self.kir.i(args['v']) if self.channel_bool['kir'] else 0.
        i_ampar = self.ampar.i(args['v'], s=args['s_ampar']) if self.channel_bool['ampar'] else 0.
        i_nmdar = self.nmdar.i(args['v'], s=args['s_nmdar']) if self.channel_bool['nmdar'] else 0.
        i_gabar = self.gabar.i(args['v'], s=args['s_gabar']) if self.channel_bool['gabar'] else 0.

        return ((-10.0 * self.params.area
                * (i_leak
                   + i_nav
                   + i_kvhh
                   + i_kva
                   + i_kvsi
                   + i_cav
                   + i_kca
                   + i_nap
                   + i_kir)
                - (i_ampar
                   + i_nmdar
                   + i_gabar))
                / (10.0 * self.params.cm * self.params.area))

    def dCadt(self, args: Dict) -> float:
        """dCa/dt from the Cav current, the NMDA current and the Ca pump."""
        i_cav = self.cav.i(args['v']) if self.channel_bool['cav'] else 0.
        i_nmdar = self.nmdar.i(args['v'], s=args['s_nmdar']) if self.channel_bool['nmdar'] else 0

        ca: float = args['ca']
        a_ca: float = self.params.a_ca
        area: float = self.params.area
        tau_ca: float = self.tau_ca
        dCadt: float = -a_ca * (10.0 * area * i_cav) - a_ca * i_nmdar - ca / tau_ca
        return dCadt

    def diff_op(self, args: List, time: float) -> List:
        """Right-hand side of the ODE system for scipy.integrate.odeint."""
        ode_args: Dict = dict(zip(self.ode_list, args))
        dvdt: float = self.dvdt(args=ode_args)
        ode: List[float] = [dvdt]

        if self.channel_bool['nav']:
            ode.append(self.nav.dhdt(v=ode_args['v'], h=ode_args['h_nav']))
        if self.channel_bool['kvhh']:
            ode.append(self.kvhh.dndt(v=ode_args['v'], n=ode_args['n_kvhh']))
        if self.channel_bool['kva']:
            ode.append(self.kva.dhdt(v=ode_args['v'], h=ode_args['h_kva']))
        if self.channel_bool['kvsi']:
            ode.append(self.kvsi.dmdt(v=ode_args['v'], m=ode_args['m_kvsi']))
        if self.channel_bool['ampar']:
            ode.append(self.ampar.dsdt(v=ode_args['v'], s=ode_args['s_ampar']))
        if self.channel_bool['nmdar']:
            ode.append(self.nmdar.dxdt(v=ode_args['v'], x=ode_args['x_nmdar']))
            ode.append(self.nmdar.dsdt(v=ode_args['v'], s=ode_args['s_nmdar'],
                                       x=ode_args['x_nmdar']))
        if self.channel_bool['gabar']:
            ode.append(self.gabar.dsdt(v=ode_args['v'], s=ode_args['s_gabar']))
        if self.channel_bool['cav'] or self.channel_bool['nmdar'] or self.channel_bool['ca']:
            ca_args: Dict = {
                'v': ode_args.get('v', None),
                's_nmdar': ode_args.get('s_nmdar', None),
                'ca': ode_args.get('ca', None),
            }
            ode.append(self.dCadt(ca_args))

        return ode

    def run_odeint(self, samp_freq: int = 1000, samp_len: int = 10):
        """Integrate the model for samp_len seconds and sample at samp_freq Hz.

        Returns (s, info): s has shape (samp_freq * samp_len, number of ODEs), column 0
        is the membrane potential (mV); info is the odeint full_output dictionary.
        """
        solvetime: np.ndarray = np.linspace(1, 1000 * samp_len, samp_freq * samp_len)
        s, info = odeint(self.diff_op, self.ini, solvetime,
                         atol=1.0e-5, rtol=1.0e-5, full_output=True)
        return s, info


class NET_SAN_STP:
    """SAN network wrapper used by the network (synaptic-parameter) search.

    The connectivity is drawn once from `net_seed`; the synaptic parameters are drawn
    from a separate generator default_rng(net_seed + 12345).

    Parameters
    ----------
    NE, NI : numbers of excitatory and inhibitory neurons
    net_seed : seed of the network generator (connectivity and OU noise)
    p_ee, p_ei, p_ie, p_ii : connection probabilities (pre -> post)
    dt_ms : Euler time step (ms)
    """

    INTRINSIC_KEYS = ("g_leak", "g_kvhh", "g_cav", "g_kca", "g_nap", "t_ca")

    def __init__(self, NE: int = 16, NI: int = 4, net_seed: int = 0,
                 p_ee: float = 0.2, p_ei: float = 0.2, p_ie: float = 0.3, p_ii: float = 0.3,
                 dt_ms: float = 0.1) -> None:
        self.NE = int(NE)
        self.NI = int(NI)
        self.dt_ms = float(dt_ms)
        self.net = networks.SANVesicleNetwork(
            NE=self.NE, NI=self.NI, seed=int(net_seed),
            p_ee=p_ee, p_ei=p_ei, p_ie=p_ie, p_ii=p_ii,
        )
        self.rng = np.random.default_rng(int(net_seed) + 12345)

    def gen_syn_params(self) -> Dict:
        """Draw synaptic and noise parameters.

        g_ampar, g_gabar: 10^U(-2, 2); tau_rec_e = 800 ms and tau_rec_i = 400 ms (fixed);
        tau_noise: U(3, 10) ms; sigma_noise: U(0, 0.05). U is not drawn (set per U value).
        """
        def logu(a, b):
            return 10.0 ** float(self.rng.uniform(a, b))

        p = {}
        p["g_ampar"] = logu(-2.0, 2.0)
        p["g_gabar"] = logu(-2.0, 2.0)
        p["tau_rec_e"] = 800
        p["tau_rec_i"] = 400
        p["tau_noise"] = float(self.rng.uniform(3.0, 10.0))
        p["sigma_noise"] = float(self.rng.uniform(0.0, 0.05))
        return p

    def set_intrinsic_fixed(self, intrinsic: Dict) -> None:
        """Set the SAN intrinsic parameters of every neuron."""
        intr = {k: float(intrinsic[k]) for k in self.INTRINSIC_KEYS}
        self.net.set_intrinsic_params(intr)

    def set_syn_params(self, syn: Dict) -> None:
        """Set synaptic/STP/noise parameters."""
        self.net.set_network_params(syn)

    def set_U(self, U: float) -> None:
        """Common release probability U for excitatory and inhibitory synapses."""
        self.net.set_U(float(U))

    def set_U_pair(self, U_E: float, U_I: float) -> None:
        """Separate release probabilities for excitatory (U_E) and inhibitory (U_I) synapses."""
        self.net.set_U_pair(U_E, U_I)

    def run_odeint(self, samp_freq: int = 1000, samp_len: float = 20000, dt_ms: float = None):
        """Run one simulation from the reset state.

        samp_freq : recording frequency (Hz); 1000 -> every 1 ms
        samp_len  : duration, in ms if > 200, otherwise in s
        Returns (v_mat, info) with v_mat of shape (n_records, N) and
        info = {"message", "t_ms", "dt_ms", "record_every"}.
        """
        dt = float(self.dt_ms if dt_ms is None else dt_ms)
        if samp_len > 200:
            T_ms = float(samp_len)
        else:
            T_ms = float(samp_len) * 1000.0

        record_dt_ms = 1000.0 / float(samp_freq)
        record_every = int(np.round(record_dt_ms / dt))
        record_every = max(1, record_every)

        t_ms, v_mat = self.net.run_fixed_step(
            T_ms=T_ms, dt_ms=dt, record_every=record_every, reset=True
        )
        info = {
            "message": "OK",
            "t_ms": t_ms,
            "dt_ms": dt,
            "record_every": record_every,
        }
        return v_mat, info
