# -*- coding: utf-8 -*-
"""
Constants and typical parameter sets of the averaged-neuron (AN) model.

The constants are identical to those of the published AN model (Tatsuki et al., 2016;
Yoshida et al., 2018). Only the parts used by this package are kept.
"""

__author__ = 'Fumiya Tatsuki, Kensuke Yoshida, Tetsuya Yamada, \
              Takahiro Katsumata, Shoi Shi, Hiroki R. Ueda'
__status__ = 'Published'
__version__ = '1.0.0'
__date__ = '15 May 2020'


class Constants:
    """Constant values of the AN model (Tatsuki et al., 2016; Yoshida et al., 2018;
    Compte et al., 2003).

    Attributes
    ----------
    cm : membrane capacitance (uF/cm2)
    area : area of the neuron (mm2)
    a_ca : coefficient of the calcium influx
    kd_ca : dissociation constant of the Ca-dependent K channel
    tau_a : time constant of KvA inactivation
    s_a_ampar, s_tau_ampar : AMPA receptor gating constants
    s_a_nmdar, s_tau_nmdar, x_a_nmdar, x_tau_nmdar : NMDA receptor gating constants
    s_a_gabar, s_tau_gabar : GABA receptor gating constants
    vL, vNaL, vNa, vK, vCa, vAMPAR, vNMDAR, vGABAR : reversal potentials (mV)
    an_ini : initial values of the 10 state variables of the full AN model
        (v, h_nav, n_kvhh, h_kva, m_kvsi, s_ampar, x_nmdar, s_nmdar, s_gabar, Ca)
    san_ini : initial values of the SAN model (v, n_kvhh, Ca)
    """
    def __init__(self) -> None:
        self.cm = 1.0
        self.area = 0.02

        self.a_ca = 0.5
        self.kd_ca = 30.0
        self.tau_a = 15.0
        self.s_a_ampar = 3.48
        self.s_tau_ampar = 2.0
        self.s_a_nmdar = 0.5
        self.s_tau_nmdar = 100.0
        self.x_a_nmdar = 3.48
        self.x_tau_nmdar = 2.0
        self.s_a_gabar = 1.0
        self.s_tau_gabar = 10.0

        self.vL = -60.95
        self.vNaL = 0.
        self.vNa = 55.0
        self.vK = -100.0
        self.vCa = 120.0
        self.vAMPAR = 0.
        self.vNMDAR = 0.
        self.vGABAR = -70.0
        self.an_ini = [
            -45.,   # 0 : v
            0.045,  # 1 : h_nav
            0.54,   # 2 : n_kvhh
            0.045,  # 3 : h_kva
            0.34,   # 4 : m_kvsi
            0.01,   # 5 : s_ampar
            0.01,   # 6 : x_nmdar
            0.01,   # 7 : s_nmdar
            0.01,   # 8 : s_gabar
            1.,     # 9 : Ca
            ]
        self.san_ini = [
            -45.,   # 0 : v
            0.54,   # 1 : n_kvhh
            1.,     # 2 : Ca
        ]


class TypicalParam:
    """Typical SAN parameter set (Yoshida et al., 2018, Fig. 1L, plus AMPA/GABA
    conductances). SANVesicleNetwork uses it only as the initial intrinsic parameter
    set; it is overwritten by the searched parameters before any simulation."""
    def __init__(self) -> None:
        self.san_sws_ampagaba = {
            'g_leak': 0.016307,
            'g_kvhh': 19.20436,
            'g_cav': 0.1624,
            'g_kca': 0.7506,
            'g_nap': 0.63314,
            'g_ampar': 0.513425,
            'g_gabar': 0.00252916,
            't_ca': 739.09,
        }
