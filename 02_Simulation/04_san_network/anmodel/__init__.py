# -*- coding: utf-8 -*-
"""
anmodel: simplified averaged-neuron (SAN) model code of the synapse-sleep / EXIT model
paper (single-neuron and network searches, network simulations and figures).

This package merges the parts of the original packages that were used for the paper:
  anmodel_pre2 (single-neuron SAN search: Xmodel, WaveCheck, RandomParamSearch) and
  anmodel / anmodel_Uex (network: SANVesicleNetwork, NET_SAN_STP, U-list network search),
  plus the analysis and plotting functions of the original network-analysis notebooks.

Modules
-------
params            constants of the AN model
channels          ion-channel models of the AN model (Tatsuki et al., 2016)
models            Xmodel (single neuron, odeint) and NET_SAN_STP (network wrapper)
analysis          WaveCheck firing-pattern classifier (single-neuron search)
networks          SANVesicleNetwork (64 E + 16 I SAN neurons, depressing synapses, OU noise)
metrics           spike-train metrics (CV, synchrony, bursts, rates)
search            RandomParamSearch (step 1) and SynOnlyUListSearch (step 2)
network_analysis  simulations and metrics of the representative network
plotting          figure functions (imports matplotlib; import it explicitly)
"""

import os

# One BLAS/OpenMP thread per process (the searches use one process per core).
for _var in ("OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from . import params, channels, models, analysis, networks, metrics, search, network_analysis  # noqa: E402,F401
