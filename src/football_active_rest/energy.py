"""Phase 3: energy cost of a movement (metabolic power, di Prampero; form of Osgnach et al. 2010).

NOTE (the idea): accelerating on flat ground is equivalent to running uphill at slope ES = a / g. The cost per metre is a
polynomial in ES, corrected by the equivalent mass EM = sqrt(ES² + 1) and by the terrain (K_T = 1.29, grass).

LIMITS: the model was only tested up to |ES| = 0.45 (about 4.5 m/s²): beyond that ES is clipped. Walking uses the same
polynomial (the 2018 walking/running split could not be confirmed in the source); the sensitivity halves the cost below
the rest-speed limit.
"""
from __future__ import annotations

import numpy as np

from football_active_rest.config import EC_COEF, ES_LIMIT, GRAVITY_MS2, REST_SPEED_KMH, SIM_DT_S, TERRAIN_KT


# WHAT IT DOES: energy cost per metre (J/kg/m) at equivalent slope `es` (already inside the domain).
def energy_cost_per_metre(es, kt: float = TERRAIN_KT):
    es = np.asarray(es, float)
    return (np.polyval(EC_COEF, es) * np.sqrt(es**2 + 1.0) * kt)[()]


# WHAT IT DOES: instantaneous metabolic power (W/kg) at a speed (m/s) and tangential acceleration (m/s², negative when braking).
# NOTE: standalone function, a candidate for contribution to other packages. ES = a / g is clipped to [-es_limit, es_limit].
# INPUT -> OUTPUT: speed and acceleration, scalars or arrays with broadcasting -> W/kg.
def metabolic_power(speed, acceleration, kt: float = TERRAIN_KT, es_limit: float = ES_LIMIT):
    es = np.clip(np.asarray(acceleration, float) / GRAVITY_MS2, -es_limit, es_limit)
    return (energy_cost_per_metre(es, kt) * np.asarray(speed, float))[()]


# WHAT IT DOES: energy (J/kg) of paths given by speed in equally spaced samples (the last axis is time).
# HOW: per step, mean speed and acceleration = difference / dt. The SAME calculation serves the simulated and the factual path:
#   if they are equal, the energy difference is zero.
# OUTPUT: (total energy, share of steps at rest speed (<= 6 km/h), number of steps with clipped ES).
def path_energy(speeds, dt: float = SIM_DT_S, walk_kmh: float = REST_SPEED_KMH):
    s = np.asarray(speeds, float)
    mean = 0.5 * (s[..., 1:] + s[..., :-1])
    acc = (s[..., 1:] - s[..., :-1]) / dt
    step = metabolic_power(mean, acc) * dt
    walking = np.round(mean * 3.6, 6) <= walk_kmh
    clipped = np.abs(acc) / GRAVITY_MS2 > ES_LIMIT
    return step.sum(axis=-1), np.where(walking, step, 0.0).sum(axis=-1), clipped.sum(axis=-1)
