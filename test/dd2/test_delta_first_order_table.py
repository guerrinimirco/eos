"""A first-order Delta onset, from the solved branch to a star.

With x_sigmaDelta = 1.2 and x_omegaDelta = 1.0 on DD2 the Delta quartet sets
in first order just above saturation: the solved beta-equilibrium branch loops,
and `build_core_table` delivers it through the Maxwell construction
(`general.state.stable_branch`). Pinned: the delivered table is ordered and
carries one plateau whose two states share mu_B, and the TOV solver integrates
it, density jump included, to a sequence with a maximum.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags, from_delta_potential
from eos.dd2.table import build_core_table

from dd2_tov_sequence import mass_radius

FLAGS = SpeciesFlags(deltas=True)
LOOP = from_delta_potential(x_Delta_sigma=1.2, x_Delta_omega=1.0,
                            x_Delta_rho=1.0, base=Parameters.default())


def test_the_loop_is_delivered_as_one_maxwell_plateau():
    table = build_core_table(LOOP, FLAGS)
    dP = np.diff(table.P)
    assert (np.diff(table.nB) > 0).all() and (dP >= 0).all()
    plateau = np.flatnonzero(dP == 0.0)
    assert len(plateau) == 1
    f = plateau[0]
    mu = (table.P + table.epsilon) / table.nB
    # equal to the linear interpolation between solved rows of the 150-point
    # grid the coexistence point is placed by: ~2e-6 here
    assert mu[f + 1] == pytest.approx(mu[f], rel=1e-5)
    assert 0.1 < table.nB[f] < table.nB[f + 1] < 0.4


def test_a_star_is_integrated_through_it():
    r = mass_radius(LOOP, FLAGS)
    assert np.isfinite(r["M_max"]) and r["M_max"] > 1.0
    assert np.isfinite(r["R_1p4"])
