"""The CSS core table a structure solver integrates, on the model's own scale.

A generic density sweep on a fixed n_B window cannot serve CSS: the surface sits
at n0 = eps_star/mu0, anywhere from below saturation to several times it, and
the maximum-mass star of a soft set (cs2 = 0.2) is centred at ~6 eps_star, i.e.
at n_B ~ 5 n0 -- past any fixed upper edge for a high eps_star. So the table is
laid out in the variable the closed form is linear in: log-uniform pressure from
just above the surface (P = 1e-5 eps_star) to eps = EPS_MAX_RATIO eps_star.
"""
import numpy as np

from eos.css.species import SpeciesFlags
from eos.general.state import EOSTable_for_TOV

#: The table reaches eps = EPS_MAX_RATIO * eps_star: past the TOV maximum of every
#: cs2 in (0, 1] (at cs2 = 0.2 it is at ~6.0 eps_star; at cs2 = 1 at ~3.1).
EPS_MAX_RATIO = 20.0


def build_core_table(par, flags=None, n_lo=None, n_hi=None, n_points=200):
    """`EOSTable_for_TOV` from P = 1e-5 eps_star to eps = 20 eps_star.

    `n_lo` and `n_hi` are accepted for the shared builder signature and ignored:
    the window is the model's own, set by eps_star, never by a fixed density.
    """
    SpeciesFlags() if flags is None else flags
    P_max = par.cs2 * (EPS_MAX_RATIO - 1.0) * par.eps_star
    P = np.geomspace(1e-5 * par.eps_star, P_max, n_points)
    eps = par.eps_star + P / par.cs2
    mu = par.mu0 * (1.0 + P / par.B) ** (par.cs2 / (1.0 + par.cs2))
    return EOSTable_for_TOV(P=P, epsilon=eps, nB=(eps + P) / mu)
