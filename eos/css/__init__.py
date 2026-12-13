"""
CSS: a constant-speed-of-sound phase, P = cs2 (eps - eps_star), T = 0.

The agnostic quark-matter EoS: three numbers -- mu0 (mu_B at P = 0, so E/A of
self-bound matter), eps_star (the energy density there) and cs2 -- and a
closed form for everything. Binding and stiffness are independent dials, so
the same family describes absolutely stable strange matter (mu0 < 930.4 MeV,
a bare quark star) and a phase that is not (mu0 >= 930.4 MeV, a hybrid core
reached through a Maxwell construction against a hadronic EoS).

See `css.md` for the equations.

References: J. L. Zdunik, A&A 359, 311 (2000); M. G. Alford, S. Han and
M. Prakash, PRD 88, 083013 (2013).
"""
from eos.css.parameters import Parameters
from eos.css.species import SpeciesFlags
from eos.css.thermodynamics import (
    Thermo, pressure, baryon_density, energy_density, sound_speed_squared,
    mu_from_nB, thermo_from_mu,
)
from eos.css.api import (
    CSSPoint, MODE_FRACTIONS, PointResult, RESPONSE_FREEZES, TableResult,
    eos_point, eos_response, eos_table, solve, zero_pressure_point,
)

__all__ = [
    "Parameters", "SpeciesFlags", "Thermo", "pressure", "baryon_density",
    "energy_density", "sound_speed_squared", "mu_from_nB", "thermo_from_mu",
    "CSSPoint", "MODE_FRACTIONS", "PointResult", "RESPONSE_FREEZES",
    "TableResult", "eos_point", "eos_response", "eos_table", "solve",
    "zero_pressure_point",
]
