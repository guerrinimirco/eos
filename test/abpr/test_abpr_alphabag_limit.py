"""ABPR is the T = 0 analytic limit of the CFL phase of eos.alphabag.

The two are driven as a matched pair, and the parameters map exactly through
alpha_s = pi/2 (1 - a4). They are NOT the same expression: eos.alphabag
carries m_s exactly through the Fermi integrals, this model expands it to
O(m_s^2). The whole difference between them is therefore the next term of that
expansion, and that is what is measured here. A disagreement larger than it
would mean one of the two is wrong.
"""
from math import log, pi

import pytest

from eos.general.physics_constants import hc3
from eos.alphabag.parameters import Parameters as AlphaBagParameters
from eos.alphabag.solver import solve_cfl as alphabag_solve_cfl
from eos.alphabag.species import SpeciesFlags as AlphaBagFlags
from eos.alphabag.thermodynamics import cfl_thermo_from_mu
from eos.abpr import Parameters, energy_density, mu_from_nB, pressure, solve_cfl

#: ABPR is the T = 0 limit, where no thermal sector contributes at all; the
#: comparison is bare on both sides.
BARE = AlphaBagFlags()

PAR = Parameters.default()
MATCHED = AlphaBagParameters(name="matched", m_u=0.0, m_d=0.0, m_s=PAR.m_s,
                             alpha=PAR.alpha, B4=PAR.B4)


def missing_term(mu, par):
    """The O(m_s^4) term of the massive Fermi gas that ABPR does not carry."""
    return -par.m_s**4 / (8.0 * pi**2 * hc3) * (
        9.0 / 4.0 + 3.0 * log(2.0 * mu / par.m_s))


def test_the_parameters_map_exactly():
    assert MATCHED.alpha == pytest.approx(pi / 2.0 * (1.0 - PAR.a4))
    assert PAR.a4 == pytest.approx(1.0 - 2.0 * MATCHED.alpha / pi)
    assert MATCHED.B == PAR.B


@pytest.mark.parametrize("mu", [350.0, 400.0, 450.0, 500.0, 600.0, 700.0,
                                800.0])
def test_the_pressure_gap_is_the_ms4_term(mu):
    """At equal potentials the difference is the analytic term, to 1%.

    The residual after it is O(m_s^6/mu^2), so the ratio approaches one from
    below: 0.9931 at mu = 350 MeV, 0.9991 at mu = 800 MeV.
    """
    paired = cfl_thermo_from_mu(mu, mu, mu, 0.0, PAR.Delta0, MATCHED)
    measured = pressure(mu, PAR) - paired.P
    assert measured == pytest.approx(missing_term(mu, PAR), rel=1e-2)
    assert measured < 0.0            # abpr is the softer of the two


@pytest.mark.parametrize("mu", [400.0, 800.0])
def test_the_massless_limit_removes_the_gap(mu):
    """With m_s = 0 the expansion is exact and the two must agree exactly.

    This is the check that isolates the strange mass as the only difference:
    the pQCD factor, the pairing term and the bag are shared, so at m_s = 0
    nothing is left to disagree about.
    """
    massless = Parameters(name="massless", m_s=0.0, Delta0=PAR.Delta0,
                          a4=PAR.a4, B4=PAR.B4)
    matched = AlphaBagParameters(name="massless", m_u=0.0, m_d=0.0, m_s=0.0,
                                 alpha=massless.alpha, B4=massless.B4)
    paired = cfl_thermo_from_mu(mu, mu, mu, 0.0, massless.Delta0, matched)
    assert pressure(mu, massless) == pytest.approx(paired.P, rel=1e-13)
    assert energy_density(mu, massless) == pytest.approx(paired.e, rel=1e-13)


@pytest.mark.parametrize("n_B", [0.3, 0.5, 0.8, 1.2, 2.0, 3.0])
def test_agreement_at_matched_density(n_B):
    """The way a table pairs them: same n_B, compare P and eps.

    The disagreement is a few percent at the lowest densities and falls to
    1e-3 by 3 fm^-3 -- measured, not asserted loosely: the bound tightens with
    density because the neglected term is O(m_s^4 ln mu / mu^4).
    """
    tolerance = {0.3: 8e-2, 0.5: 3e-2, 0.8: 1.5e-2, 1.2: 9e-3, 2.0: 5e-3,
                 3.0: 3e-3}[n_B]
    here = solve_cfl(PAR, n_B)
    there = alphabag_solve_cfl(MATCHED, n_B, 0.0, PAR.Delta0, BARE)
    assert there.converged and here.converged
    assert here.P == pytest.approx(there.P, rel=tolerance)
    assert here.eps == pytest.approx(there.eps, rel=1.5e-2)
    assert here.P < there.P
    assert here.eps > there.eps


def test_alphabag_carries_a_strangeness_potential_and_abpr_does_not():
    """The two closures differ in bookkeeping as well as in the m_s^4 term.

    Locking equal densities at unequal masses needs unequal potentials, which
    is what eos.alphabag solves for; ABPR assumes one common mu and absorbs
    the difference into its -3 m_s^2 mu^2/(4 pi^2) term. Both satisfy the
    Euler relation in their own variables.
    """
    here = solve_cfl(PAR, 1.0)
    there = alphabag_solve_cfl(MATCHED, 1.0, 0.0, PAR.Delta0, BARE)
    assert here.mu_S == pytest.approx(0.0, abs=1e-12)
    assert there.mu_S > 20.0
    assert (here.eps + here.P) / here.n_B == pytest.approx(
        here.mu_B, rel=1e-12)
    assert (there.eps + there.P) / there.n_B == pytest.approx(
        there.mu_B + there.mu_S, rel=1e-9)


def test_mu_from_nB_matches_the_paired_solve_to_the_same_order():
    """The chemical potentials agree to the order the pressures do."""
    for n_B in (0.5, 2.0):
        mu, converged = mu_from_nB(n_B, PAR)
        assert converged
        there = alphabag_solve_cfl(MATCHED, n_B, 0.0, PAR.Delta0, BARE)
        assert 3.0 * mu == pytest.approx(there.mu_B + there.mu_S, rel=5e-3)
