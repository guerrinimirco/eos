"""The confinement mechanism: the dielectric, the pinning, and the branch it
produces.

This is what distinguishes the colour-dielectric model from a bag model, so it
gets its own file. The statements here are exact -- the tolerance on the
pinning is zero, not small -- because a smoothed threshold destroys the
first-order deconfinement transition while still producing a plausible-looking
equation of state.
"""
import numpy as np
import pytest

from eos.ccdm import (
    Parameters, SpeciesFlags, dielectric, effective_masses, mode_thermo,
    solve_beta_eq_neutrinoless, state_at,
)
from eos.ccdm.thermodynamics import PHI_CEIL, PHI_FLOOR, guard_phi


def test_dielectric_endpoints():
    """chi -> 0 at the confining end and 1 at the perturbative one."""
    par = Parameters.default()
    assert dielectric(par, PHI_CEIL) == pytest.approx(0.0, abs=1e-12)
    assert dielectric(par, 0.0) == pytest.approx(1.0)


def test_masses_diverge_as_the_dielectric_closes():
    """M* = (g phi + m)/chi, so an opaque medium makes a heavy quark.

    And at the perturbative end the effective masses return the CURRENT
    masses, which is the check that chi is in the denominator and not
    multiplying.
    """
    par = Parameters.default()
    d = par.derived
    heavy = effective_masses(par, 0.999, d.sigma_0, d.zeta_0)
    light = effective_masses(par, 0.0, 0.0, 0.0)
    assert np.all(heavy > 1e5)
    assert light == pytest.approx(np.array(par.current_masses))


def test_the_specification_section_10_table_pins_g_q():
    """M*_(u,d) = 826 MeV at phi_bar = 0.90 and 1531 at 0.95, confined.

    Both invert to g_q = 3.00, which is why the shipped value is not a guess.
    """
    par = Parameters.default()
    d = par.derived
    for phi_bar, expected in ((0.90, 826.0), (0.95, 1531.0)):
        M = effective_masses(par, phi_bar ** 4, d.sigma_0, d.zeta_0)
        assert M[0] == pytest.approx(expected, rel=2e-3)


def test_a_mode_heavier_than_its_potential_is_exactly_absent_at_T0():
    """EXACTLY zero, not small. This is the mechanism."""
    block = mode_thermo(mu_star=400.0, M_star=450.0, T=0.0)
    assert (block.n, block.rho_s, block.eps, block.P, block.s) == (
        0.0, 0.0, 0.0, 0.0, 0.0)


def test_the_threshold_is_sharp():
    """Just above its mass a mode is populated; just below it is not at all."""
    below = mode_thermo(mu_star=449.999, M_star=450.0, T=0.0)
    above = mode_thermo(mu_star=460.0, M_star=450.0, T=0.0)
    assert below.n == 0.0
    assert above.n > 0.0


def test_the_confined_branch_carries_no_quarks_at_any_potential():
    """P = 0 and n_B = 0 -- the confined branch IS the vacuum.

    Which is why it is enumerated at fixed POTENTIAL, where it is what the
    deconfined branch has to beat, and not at fixed density, where it cannot
    meet a nonzero row.
    """
    par = Parameters.default()
    d = par.derived
    for mu_B in (1200.0, 1600.0, 2000.0):
        st = state_at(par, PHI_CEIL, d.sigma_0, d.zeta_0, 0.0, np.zeros(3),
                      mu_B, 0.0, 0.0, 0.0, 0.0, 0.0, branch="confined")
        assert st.n_B_nat == 0.0
        assert st.P_nat == pytest.approx(0.0, abs=1e-6 * par.B_g)


def test_phi_guard_clamps_rather_than_returning_nan():
    """A Newton step outside [0, 1] is evaluated at the edge, not at a NaN.

    The ceiling is 1 - 1e-13 rather than the specification's 1 - 1e-9 because
    the confined branch's own solution sits at Phi = 1: with no quarks R_1
    reduces to B_g ln Phi, whose only root is there, so the ceiling has to put
    |ln Phi| inside the residual gate.
    """
    assert guard_phi(-5.0) == PHI_FLOOR
    assert guard_phi(3.0) == PHI_CEIL
    assert abs(np.log(PHI_CEIL)) < 1e-10


def test_deconfined_branch_terminates_below_its_onset():
    """Below the transition there is no deconfined root at fixed density.

    Physics, not a solver failure: the quarks are not in the medium. The API
    contract is that this comes back as a STATUS and not as an exception, so
    that a sampler can score the point and move on.
    """
    par, flags = Parameters.default(), SpeciesFlags()
    point = solve_beta_eq_neutrinoless(par, 0.4, 0.0, flags=flags)
    assert not point.converged
    assert point.error > 0.0


def test_the_dielectric_exponent_moves_the_approach_and_not_the_endpoints():
    """chi(0) = 1 and chi(1) = 0 for every p; only the way between changes.

    At the guard the closed dielectric is (1 - PHI_CEIL)^p = 1e-13p rather
    than a flat 1e-13, so p < 1 pins the confined branch less hard than p = 1
    does -- 3e-7 at p = 0.5. Still opaque (M* ~ 1e9 MeV), but the exactness of
    the T = 0 threshold is a p = 1 statement.
    """
    for p in (0.5, 1.0, 2.0, 3.0):
        par = Parameters(p=p)
        assert dielectric(par, 0.0) == pytest.approx(1.0)
        assert dielectric(par, PHI_CEIL) == pytest.approx((1.0 - PHI_CEIL) ** p)
        assert effective_masses(par, PHI_CEIL, 0.0, 0.0)[0] > 1e5
        # heavier at given phi_bar the larger p is: that is the whole knob
        assert effective_masses(par, 0.5, 0.0, 0.0)[0] == pytest.approx(
            par.m_u / (1.0 - 0.5) ** p)


def test_the_dilaton_residual_carries_p_analytically():
    """R_1 = dOmega/dPhi at p != 1 too, against a central difference.

    R_1 = B_g ln Phi + p M* . rho_s/(1 - Phi): the p in front is dchi/dPhi's,
    and dropping it would leave a residual that vanishes somewhere else than
    the stationary point of Omega. Taken with `novector` (gbar_omega = 0) so
    that Omega has no implicit dependence on Phi through omega_0.
    """
    for p in (0.5, 2.0):
        par = Parameters(p=p, gbar_omega=0.0)
        args = (0.0, np.zeros(3), 1600.0, -30.0, 0.0, 0.0, 0.0, 0.0)

        def omega_at(Phi):
            return state_at(par, Phi, 40.0, 70.0, *args).Omega

        h = 1.0e-6
        numeric = (omega_at(0.3 + h) - omega_at(0.3 - h)) / (2.0 * h)
        analytic = state_at(par, 0.3, 40.0, 70.0, *args).field_residual[0]
        assert analytic == pytest.approx(numeric, rel=1.0e-6)


def test_a_pairing_dressing_stronger_than_the_confinement_raises():
    """q <= p, which only binds now that p moves."""
    with pytest.raises(ValueError):
        Parameters(p=0.5, q=1)
    with pytest.raises(ValueError):
        Parameters(p=0.0)
