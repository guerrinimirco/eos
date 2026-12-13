"""The NJL vacuum: the fit every dense-matter number is anchored to.

If these move, nothing downstream means what it says: the constituent masses,
the condensates and f_pi are what the RKH parameters were fitted to reproduce,
and they come out of the gap equation here with no fitting at all.
"""
import numpy as np
import pytest
from dataclasses import replace

from eos.njl import (
    Parameters, bag_constant, condensates, f_pi, masses_from_condensates,
    sea_energy, sea_scalar_density, vacuum_solution,
)


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def vac(par):
    return vacuum_solution(par)


def test_rkh_constituent_masses(vac):
    """M_u = 367.7, M_s = 549.5 MeV (Rehberg, Klevansky, Huefner 1996)."""
    assert vac.M[0] == pytest.approx(367.648, abs=0.01)
    assert vac.M[1] == pytest.approx(367.648, abs=0.01)
    assert vac.M[2] == pytest.approx(549.479, abs=0.01)


def test_rkh_condensates(vac):
    """(-phi_u)^(1/3) = 241.9, (-phi_s)^(1/3) = 257.7 MeV."""
    assert (-vac.phi[0]) ** (1 / 3) == pytest.approx(241.946, abs=0.01)
    assert (-vac.phi[2]) ** (1 / 3) == pytest.approx(257.688, abs=0.01)
    assert np.all(vac.phi < 0.0)


def test_pion_decay_constant(vac):
    """f_pi = 92.4 MeV from the quark loop -- the vacuum-fit diagnostic."""
    assert vac.f_pi == pytest.approx(92.391, abs=0.01)


def test_omega_and_eps_share_one_vacuum_constant(vac):
    """Exactly equal, which is what makes Euler survive the subtraction."""
    assert vac.Omega == vac.eps


def test_bag_constant_is_derived(par):
    """B_eff = (228.93 MeV)^4 = 357.49 MeV/fm^3, an output not an input."""
    from eos.general.physics_constants import hc3
    B = bag_constant(par)
    assert B ** 0.25 == pytest.approx(228.93, abs=0.01)
    assert B / hc3 == pytest.approx(357.49, abs=0.05)


def test_field_energy_identity_holds_only_at_zero_K(par):
    """2 G_S sum phi^2 = sum (M - m)^2/(8 G_S), exact at K = 0 and 34% out
    with the determinant term on.

    Both halves are the test. Quoted as a check on the full model the identity
    would pass for an implementation that had silently dropped the 't Hooft
    determinant, which is the single most common transcription error here.
    """
    def ratio(p):
        v = vacuum_solution(p)
        m = np.array(p.current_masses)
        return (2.0 * p.G_S * np.sum(v.phi ** 2)
                / (np.sum((v.M - m) ** 2) / (8.0 * p.G_S)))

    assert ratio(replace(par, K_Lambda5=0.0)) == pytest.approx(1.0, abs=1e-12)
    assert ratio(par) == pytest.approx(0.6616, abs=1e-3)


def test_sea_closed_forms_match_quadrature(par):
    """The Dirac-sea integrals against a brute-force rule."""
    from scipy.integrate import quad
    for m in (5.5, 140.7, 367.6):
        rho, _ = quad(lambda k: k ** 2 * m / np.sqrt(k ** 2 + m ** 2),
                      0.0, par.Lambda, limit=200)
        eps, _ = quad(lambda k: k ** 2 * np.sqrt(k ** 2 + m ** 2),
                      0.0, par.Lambda, limit=200)
        pref = 6.0 / (2.0 * np.pi ** 2)
        assert sea_scalar_density(m, par.Lambda) == pytest.approx(pref * rho,
                                                                  rel=1e-10)
        assert sea_energy(m, par.Lambda) == pytest.approx(pref * eps, rel=1e-10)


def test_gap_equation_carries_the_determinant_cross_terms(par):
    """M_u = m_u - 4 G_S phi_u + 2 K phi_d phi_s, and cyclic."""
    phi = np.array([-1.0e7, -1.1e7, -1.4e7])
    got = masses_from_condensates(par, phi)
    assert got[0] == pytest.approx(par.m_u - 4 * par.G_S * phi[0]
                                   + 2 * par.K * phi[1] * phi[2])
    assert got[2] == pytest.approx(par.m_s - 4 * par.G_S * phi[2]
                                   + 2 * par.K * phi[0] * phi[1])


def test_condensates_are_the_sea_minus_the_medium(par):
    """phi_f = -rho_s,vac(M_f) + sum_a rho_s,med(f, a)."""
    M = np.array([300.0, 300.0, 500.0])
    medium = np.array([1.0e6, 2.0e6, 3.0e6])
    got = condensates(par, M, medium)
    for i in range(3):
        assert got[i] == pytest.approx(-sea_scalar_density(M[i], par.Lambda)
                                       + medium[i])


def test_lambda_one_is_the_sharp_cutoff_model(par):
    """lambda = 1 switches the counterterm off EXACTLY, not approximately.

    The whole regularization rests on this: `counterterm_shape` is built from
    the difference between the two cutoffs, so at lambda = 1 every term of it
    cancels identically and the RG-consistent model IS the sharp-cutoff one.
    That is what lets one parameter carry the scheme and what keeps the
    published sharp-cutoff anchors reachable and exact.
    """
    from eos.njl.thermodynamics import counterterm, counterterm_shape

    cutoff = replace(par, lambda_UV=1.0)
    for Delta in (0.0, 60.0, 300.0):
        assert counterterm_shape(Delta, cutoff.Lambda,
                                 cutoff.Lambda_medium) == 0.0

    omega, n, gap = counterterm(cutoff, np.array([40.0, 60.0, 90.0]),
                                np.full(9, 450.0))
    assert omega == 0.0
    assert np.all(n == 0.0) and np.all(gap == 0.0)


def test_counterterm_derivatives_match_finite_differences(par):
    """The counterterm's gap row and its density, against central differences.

    Both are hand-derived (CLAUDE.md section 6) and both are the kind of error
    that produces a plausible equation of state rather than a failure: a wrong
    gap row solves the wrong gap equation while Omega still looks right, and a
    wrong density breaks Euler by an amount that reads as quadrature noise.
    """
    from eos.njl.thermodynamics import counterterm

    rg = replace(par, lambda_UV=10.0)
    Delta = np.array([40.0, 65.0, 95.0])
    mu_star = np.array([470.0, 455.0, 462.0, 448.0, 466.0,
                        451.0, 439.0, 444.0, 458.0])

    _, n, gap = counterterm(rg, Delta, mu_star)

    for eta in range(3):
        h = 1.0e-4 * Delta[eta]
        up, dn = Delta.copy(), Delta.copy()
        up[eta] += h
        dn[eta] -= h
        numeric = (counterterm(rg, up, mu_star)[0]
                   - counterterm(rg, dn, mu_star)[0]) / (2.0 * h)
        assert gap[eta] == pytest.approx(numeric, rel=1e-7)

    for j in range(9):
        h = 1.0e-4 * mu_star[j]
        up, dn = mu_star.copy(), mu_star.copy()
        up[j] += h
        dn[j] -= h
        numeric = -(counterterm(rg, Delta, up)[0]
                    - counterterm(rg, Delta, dn)[0]) / (2.0 * h)
        assert n[j] == pytest.approx(numeric, rel=1e-7, abs=1e-6)


def test_counterterm_needs_both_a_potential_and_a_gap(par):
    """It vanishes when either factor does -- requirements (R1) and (R2) of
    Gholami et al. The divergence it cancels exists only when mu != 0 AND
    Delta != 0, so a counterterm surviving either limit would be subtracting
    something that was never there."""
    from eos.njl.thermodynamics import counterterm

    rg = replace(par, lambda_UV=10.0)
    mu_star = np.full(9, 450.0)

    omega, n, gap = counterterm(rg, np.zeros(3), mu_star)
    assert omega == 0.0 and np.all(n == 0.0) and np.all(gap == 0.0)

    omega, n, _ = counterterm(rg, np.array([0.0, 0.0, 90.0]), np.zeros(9))
    assert omega == 0.0 and np.all(n == 0.0)


def test_the_medium_may_not_be_cut_below_the_vacuum(par):
    """lambda < 1 is not a scheme anyone defined, so it raises."""
    from eos.njl import state_at
    with pytest.raises(ValueError, match="lambda"):
        state_at(replace(par, lambda_UV=0.5), [300.0] * 3, (0, 0, 0), 0.0,
                 1400.0, 0.0, 0.0, 0.0, 0.0, 0.0)
