"""The flavour-locked closure: what it fixes, and what follows from it.

Colour-flavour locking is the whole content of this model. It fixes the
composition -- n_u = n_d = n_s -- and everything checked here is a consequence
of that plus the fact that P(mu) is a thermodynamic potential rather than a
fitted curve.
"""
import numpy as np
import pytest

from eos.general.basis import charge_potentials_from_quarks, quark_charges
from eos.general.physics_constants import hc3
from eos.abpr import (
    Parameters, baryon_density, coefficients, energy_density, entropy,
    mu_from_P, pressure, solve_cfl, sound_speed_squared, thermo_from_mu,
)

SETS = [
    Parameters.default(),
    Parameters(name="strong_gap", m_s=100.0, Delta0=157.0, a4=0.92, B4=158.0),
    Parameters(name="unpaired_limit", m_s=150.0, Delta0=0.0, a4=0.7, B4=135.0),
]
DENSITIES = [0.3, 0.5, 0.8, 1.2, 2.0, 3.0]


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("n_B", DENSITIES)
def test_flavour_locking(par, n_B):
    """The three flavour densities are equal, and equal to n_B."""
    point = solve_cfl(par, n_B)
    assert point.converged
    assert point.n_u == point.n_d == point.n_s
    assert point.n_u == pytest.approx(point.n_B, rel=1e-14)
    assert (point.Y_u, point.Y_d, point.Y_s) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("n_B", DENSITIES)
def test_charges_are_fixed_by_the_closure(par, n_B):
    """Y_C = 0 and Y_S = +1 identically, with S = +1 per s quark.

    Computed through eos.general.basis rather than asserted from the model's
    own arithmetic, so a change to the shared charge table would break this.
    """
    point = solve_cfl(par, n_B)
    _, n_C, n_S = quark_charges(point.n_u, point.n_d, point.n_s)
    assert n_C == pytest.approx(0.0, abs=1e-15 * n_B)
    assert n_S == pytest.approx(n_B, rel=1e-13)
    assert point.Y_C == pytest.approx(0.0, abs=1e-15)
    assert point.Y_S == pytest.approx(1.0, rel=1e-13)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
def test_potentials_are_the_common_mu(par):
    """mu_u = mu_d = mu_s = mu, hence mu_B = 3 mu and mu_C = mu_S = 0.

    mu_S = 0 is this parametrization's assumption, not a property of CFL
    matter: eos.alphabag, locking equal densities at unequal masses, finds
    mu_S of a few tens of MeV. The difference is absorbed into the
    -3 m_s^2 mu^2/(4 pi^2) term.
    """
    point = solve_cfl(par, 0.8)
    mu = point.mu_u
    assert point.mu_d == mu and point.mu_s == mu
    mu_B, mu_C, mu_S = charge_potentials_from_quarks(mu, mu, mu)
    assert mu_B == pytest.approx(3.0 * mu, rel=1e-14)
    assert mu_C == pytest.approx(0.0, abs=1e-12)
    assert mu_S == pytest.approx(0.0, abs=1e-12)
    assert point.mu_e == 0.0 and point.mu_nu == 0.0


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("n_B", DENSITIES)
def test_euler_relation(par, n_B):
    """eps + P = T s + sum_q mu_q n_q, which here is mu_B n_B."""
    point = solve_cfl(par, n_B)
    lhs = point.eps + point.P
    rhs = point.mu_B * point.n_B
    assert lhs == pytest.approx(rhs, rel=1e-13)
    assert point.f == pytest.approx(point.eps, rel=1e-14)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
def test_entropy_is_zero(par):
    """s = dP/dT = 0: the model is defined at T = 0, and returns the value."""
    assert entropy(500.0, par) == 0.0
    assert solve_cfl(par, 0.8).s == 0.0
    assert solve_cfl(par, 0.8).T == 0.0


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("mu", [300.0, 450.0, 700.0, 1000.0])
def test_n_B_is_the_derivative_of_P(par, mu):
    """n_B = dP/dmu_B with mu_B = 3 mu, by central difference."""
    h = 1e-5 * mu
    numerical = (pressure(mu + h, par) - pressure(mu - h, par)) / (6.0 * h)
    assert numerical == pytest.approx(baryon_density(mu, par), rel=1e-8)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("mu", [300.0, 450.0, 700.0, 1000.0])
def test_sound_speed_is_dP_deps(par, mu):
    """The closed-form c_s^2 is dP/deps, not an independent formula."""
    h = 1e-5 * mu
    dP = pressure(mu + h, par) - pressure(mu - h, par)
    de = energy_density(mu + h, par) - energy_density(mu - h, par)
    assert dP / de == pytest.approx(sound_speed_squared(mu, par), rel=1e-8)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
def test_causality_above_the_surface(par):
    """0 <= c_s^2 <= 1 everywhere matter exists, approaching 1/3.

    The approach is O(C/(A mu^2)), so at mu = 2 GeV a strongly paired set is
    still a few 1e-3 away from the conformal value; what is asserted is that
    the sequence moves toward it, not that it has arrived.
    """
    mu0, _ = mu_from_P(0.0, par)
    cs2 = np.array([sound_speed_squared(mu, par)
                    for mu in np.linspace(mu0, 2000.0, 60)])
    assert np.all(cs2 >= 0.0) and np.all(cs2 <= 1.0)
    assert abs(cs2[-1] - 1.0 / 3.0) < abs(cs2[0] - 1.0 / 3.0)
    assert cs2[-1] == pytest.approx(1.0 / 3.0, abs=1e-2)


def test_bag_cancels_out_of_the_euler_relation():
    """Changing B moves P and eps by equal and opposite amounts.

    The bag is a constant vacuum pressure: it carries no charge and no
    entropy, so it must not appear in eps + P at fixed mu.
    """
    par = Parameters.default()
    stiffer = Parameters(name="more_bag", m_s=par.m_s, Delta0=par.Delta0,
                         a4=par.a4, B4=170.0)
    mu = 500.0
    dB = (stiffer.B - par.B) / hc3
    assert pressure(mu, stiffer) == pytest.approx(pressure(mu, par) - dB,
                                                  rel=1e-13)
    assert energy_density(mu, stiffer) == pytest.approx(
        energy_density(mu, par) + dB, rel=1e-13)
    assert baryon_density(mu, stiffer) == baryon_density(mu, par)


def test_the_surface_is_self_bound_and_E_over_A_is_mu_B():
    """A self-bound phase ends at finite density, with E/A = mu_B there.

    At the shipped set the pairing term buys absolute stability: E/A is
    831.58 MeV, below the 930 MeV of Fe-56. Switching the gap off with
    everything else unchanged puts it above iron, at 932.94 MeV.
    """
    par = Parameters.default()
    mu0, converged = mu_from_P(0.0, par)
    assert converged
    point = solve_cfl(par, baryon_density(mu0, par))
    assert point.P == pytest.approx(0.0, abs=1e-10)
    assert point.n_B > 0.0
    assert point.eps / point.n_B == pytest.approx(point.mu_B, rel=1e-12)
    assert point.eps / point.n_B == pytest.approx(831.58, abs=0.01)

    unpaired = Parameters(name="no_gap", m_s=par.m_s, Delta0=0.0,
                          a4=par.a4, B4=par.B4)
    mu0_unpaired, _ = mu_from_P(0.0, unpaired)
    assert 3.0 * mu0_unpaired == pytest.approx(932.94, abs=0.01)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
def test_coefficient_signs_follow_the_gap(par):
    """The mu^2 coefficient is positive exactly when Delta0 > m_s/2."""
    _, C, _ = coefficients(par)
    assert (C > 0.0) == (par.Delta0 > par.m_s / 2.0)


def test_thermo_block_matches_the_free_functions():
    """thermo_from_mu is the same numbers, assembled."""
    par = Parameters.default()
    block = thermo_from_mu(600.0, par)
    assert block.P == pressure(600.0, par)
    assert block.n_B == baryon_density(600.0, par)
    assert block.e == energy_density(600.0, par)
    assert block.s == 0.0 and block.f == block.e
    assert block.n_C == 0.0 and block.n_S == block.n_B
