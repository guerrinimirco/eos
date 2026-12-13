"""The three closed-form inverses, against iteration and against each other.

n_B(mu) is a cubic with no quadratic and no constant term; P(mu) and eps(mu)
are quadratics in mu^2. All three invert in closed form, so this model
iterates nowhere -- and the closed forms are checked here against a bracketing
root find on the same functions, which is the reference the answers are judged
against.
"""
import pytest
from scipy.optimize import brentq

from eos.general.solve import RESIDUAL_TOL
from eos.abpr import (
    Parameters, baryon_density, coefficients, energy_density, mu_from_eps,
    mu_from_nB, mu_from_P, pressure,
)

SETS = [
    Parameters.default(),
    Parameters(name="strong_gap", m_s=100.0, Delta0=157.0, a4=0.92, B4=158.0),
    # Delta0 < m_s/2, so the mu^2 coefficient is negative: n_B(mu) is not
    # monotone from zero and the cubic takes its three-real-root branch.
    Parameters(name="unpaired_limit", m_s=150.0, Delta0=0.0, a4=0.7, B4=135.0),
    Parameters(name="heavy_strange", m_s=250.0, Delta0=50.0, a4=0.8, B4=150.0),
]
POTENTIALS = [280.0, 350.0, 500.0, 800.0, 1500.0]


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("mu", POTENTIALS)
@pytest.mark.parametrize("forward,inverse", [
    (baryon_density, mu_from_nB), (pressure, mu_from_P),
    (energy_density, mu_from_eps)])
def test_round_trip(par, mu, forward, inverse):
    """mu -> quantity -> mu closes on itself, to round-off."""
    back, converged = inverse(forward(mu, par), par)
    assert converged
    assert back == pytest.approx(mu, rel=1e-12)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("n_B", [0.2, 0.5, 1.0, 3.0, 8.0])
def test_cubic_agrees_with_a_bracketing_root_find(par, n_B):
    """The Cardano root is the root, judged against brentq on the same cubic.

    brentq is the reference here: it is bracketed, so it cannot walk to
    another branch, and it is not the algorithm under test.
    """
    mu, converged = mu_from_nB(n_B, par)
    assert converged
    _, C, _ = coefficients(par)
    lo = 1.0 if C >= 0.0 else 1.001 * (-C / (2.0 * coefficients(par)[0]))**0.5
    reference = brentq(lambda m: baryon_density(m, par) - n_B, lo, 1e4,
                       xtol=1e-12, rtol=8.9e-16)
    assert mu == pytest.approx(reference, rel=1e-11)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("n_B", [0.2, 0.5, 1.0, 3.0, 8.0])
def test_the_cubic_residual_is_at_round_off(par, n_B):
    """The residual of the returned mu is far inside the repository's gate.

    This is what the convergence status reports: the residual of the closed
    form against the equation it inverts, not a solver's own opinion.
    """
    mu, converged = mu_from_nB(n_B, par)
    assert converged
    assert abs(baryon_density(mu, par) - n_B) / n_B < RESIDUAL_TOL


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
def test_positive_root_is_taken_even_when_the_gap_is_small(par):
    """The physical branch: n_B > 0 and dP/dmu > 0 at the returned mu."""
    for n_B in (0.05, 0.2, 1.0):
        mu, converged = mu_from_nB(n_B, par)
        assert converged and mu > 0.0
        assert baryon_density(mu, par) > 0.0
        h = 1e-4 * mu
        assert pressure(mu + h, par) > pressure(mu - h, par)


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
def test_requests_outside_the_phase_return_a_status(par):
    """A pressure below -B, or an energy density below the bag, has no state.

    Non-convergence is a return value, not an exception: a sampler must be
    able to score the point and move on.
    """
    B = par.B / 197.3269804**3
    mu, converged = mu_from_P(-2.0 * B, par)
    assert not converged
    mu, converged = mu_from_eps(0.5 * B, par)
    assert not converged


@pytest.mark.parametrize("par", SETS, ids=lambda p: p.name)
def test_the_surface_is_where_P_changes_sign(par):
    """mu_from_P(0) brackets the sign change of P, and n_B is positive there."""
    mu0, converged = mu_from_P(0.0, par)
    assert converged
    assert pressure(mu0 * 0.99, par) < 0.0 < pressure(mu0 * 1.01, par)
    assert baryon_density(mu0, par) > 0.0
