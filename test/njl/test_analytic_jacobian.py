"""The analytic Jacobian of `eos.njl.solver.residual` (`backends/jacobian`).

The physics-invariant check -- the whole Jacobian against a central difference
of the residual over every mode -- is `check_jacobian_parity` in the verify
suite. What is tested here is unit behaviour: the closed-form derivatives the
assembly is built from, that the Newton attempt lands on the same root the
differenced solve lands on, and that `backends/` stays deletable.
"""
import numpy as np
import pytest

from eos.general.solve import RESIDUAL_TOL, newton_solve, solve_system
from eos.njl import Parameters, SpeciesFlags
from eos.njl.thermodynamics import (
    _shape_gap_derivative, counterterm_shape, sea_scalar_density,
    vacuum_solution,
)

jacobian = pytest.importorskip("eos.njl.backends.jacobian")


@pytest.fixture(scope="module")
def par():
    return Parameters.named("rg_njl1")


def _central(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


# --------------------------------------------------------------------------
# The closed-form pieces
# --------------------------------------------------------------------------
@pytest.mark.parametrize("m", [5.5, 140.0, 350.0, 550.0])
def test_sea_scalar_density_derivative(par, m):
    exact = jacobian.sea_scalar_density_derivative(m, par.Lambda)
    numeric = _central(lambda x: sea_scalar_density(x, par.Lambda), m, 1.0e-3)
    assert exact == pytest.approx(numeric, rel=1.0e-8)


@pytest.mark.parametrize("Delta", [10.0, 80.0, 250.0])
def test_counterterm_shape_second_derivative(par, Delta):
    Lam, Lam_UV = par.Lambda, par.Lambda_medium
    exact = jacobian._shape_gap_second_derivative(Delta, Lam, Lam_UV)
    numeric = _central(lambda d: _shape_gap_derivative(d, Lam, Lam_UV), Delta,
                       1.0e-3)
    assert exact == pytest.approx(numeric, rel=1.0e-7)
    # and the first derivative it differentiates is itself d(D^2 g)/dD
    first = _central(lambda d: d ** 2 * counterterm_shape(d, Lam, Lam_UV),
                     Delta, 1.0e-3)
    assert _shape_gap_derivative(Delta, Lam, Lam_UV) == pytest.approx(
        first, rel=1.0e-7)


@pytest.mark.parametrize("form", ["constant", "power_law", "gluon_exchange"])
def test_vector_self_energy_derivative(par, form):
    from dataclasses import replace
    from eos.njl.couplings import vector_self_energy, vector_self_energy_derivative
    if form == "gluon_exchange":
        p = replace(par, vector_form=form, G_V0_over_GS=0.3)
    else:
        p = replace(par, vector_form=form, eta_V=0.3, alpha=0.5)
    n_q = 3.0e7                                   # ~ 1.2 fm^-3 of quarks
    exact = vector_self_energy_derivative(p, n_q)
    numeric = _central(lambda n: vector_self_energy(p, n), n_q, 1.0e2)
    assert exact == pytest.approx(numeric, rel=1.0e-7)


def test_counterterm_jacobian_is_symmetric_where_it_must_be(par):
    """d n_i / d Delta_eta = -d gap_eta / d mu*_i: both are one mixed second
    derivative of the counterterm's Omega."""
    Delta = np.array([30.0, 55.0, 80.0])
    mu_star = np.full(9, 450.0) + np.arange(9)
    dn, dgap = jacobian.counterterm_jacobian(par, Delta, mu_star)
    for eta in range(3):
        for i in range(9):
            assert dn[i, 12 + eta] == pytest.approx(-dgap[eta, i], abs=1.0e-12)


# --------------------------------------------------------------------------
# The Newton attempt
# --------------------------------------------------------------------------
def test_newton_solve_is_quadratic_on_a_smooth_system():
    def residual(x):
        return [x[0] ** 2 + x[1] - 3.0, x[0] - x[1] ** 3 + 1.0]

    def jac(x):
        return [[2.0 * x[0], 1.0], [1.0, -3.0 * x[1] ** 2]]

    x, err, ok = newton_solve(residual, jac, [2.0, 2.0], lambda x: [1.0, 1.0])
    assert ok and err <= RESIDUAL_TOL
    assert np.allclose(residual(x), 0.0, atol=1.0e-10)


def test_solve_system_with_jacobian_falls_back_to_minpack():
    """A Jacobian that is wrong stalls Newton; the answer is still the root,
    found by MINPACK from the original seed."""
    def residual(x):
        return [np.cos(x[0]) - x[0]]

    def wrong_jac(x):
        return [[+1.0]]                           # the true slope is -1.84

    x, err, ok = solve_system(residual, [0.0], lambda x: [1.0], tol=1.0e-13,
                              jac=wrong_jac)
    assert ok
    assert x[0] == pytest.approx(0.7390851332151607, abs=1.0e-10)


@pytest.mark.parametrize("pattern,n_B,T", [("2SC", 1.2, 0.0), ("CFL", 1.0, 50.0)])
def test_newton_and_differenced_solves_agree(par, pattern, n_B, T):
    """Same equations, same root: the fast backend with its Jacobian against
    the same backend with MINPACK's forward differences."""
    import eos.njl.solver as S
    flags = SpeciesFlags(csc=True)
    spec = S.mode_spec("beta_eq_neutrinoless", leptons=None)
    vac = vacuum_solution(par)
    with_jac = S.solve_pattern(par, "beta_eq_neutrinoless", n_B, T, flags,
                               pattern, spec=spec, vac=vac, backend="fast")
    real = S.residual_jacobian
    S.residual_jacobian = None
    try:
        differenced = S.solve_pattern(par, "beta_eq_neutrinoless", n_B, T,
                                      flags, pattern, spec=spec, vac=vac,
                                      backend="fast")
    finally:
        S.residual_jacobian = real
    assert with_jac.converged and differenced.converged
    assert with_jac.P == pytest.approx(differenced.P, rel=1.0e-9)
    assert with_jac.pattern_realised == differenced.pattern_realised


@pytest.mark.parametrize("pattern,mu_B,T", [("unpaired", 1300.0, 20.0),
                                            ("2SC", 1800.0, 10.0)])
def test_octet_rows_and_columns_at_fixed_potentials(par, pattern, mu_B, T):
    """The two octet self-energies enter the Jacobian as columns (a
    per-flavour shift of mu*) and as rows (Sigma_V3,8 - 2 G_V8 rho_3,8): both
    against a central difference of the reference rows at a converged state."""
    from dataclasses import replace
    from eos.njl.thermodynamics import (internal_rows, internal_solve,
                                        internal_unknowns, state_from, unpack)
    p = replace(par, eta_V8=1.05)
    vac = vacuum_solution(p)
    sol = internal_solve(p, pattern, mu_B, -60.0, 0.0, T, vac=vac,
                         backend="fast")
    assert sol.converged
    names = internal_unknowns(p, pattern)
    assert names[-2:] == ("Sigma_V3", "Sigma_V8")
    held = {"mu_B": mu_B, "mu_C": -60.0, "mu_S": 0.0}

    def rows(x):
        st = state_from(p, unpack(x, names, held), T, vac, pattern,
                        backend="reference")
        return np.array(internal_rows(st, names))

    J = jacobian.internal_jacobian(p, sol.state, names)
    F = np.zeros_like(J)
    for i in range(len(sol.x)):
        h = 1.0e-4 * max(abs(sol.x[i]), 10.0)
        F[:, i] = _central(lambda t: rows(np.where(np.arange(len(sol.x)) == i,
                                                   t, sol.x)), sol.x[i], h)
    scale = np.abs(F).max(axis=1) + 1.0e-300
    alive = np.abs(F).max(axis=1) > 1.0e-6 * np.abs(F).max()
    assert float((np.abs(J - F) / scale[:, None])[alive].max()) < 1.0e-5
