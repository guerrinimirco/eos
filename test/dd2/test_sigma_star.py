"""The hidden-strange scalar sigma*.

sigma* is the s-sbar member of the scalar nonet: it couples to hyperons by
their strange-quark count (Lambda, Sigma 1; Xi 2), not to nucleons, and
inherits f_sigma. It is carried by its coupling, `x_sigma_star_Lambda`, with
no species flag. The datum that fixes it is the weak Lambda-Lambda attraction
of 6_LambdaLambda He; the uniform-matter proxy is the Lambda potential in
Lambda matter, which DD2Y WITHOUT sigma* makes repulsive. What is pinned:
off is exactly off; on, every thermodynamic identity holds, the analytic and
reference backends agree, the field softens matter, and the U_LL inversion
round-trips without moving the nuclear-matter depths.
"""
from dataclasses import replace

import numpy as np
import pytest

from eos import dd2
from eos.dd2 import nmp as dd2_nmp
from eos.dd2.parameters import Parameters
from eos.dd2.thermodynamics import thermo_from_mu
from eos.general.physics_constants import hc3


HYPERONIC = dd2.SpeciesFlags(hyperons=True)
DD2Y = Parameters.named("DD2Y")
ON = replace(DD2Y, x_sigma_star_Lambda=0.55)


def test_off_is_off():
    assert not DD2Y.has_sigma_star_coupling
    point = dd2.solve_beta_eq_neutrinoless(DD2Y, 0.6, HYPERONIC)
    assert "sigma_star" not in point.matter.fields
    # on, but below the hyperon threshold: the field has no source
    a = dd2.solve_beta_eq_neutrinoless(DD2Y, 0.3, HYPERONIC)
    b = dd2.solve_beta_eq_neutrinoless(ON, 0.3, HYPERONIC)
    assert b.matter.fields["sigma_star"] == pytest.approx(0.0, abs=1e-12)
    assert b.P == pytest.approx(a.P, rel=1e-12)


def test_quark_counting():
    assert ON.sigma_star_ratio("Lambda") == ON.sigma_star_ratio("Sigma-") == 0.55
    assert ON.sigma_star_ratio("Xi-") == pytest.approx(1.1)


@pytest.mark.parametrize("T", [0.0, 15.0])
@pytest.mark.parametrize("n_B", [0.5, 0.9])
def test_identities_and_backend_parity(n_B, T):
    """`solve` raises on a Hugenholtz-Van Hove miss, so converging is the
    Euler check; the fast path (the jitted kernel at T = 0, the NumPy
    analytic Jacobian at T > 0) must land on the reference root."""
    ref = dd2.solve(ON, n_B, HYPERONIC, T=T, analytic_jac=False)
    fast = dd2.solve(ON, n_B, HYPERONIC, T=T, analytic_jac=True)
    assert ref.matter.fields["sigma_star"] > 0.0
    for key in ("P", "eps", "s"):
        assert getattr(fast, key) == pytest.approx(getattr(ref, key),
                                                   rel=1e-9, abs=1e-12)
    m = ref.matter
    euler = m.eps + m.P - T * m.s - m.mu_dot_n
    assert abs(euler) < 1e-8 * m.eps


@pytest.mark.parametrize("mode", [
    dict(),
    dict(charge_mode="fixed", Y_C=0.3, strange_mode="fixed", Y_S=0.3),
    dict(lepton_mode="trapped", Y_Le=0.3),
])
def test_jitted_kernel_is_the_numpy_system(mode):
    """At T = 0 the jitted residual and Jacobian ARE the NumPy ones, sigma*
    row and column included, at off-root trial points in every row layout."""
    from eos.dd2 import solver
    from eos.dd2.backends.jacobian import residual_jacobian
    from eos.dd2.backends.kernel_numba import (
        build_numba_arrays, jacobian_t0_jit, residual_t0_jit)
    spec = solver.mode_spec(mode.get("charge_mode", "neutral"),
                            mode.get("Y_C", 0.0),
                            mode.get("strange_mode", "eq"), mode.get("Y_S", 0.0),
                            mode.get("lepton_mode", "transparent"),
                            mode.get("Y_Le", 0.0), False)
    flags = dd2.SpeciesFlags(hyperons=True, muons=True)
    ctx = solver.build_matter_ctx(ON, 0.7, flags)
    arrays = build_numba_arrays(ctx, spec)
    n = solver.n_unknowns(ctx, spec)
    base = np.array([40.0, 30.0, -5.0, -10.0, 15.0, 1000.0, -100.0, 50.0,
                     50.0])[:n]
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = base * (1.0 + 0.1 * rng.standard_normal(n))
        np.testing.assert_allclose(residual_t0_jit(x, *arrays),
                                   solver.residual(x, ctx, spec),
                                   rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(jacobian_t0_jit(x, *arrays),
                                   residual_jacobian(x, ctx, spec),
                                   rtol=1e-13, atol=1e-18)


def test_jitted_phase_residual_is_the_numpy_one():
    """The fixed-potential residual eos.mixed iterates, both backends."""
    from eos.dd2.thermodynamics import (build_matter_ctx,
                                        self_consistency_residual)
    m = dd2.solve_beta_eq_neutrinoless(ON, 0.7, HYPERONIC).matter
    f = m.fields
    ctx = build_matter_ctx(ON, 0.7, HYPERONIC)
    x = [1.01 * f["sigma"], f["omega0"], f["rho0"], f["phi0"],
         0.98 * f["sigma_star"], 0.7 * hc3]
    args = (ON, ctx, m.mu_B - m.Sigma_R, m.mu_C, m.mu_S)
    np.testing.assert_allclose(self_consistency_residual(x, *args, fast=True),
                               self_consistency_residual(x, *args, fast=False),
                               rtol=1e-13, atol=1e-15)


def test_fixed_strangeness_mode():
    point = dd2.solve_fixed_yc(ON, 0.6, 0.3, HYPERONIC, Y_S=0.3, T=10.0)
    assert point.matter.fields["sigma_star"] > 0.0


def test_softens():
    off = dd2.solve_beta_eq_neutrinoless(DD2Y, 0.8, HYPERONIC)
    on = dd2.solve_beta_eq_neutrinoless(ON, 0.8, HYPERONIC)
    assert on.P < off.P


def test_phase_adapter_surface():
    """`thermo_from_mu` -- what eos.mixed consumes -- carries the field too."""
    point = dd2.solve_beta_eq_neutrinoless(ON, 0.6, HYPERONIC)
    m = point.matter
    # Seeded the way eos.mixed seeds it, from a nearby equilibrium state: the
    # Picard cold start does not reach hyperonic densities, with or without
    # sigma*. The field order is the one `unpack_fields` reads.
    f = m.fields
    seed = [f["sigma"], f["omega0"], f["rho0"], f["phi0"], f["sigma_star"],
            0.6 * hc3]
    m = dd2.solve_beta_eq_neutrinoless(ON, 0.7, HYPERONIC).matter
    th = thermo_from_mu(ON, HYPERONIC, m.mu_B - m.Sigma_R, m.mu_C, m.mu_S,
                        n_B_guess=0.7, x0=seed)
    assert th.n_B == pytest.approx(0.7, rel=1e-8)
    assert th.P == pytest.approx(m.P, rel=1e-8)
    assert th.fields["sigma_star"] == pytest.approx(m.fields["sigma_star"],
                                                    rel=1e-7)


def test_response_with_sigma_star():
    out = dd2.eos_response(ON, "beta_eq_neutrinoless", HYPERONIC,
                           frozen="equilibrium", n_B=0.7, T=0.0)
    assert 0.0 < out["cs2_isothermal"] < 1.0
    chi = out["chi"]
    assert chi[0, 1] == pytest.approx(chi[1, 0], rel=1e-6)


def test_lambda_lambda_needs_sigma_star():
    """The physics motivation: DD2Y's sigma, omega and phi alone make the
    Lambda repulsive in Lambda matter, against the weak attraction the
    double-Lambda hypernuclei show; Fortin et al. (2017) fit x_sigma*L ~
    0.53-0.59 at SU(6) and find U ~ -16 to -8 MeV at n_0."""
    assert dd2_nmp.lambda_lambda_potential(DD2Y) > 0.0
    fitted = dd2_nmp.from_lambda_lambda_potential(-12.0, DD2Y)
    assert 0.5 < fitted.x_sigma_star_Lambda < 0.6
    assert dd2_nmp.lambda_lambda_potential(fitted) == pytest.approx(-12.0,
                                                                    abs=1e-9)


def test_sample_path_holds_the_depths():
    nmp = dict(n_sat=0.153, E_sat=-16.0, m_eff_ratio=0.65, K_sat=230.0,
               E_sym=32.0, L_sym=50.0)
    pots = dict(U_Lambda=-28.0, U_Sigma=25.0, U_Xi=-15.0)
    par, stage, msg = dd2_nmp.build_parametrization(
        dict(nmp, U_LambdaLambda=-10.0, **pots), HYPERONIC)
    assert stage == "ok", msg
    back = dd2_nmp.forward_maps(par)
    assert back["U_LambdaLambda"] == pytest.approx(-10.0, abs=1e-9)
    for key, want in pots.items():
        assert back[key] == pytest.approx(want, abs=1e-9)
    with pytest.raises(ValueError, match="given twice"):
        dd2_nmp.build_parametrization(
            dict(nmp, U_LambdaLambda=-10.0, x_sigma_star_Lambda=0.5),
            HYPERONIC)


def test_unreachable_depth_is_a_failed_sector():
    nmp = dict(n_sat=0.153, E_sat=-16.0, m_eff_ratio=0.65, K_sat=230.0,
               E_sym=32.0, L_sym=50.0)
    par, stage, msg = dd2_nmp.build_parametrization(
        dict(nmp, U_LambdaLambda=+80.0), HYPERONIC)
    assert par is None and stage == "sectors_failed"
