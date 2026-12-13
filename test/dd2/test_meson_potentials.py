"""
The thermal meson potentials are differences of the baryons' own effective
potentials (Lavagno, Phys. Rev. C 81, 044909, eqs. 27-29):

    mu*_pi+ = mu*_p - mu*_n,  mu*_K+ = mu*_p - mu*_Lambda,  mu*_K0 = mu*_n - mu*_Lambda

Checked against the model's `effective_potentials`, so the rho coefficients
follow the t3 convention the baryons carry (tau_3 = +/-1 in dd2: 2 for the
pion, 1 for the kaons). Up to 374e4f9 `meson_potentials` used Lavagno's own
coefficients, written for t3 = +/-1/2, and so halved every rho shift.
phi0 = 0: the kaon's phi shift is a separate, recorded omission
(docs/DEFERRED.md).
"""
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.dd2.thermodynamics import (
    build_matter_ctx, effective_potentials, lambda_omega_ratio,
    meson_potentials,
)


@pytest.mark.parametrize("n_B", [0.16, 0.48])
def test_meson_potentials_are_baryon_differences(n_B):
    par = Parameters.named("DD2Y")
    ctx = build_matter_ctx(par, n_B, SpeciesFlags(hyperons=True), T=30.0)
    mu_tilde_B, mu_C, mu_S, omega0, rho0 = 950.0, -120.0, 40.0, 180.0, -12.0
    mu = effective_potentials(ctx, mu_tilde_B, mu_C, mu_S, omega0, rho0, 0.0)
    pi, K_plus, K_zero = meson_potentials(ctx.Gw_N, ctx.Gr_N,
                                          lambda_omega_ratio(par),
                                          mu_C, mu_S, omega0, rho0)
    assert pi == pytest.approx(mu["p"] - mu["n"], abs=1e-12)
    assert K_plus == pytest.approx(mu["p"] - mu["Lambda"], abs=1e-12)
    assert K_zero == pytest.approx(mu["n"] - mu["Lambda"], abs=1e-12)


def test_pion_rho_shift_is_twice_gamma_rho0():
    """The number itself: mu_C - mu*_pi+ = 2 Gamma_rho rho0 in tau_3 = +/-1."""
    par = Parameters.default()
    _, Gw, Gr, *_ = par.couplings_at(0.16)
    pi, _, _ = meson_potentials(Gw, Gr, 2.0 / 3.0, 0.0, 0.0, 100.0, -10.0)
    assert pi == pytest.approx(2.0 * Gr * 10.0, rel=1e-14)
