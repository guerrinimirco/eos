"""
M10 (Jacobian) gate: thermodynamic responses wired onto residual_jacobian
. The analytic-from-J values must agree with the
independent finite-difference oracle (responses.py).

- equilibrium c_s^2 from Jacobian tangent steps vs FD-of-resolves;
- susceptibilities chi_ab from the field-response block: symmetric, positive
  baryon susceptibility, and matching a direct grand-canonical FD;
- C_V, C_P per baryon: C_V matches a per-baryon FD (T>0, JEL floor ~1%),
  C_P >= C_V.
"""
import numpy as np
import pytest
from scipy.optimize import root

from eos.dd2 import Parameters, SpeciesFlags
from eos.dd2 import responses as fd
from eos.dd2.backends import responses_jac as jc
from eos.dd2.solver import (
    assemble, mode_spec, residual, solve_beta_eq_neutrinoless,
)
from eos.dd2.thermodynamics import build_matter_ctx


@pytest.fixture(scope="module")
def par():
    return Parameters.named("DD2Y")


@pytest.fixture(scope="module")
def flags():
    return SpeciesFlags(hyperons=True)


@pytest.mark.parametrize("n_B", [0.2, 0.4, 0.8])
def test_sound_speed_eq_from_jacobian(par, flags, n_B):
    cj = jc.sound_speed_eq(par, n_B, flags)
    cf = fd.sound_speed_eq(par, n_B, flags)
    assert cj == pytest.approx(cf, rel=1e-3)
    assert 0.0 < cj < 1.0


def test_susceptibility_symmetric_positive(par, flags):
    for n_B in (0.16, 0.4, 0.8):
        chi = jc.susceptibilities(par, n_B, flags)
        assert np.max(np.abs(chi - chi.T)) / np.max(np.abs(chi)) < 1e-8  # symmetric
        assert chi[0, 0] > 0.0                    # baryon susceptibility > 0


def _grand_canonical_charges(par, n_B, flags, muB, muC, muS, T=0.0):
    """Solve the field gap equations at fixed (muB,muC,muS) (couplings frozen
    at n_B) and return (n_tot, charge, strange) in natural units — the direct
    grand-canonical densities for an independent susceptibility FD."""
    held = mode_spec(charge_mode="fixed", strange_mode="fixed")
    ctx = build_matter_ctx(par, n_B, flags, T=T)
    has_phi = flags.hyperons and par.has_phi_coupling
    n_f = 3 + int(has_phi)
    base = solve_beta_eq_neutrinoless(par, n_B, flags, T=T)
    F0 = [base.matter.fields["sigma"], base.matter.fields["omega0"], base.matter.fields["rho0"]] + ([base.matter.fields["phi0"]] if has_phi else [])

    def field_res(F):
        x = list(F) + [muB, muC, muS]
        return residual(np.array(x), ctx, held)[:n_f]

    sol = root(field_res, F0, method="hybr", tol=1e-13)
    st = assemble(np.array(list(sol.x) + [muB, muC, muS]), ctx,
                        held)
    return (st["n_tot"], st["Y_C"] * ctx.nB_nat, st["Y_S"] * ctx.nB_nat)


def test_susceptibility_vs_direct_fd(par, flags):
    n_B = 0.5
    base = solve_beta_eq_neutrinoless(par, n_B, flags)
    muB, muC, muS = base.matter.mu_B - base.matter.Sigma_R, base.matter.mu_C, 0.0
    chi = jc.susceptibilities(par, n_B, flags)
    h = 1e-3
    # FD columns: perturb muB, muC, muS; rows are (n_tot, charge, strange)
    for b, base_mu in enumerate((muB, muC, muS)):
        mus = [muB, muC, muS]
        mus[b] = base_mu + h
        np_ = _grand_canonical_charges(par, n_B, flags, *mus)
        mus[b] = base_mu - h
        nm_ = _grand_canonical_charges(par, n_B, flags, *mus)
        col_fd = [(np_[a] - nm_[a]) / (2 * h) for a in range(3)]
        for a in range(3):
            assert chi[a, b] == pytest.approx(col_fd[a], rel=2e-3, abs=1e-2)


@pytest.mark.parametrize("n_B", [0.16, 0.4])
def test_heat_capacity_from_jacobian(par, flags, n_B):
    T = 20.0
    cvj = jc.heat_capacity_V(par, n_B, flags, T=T)
    cpj = jc.heat_capacity_P(par, n_B, flags, T=T)
    # per-baryon FD reference for C_V
    lo = solve_beta_eq_neutrinoless(par, n_B, flags, T=T - 0.05)
    hi = solve_beta_eq_neutrinoless(par, n_B, flags, T=T + 0.05)
    cv_fd = T * (hi.s / hi.n_B - lo.s / lo.n_B) / 0.1
    assert cvj == pytest.approx(cv_fd, rel=2e-2)      # T>0 JEL floor
    assert cpj >= cvj                                  # C_P >= C_V always
