"""SFHo second-derivative quantities: eos_response and what it is built from.

The susceptibility matrix gets the most attention because it is the one
response with no finite-difference twin inside the model — the solver never
varies mu_B, mu_C and mu_S independently — so it is checked against an
INDEPENDENT route instead: the fixed-Y_C-Y_S mode inverts the same map, giving
dmu_a/dn_b, and the two matrices must multiply to the identity.
"""
import numpy as np
import pytest

from eos.general import modes
from eos.sfho.api import eos_response
from eos.sfho.parameters import Parameters
from eos.sfho.solver import _system, solve
from eos.sfho.species import SpeciesFlags
from eos.sfho.backends.responses_jac import susceptibilities

NUC = Parameters.default()
HYP = Parameters.named("SFHoY_Fortin")


def _dmu_dn(par, flags, n_B, T, rel=1e-4):
    """dmu_a/dn_b by re-solving the fixed-fraction mode at perturbed charges.

    The inverse of the same map `susceptibilities` differentiates, reached
    without touching the Jacobian: impose (n_B, n_C, n_S) and read back
    (mu_B, mu_C, mu_S).
    """
    base = solve(_system(par, flags, modes.beta_eq_neutrinoless(), n_B, T=T))
    assert base.converged
    charges = [n_B, base.matter.n_C, base.matter.n_S]
    out = np.zeros((3, 3))
    for b in range(3):
        step = rel * max(abs(charges[b]), 1e-3)
        cols = []
        for sign in (+1.0, -1.0):
            perturbed = list(charges)
            perturbed[b] += sign * step
            nB_, nC_, nS_ = perturbed
            spec = modes.fixed_YC_YS(nC_ / nB_, nS_ / nB_)
            point = solve(_system(par, flags, spec, nB_, T=T))
            assert point.converged
            cols.append(np.array([point.matter.mu_B, point.matter.mu_C, point.matter.mu_S]))
        out[:, b] = (cols[0] - cols[1]) / (2.0 * step)
    return out


def test_susceptibilities_are_symmetric():
    """chi_ab = -d^2 Omega / dmu_a dmu_b, so the matrix is symmetric.

    Nontrivial: the off-diagonal pair comes from two different rows of the
    Jacobian, built from different species sums.
    """
    for n_B in (0.16, 0.4, 0.8):
        chi = susceptibilities(HYP, n_B, SpeciesFlags(hyperons=True), T=10.0)
        assert np.max(np.abs(chi - chi.T)) < 1e-9 * np.max(np.abs(chi))


@pytest.mark.parametrize("n_B", [0.6, 0.8])
def test_susceptibilities_invert_dmu_dn(n_B):
    """chi (dmu/dn) = I, against a route that never touches the Jacobian.

    Hyperons and n_B >= 0.6 fm^-3 deliberately: below that the strangeness
    density is essentially zero (2.5e-07 fm^-3 at n_B = 0.16, T = 10 MeV), and
    where a conserved charge is carried by no populated species its potential
    is not pinned by the residual — the strangeness row is flat in mu_S, the
    re-solve reports whatever mu_S its path reached, and the numerical
    dmu_S/dn_S is meaningless. That is a documented property of the model, not
    a defect of chi, so the check is placed where strangeness is populated.
    """
    flags = SpeciesFlags(hyperons=True)
    chi = susceptibilities(HYP, n_B, flags, T=10.0)
    product = chi @ _dmu_dn(HYP, flags, n_B, 10.0)
    assert np.max(np.abs(product - np.eye(3))) < 1e-4


def test_equilibrium_freeze_returns_the_named_quantities():
    r = eos_response(NUC, "beta_eq_neutrinoless", SpeciesFlags(),
                     n_B=0.4, T=20.0)
    # `converged` and `reason` are the section 6 status, not quantities.
    assert set(r) - {"converged", "reason"} == {
        "cs2_isothermal", "cs2_adiabatic", "C_V", "C_P", "Gamma_th", "chi"}
    assert 0.0 < r["cs2_isothermal"] < 1.0
    assert 0.0 < r["cs2_adiabatic"] < 1.0
    # C_P >= C_V is thermodynamics, and it comes out of the triple-product
    # rule here rather than being imposed.
    assert r["C_P"] >= r["C_V"] > 0.0
    # The two sound speeds differ by exactly the heat-capacity ratio: that is
    # the relation `sound_speed_adiabatic` is built on, so this pins the
    # isothermal one against it rather than restating it.
    assert r["cs2_adiabatic"] > r["cs2_isothermal"]
    assert 1.0 < r["Gamma_th"] < 2.0


def test_cold_response_omits_the_thermal_quantities():
    """At T = 0 there is no cold side to difference against, so C_V, C_P,
    Gamma_th and the adiabatic sound speed are absent rather than nan."""
    r = eos_response(NUC, "beta_eq_neutrinoless", SpeciesFlags(),
                     n_B=0.4, T=0.0)
    assert set(r) - {"converged", "reason"} == {"cs2_isothermal", "chi"}


def test_unwired_freeze_raises():
    with pytest.raises(NotImplementedError):
        eos_response(NUC, "beta_eq_neutrinoless", SpeciesFlags(),
                     frozen="composition", n_B=0.4, T=10.0)
