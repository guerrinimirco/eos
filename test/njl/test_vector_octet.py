"""The flavour-octet vector coupling eta_V8.

The singlet vector field shifts every flavour alike and so cannot move the
composition at fixed n_B; the octet couples to n_u - n_d and n_u + n_d - 2 n_s
and can. What is tested here is unit behaviour -- the parameter policing, the
coupling functions, that the octet is carried only where it is on, the
numbers against an independent solution, and the adapter surface. The physics
invariants (Euler in every mode, n = dP/dmu, the octet dropping out of gapped
CFL, eta_V still an exact shift) are `check_vector_octet` in the verify suite,
which `test_verify.py` runs.
"""
import numpy as np
import pytest
from dataclasses import replace

from eos.general.basis import quark_potentials
from eos.general.pairing import FLAVOUR_LAMBDA_3, FLAVOUR_LAMBDA_8
from eos.general.physics_constants import hc3
from eos.njl import (
    Parameters, SpeciesFlags, eos_point, has_octet, internal_unknowns,
    octet_densities, octet_energy, octet_self_energy, point_from_mu,
    state_at, vacuum_solution,
)

N_SAT = 0.16
#: the rg_njl1 couplings with the octet at its nonet value 1.5 eta_V
OCTET = replace(Parameters.named("rg_njl1"), eta_V8=1.05)


# =============================================================================
# THE PARAMETER
# =============================================================================
def test_negative_octet_coupling_raises():
    with pytest.raises(ValueError, match="eta_V8"):
        Parameters(eta_V8=-0.1)


@pytest.mark.parametrize("form", ["power_law", "gluon_exchange"])
def test_octet_with_a_running_singlet_raises(form):
    """A density-dependent octet is not implemented, and a constant one beside
    a running singlet is not a model anyone has written down."""
    with pytest.raises(NotImplementedError, match="vector_form='constant'"):
        Parameters(vector_form=form, eta_V8=0.5)
    Parameters(vector_form=form, eta_V8=0.0)          # off is always allowed


def test_published_sets_carry_no_octet():
    for name in ("rkh", "rg_njl1", "gluon_exchange"):
        par = Parameters.named(name)
        assert par.eta_V8 == 0.0 and not has_octet(par)


# =============================================================================
# THE COUPLING FUNCTIONS
# =============================================================================
def test_octet_densities_are_the_diagonal_generators():
    n = np.array([3.0e6, 5.0e6, 1.0e6])
    rho_3, rho_8 = octet_densities(n)
    assert rho_3 == pytest.approx(n[0] - n[1])
    assert rho_8 == pytest.approx((n[0] + n[1] - 2.0 * n[2]) / np.sqrt(3.0))


def test_octet_energy_penalises_unequal_flavours():
    """W_8 = G_V8 (2 sum n_f^2 - (2/3) n_q^2): zero at equal densities, the
    Gell-Mann form of the same number otherwise."""
    par = replace(Parameters.default(), eta_V8=0.5)
    n = np.array([3.0e6, 5.0e6, 1.0e6])
    n_q = n.sum()
    assert octet_energy(par, n) == pytest.approx(
        par.G_V8 * (2.0 * np.sum(n ** 2) - 2.0 / 3.0 * n_q ** 2))
    assert octet_energy(par, np.full(3, 2.0e6)) == pytest.approx(0.0, abs=1e-6)


def test_octet_self_energy_is_dW_dn_per_flavour():
    """The flavour-f shift (lambda_3)_ff Sigma_V3 + (lambda_8)_ff Sigma_V8 is
    dW_8/dn_f, against a central difference."""
    par = replace(Parameters.default(), eta_V8=0.5)
    n = np.array([3.0e6, 5.0e6, 2.0e6])
    S3, S8 = octet_self_energy(par, n)
    shift = FLAVOUR_LAMBDA_3 * S3 + FLAVOUR_LAMBDA_8 * S8
    for f in range(3):
        h = 1.0e2
        up, dn = n.copy(), n.copy()
        up[f] += h
        dn[f] -= h
        dW = (octet_energy(par, up) - octet_energy(par, dn)) / (2.0 * h)
        assert shift[f] == pytest.approx(dW, rel=1e-8)


# =============================================================================
# CARRIED ONLY WHERE IT IS ON
# =============================================================================
def test_no_octet_unknowns_without_the_coupling():
    par = Parameters.named("rg_njl1")
    for pattern in ("unpaired", "2SC", "CFL"):
        assert not {"Sigma_V3", "Sigma_V8"} & set(internal_unknowns(par,
                                                                    pattern))
        assert internal_unknowns(OCTET, pattern)[-2:] == ("Sigma_V3",
                                                         "Sigma_V8")


def test_zero_octet_fields_leave_the_state_bit_for_bit():
    """Passing Sigma_V3 = Sigma_V8 = 0 explicitly takes the same path as not
    passing them: the singlet-only model is not perturbed even by round-off."""
    par = Parameters.named("rg_njl1")
    vac = vacuum_solution(par)
    args = (par, (40.0, 40.0, 300.0), (0.0, 0.0, 120.0), 80.0, 1500.0, -60.0,
            0.0, 0.0, -10.0, 5.0)
    a = state_at(*args, vac=vac, pattern="2SC")
    b = state_at(*args, vac=vac, pattern="2SC", Sigma_V3=0.0, Sigma_V8=0.0)
    assert a.P_nat == b.P_nat and a.eps_nat == b.eps_nat
    assert np.array_equal(a.n_modes, b.n_modes)


# =============================================================================
# AGAINST AN INDEPENDENT SOLUTION
# =============================================================================
#: M_s [MeV] in cold, neutral, unpaired beta equilibrium at eta_V = 0.7, from
#: an independent implementation: the closed-form T = 0 Fermi integrals of
#: the RKH model (sharp cutoff -- for unpaired matter below the cutoff the
#: RG-consistent medium is the same integral), massive electrons, and
#: scipy's fsolve on (mu*_f, mu_e, M_f) with the octet written per flavour as
#: Sigma_f = G_V8 (4 n_f - (4/3) n_q). It reproduces eos.njl at eta_V8 = 0 to
#: 5e-9 MeV, so the tolerance below is a quadrature statement, not a fit.
GOLDEN_M_S = {
    (0.5, 3.0): 453.174032959, (0.5, 5.0): 366.475712108,
    (0.5, 8.0): 266.997342370,
    (1.05, 3.0): 424.796161805, (1.05, 5.0): 344.799879815,
    (1.05, 8.0): 258.505721377,
}


@pytest.mark.parametrize("eta_V8,n_over_n0", sorted(GOLDEN_M_S))
def test_strange_mass_against_an_independent_solution(eta_V8, n_over_n0):
    par = replace(Parameters.default(), eta_V=0.7, eta_V8=eta_V8)
    r = eos_point(par, "beta_eq_neutrinoless", SpeciesFlags(),
                  n_B=n_over_n0 * N_SAT, T=0.0)
    assert r.ok, r.message
    assert r.point.M[2] == pytest.approx(GOLDEN_M_S[(eta_V8, n_over_n0)],
                                         abs=1.0e-6)


def test_octet_brings_strangeness_in_below_three_n_sat():
    """The singlet-only model has no s quark at 3 n_sat; the octet does."""
    singlet = replace(Parameters.default(), eta_V=0.7)
    octet = replace(singlet, eta_V8=0.5)
    n_B = 3.0 * N_SAT
    off = eos_point(singlet, "beta_eq_neutrinoless", SpeciesFlags(), n_B=n_B,
                    T=0.0)
    on = eos_point(octet, "beta_eq_neutrinoless", SpeciesFlags(), n_B=n_B,
                   T=0.0)
    assert off.ok and on.ok
    assert off.point.Y_s == 0.0
    assert on.point.Y_s == pytest.approx(0.097533234, abs=1.0e-6)
    assert on.point.M[2] < off.point.M[2] - 10.0


# =============================================================================
# THE SURFACES THAT REPORT IT
# =============================================================================
def test_fixed_potential_point_reports_the_octet_fields():
    res = point_from_mu(OCTET, ("2SC",), mu_B=1800.0, mu_C=-60.0, T=10.0)
    c = res.candidates["2SC"]
    assert c.converged
    S3, S8 = octet_self_energy(OCTET, np.array([c.n_u, c.n_d, c.n_s]) * hc3)
    assert c.Sigma_V3 == pytest.approx(S3, rel=1e-9)
    assert c.Sigma_V8 == pytest.approx(S8, rel=1e-9)
    assert c.Sigma_V3 != 0.0 and c.Sigma_V8 != 0.0


def test_mixed_adapter_effective_potentials_carry_the_octet():
    """mu_eff_i of the phase-adapter block is mu_i minus the flavour's own
    vector shift, singlet plus octet -- not the singlet alone."""
    from eos.mixed.adapters import njl_phase
    phase = njl_phase(OCTET, SpeciesFlags(csc=True), patterns=("2SC",))
    th, _ = phase.thermo(1800.0, -60.0, 0.0, 10.0, return_state=True)
    mu = dict(zip("uds", quark_potentials(1800.0, -60.0, 0.0)))
    f = th.fields
    for i, q in enumerate("uds"):
        shift = (f["Sigma_V"] + FLAVOUR_LAMBDA_3[i] * f["Sigma_V3"]
                 + FLAVOUR_LAMBDA_8[i] * f["Sigma_V8"])
        assert th.mu_eff_i[q] == pytest.approx(mu[q] - shift, abs=1e-9)
    assert f["Sigma_V3"] != 0.0 and f["Sigma_V8"] != 0.0
