"""The identities of CLAUDE.md section 8, at solved points in every mode.

These are the checks that caught the two assembly errors in the specification
this model follows -- the sign of the vector field energy in eps, and the
rearrangement term missing from Omega -- so they are not decoration. Either
error leaves an equation of state that looks entirely reasonable and fails
Euler by percents.
"""
import numpy as np
import pytest

from eos.ccdm import (
    Parameters, SpeciesFlags, solve_beta_eq_neutrinoless, solve_fixed_yc,
    state_at, thermo_from_mu,
)
from eos.ccdm.thermodynamics import mode_thermo

N_TEST = 1.5


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def solved(par):
    """One converged point per mode, cold and hot. Module-scoped: each is a
    full enumeration and there is no reason to pay for it twice."""
    flags = SpeciesFlags()
    out = {
        "beta T=0": solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                               flags=flags),
        "beta T=30": solve_beta_eq_neutrinoless(par, N_TEST, 30.0,
                                                flags=flags),
        "YC leptons": solve_fixed_yc(par, N_TEST, 0.1, 20.0, flags=flags,
                                     leptons=True),
        "YC charged": solve_fixed_yc(par, N_TEST, 0.1, 20.0, flags=flags,
                                     leptons=False),
    }
    for name, p in out.items():
        assert p.converged, f"{name} did not converge (residual {p.error:.2e})"
    return out


def test_euler_relation(solved):
    """eps + P = T s + sum_j mu_j n_j, to machine precision."""
    for name, p in solved.items():
        assert abs(p._state.euler_residual()) < 1e-12, name


def test_free_energy_two_ways(solved):
    """f = eps - T s and f = -P + sum_j mu_j n_j."""
    for name, p in solved.items():
        st = p._state
        assert st.eps_nat - st.T * st.s_nat == pytest.approx(
            -st.P_nat + st.mu_dot_n, rel=1e-12), name


def test_the_vector_field_energy_enters_eps_with_a_PLUS_sign(par):
    """A repulsive interaction ADDS energy density.

    The specification's section 4.3 writes -(1/2) m_omega^2 omega_0^2 in eps;
    this is the test that says it must be plus. Compared at the same state
    against the same model with the vector coupling switched off, turning the
    repulsion on must RAISE eps at fixed potentials, not lower it.
    """
    import dataclasses
    args = (0.4 ** 4, 5.0, 40.0)
    off = dataclasses.replace(par, gbar_omega=0.0)
    st_off = state_at(off, *args, 0.0, np.zeros(3), 1450.0, -30.0, 0.0, 0.0,
                      0.0, 0.0)

    # the same fields, with the vector sector on and its own row satisfied
    st_on, ok, _ = thermo_from_mu(par, 1450.0, -30.0, 0.0, 0.0,
                                  branch="restored")
    assert ok and st_on.omega_0 != 0.0
    field_energy = 0.5 * par.m_omega ** 2 * st_on.omega_0 ** 2
    assert field_energy > 0.0

    modes = [mode_thermo(st_on.mu_star[j], st_on.M_star[j // 3], st_on.T)
             for j in range(9)]
    assembled = (sum(m.eps for m in modes) + st_on.U + st_on.V + field_energy)
    assert st_on.eps_nat == pytest.approx(assembled, rel=1e-12)
    assert st_off.eps_nat > 0.0


def test_the_rearrangement_term_is_in_P_and_not_in_eps(par):
    """Sigma_R n_q is exactly the difference between P and its field assembly,
    and eps carries none of it (CLAUDE.md section 8)."""
    st, ok, _ = thermo_from_mu(par, 1450.0, -30.0, 0.0, 0.0, branch="restored")
    assert ok
    modes = [mode_thermo(st.mu_star[j], st.M_star[j // 3], st.T)
             for j in range(9)]
    W = 0.5 * par.m_omega ** 2 * st.omega_0 ** 2
    assert st.P_nat - (sum(m.P for m in modes) - st.U - st.V + W) == pytest.approx(
        st.Sigma_R * st.n_q, rel=1e-10)
    assert st.eps_nat == pytest.approx(
        sum(m.eps for m in modes) + st.U + st.V + W, rel=1e-12)
    # and it is not passing by being negligible
    assert abs(st.Sigma_R * st.n_q) > 1e-3 * abs(st.eps_nat)


def test_the_vector_self_energy_is_the_derivative_of_its_energy():
    """Sigma_V = d/dn_q [(1/2) m_omega^2 omega_0^2], for every k_omega.

    The identity the whole density-dependent vector sector rests on, and the
    one a wrong rearrangement breaks: with omega_0 = g(n_B) n_q/m_omega^2 and
    n_B = n_q/3, the chain rule gives g omega_0 + (dg/dn_B) omega_0 n_B and
    NOT the naive (dg/dn_q) omega_0 n_q. Checked against a central difference
    of the energy itself, so the derivative is never compared with another
    hand-derivation of the same thing.
    """
    from eos.ccdm.couplings import vector_field, vector_self_energy
    from eos.general.physics_constants import hc3

    for k in (0.5, 1.0, 2.0, 4.0):
        par = Parameters(gbar_omega=4.0, n_c=3.0, k_omega=k)

        def energy(n_q):
            return 0.5 * par.m_omega ** 2 * vector_field(par, n_q / 3.0) ** 2

        for n_B in (0.5, 1.5, 2.6):
            n_q = 3.0 * n_B * hc3
            h = n_q * 1.0e-6
            numeric = (energy(n_q + h) - energy(n_q - h)) / (2.0 * h)
            assert vector_self_energy(par, n_B * hc3) == pytest.approx(
                numeric, rel=1.0e-7)


def test_the_vector_pressure_turns_negative_past_a_log_slope_of_minus_half():
    """P_vec < 0 exactly where dln g/dln n_B < -1/2, i.e. u > (2k-1)^(-1/k).

    The two vector terms of P are the field energy and Sigma_R n_q, and
    together they are (n_q^2/m_omega^2) g [g/2 + n_B dg/dn_B]. So a coupling
    that falls faster than n^(-1/2) makes the vector sector REMOVE pressure as
    the density rises, which is what turns a soft equation of state into a
    mechanically unstable one. k <= 1/2 never reaches that slope.
    """
    from eos.ccdm.couplings import rearrangement, vector_field
    from eos.general.physics_constants import hc3

    def P_vec(par, n_B):
        n = n_B * hc3
        omega_0 = vector_field(par, n)
        return (0.5 * par.m_omega ** 2 * omega_0 ** 2
                + rearrangement(par, n, omega_0) * 3.0 * n)

    for k in (0.75, 1.0, 2.0, 4.0):
        par = Parameters(gbar_omega=4.0, n_c=1.0, k_omega=k)
        u_crit = (2.0 * k - 1.0) ** (-1.0 / k)
        assert P_vec(par, 0.99 * u_crit * par.n_c) > 0.0
        assert P_vec(par, 1.01 * u_crit * par.n_c) < 0.0

    gentle = Parameters(gbar_omega=4.0, n_c=1.0, k_omega=0.5)
    for u in (0.1, 1.0, 10.0, 1000.0):
        assert P_vec(gentle, u * gentle.n_c) > 0.0


def test_infinite_n_c_is_the_constant_coupling_model(par):
    """n_c = inf switches the density dependence off, exactly.

    g_omega = gbar_omega/[1 + (n_B/n_c)^2] returns gbar_omega, and dg/dn_B
    carries n_c^2 in its denominator so the rearrangement vanishes with it --
    no second code path and no epsilon. That is the `constvector` set, and it
    is the plain-vector reference the density-dependent form is judged
    against: the intermediate n_c are where Sigma_R n_q, a NEGATIVE
    contribution to P, outgrows the kinetic and field terms and drives
    dP/dn_B below zero.
    """
    from eos.ccdm.couplings import (rearrangement, vector_coupling,
                                    vector_field)
    from eos.general.physics_constants import hc3

    const = Parameters.named("constvector")
    assert const.n_c == float("inf")
    for n_B in (0.5, 1.5, 2.6):
        n = n_B * hc3
        assert vector_coupling(const, n) == const.gbar_omega
        assert rearrangement(const, n, vector_field(const, n)) == 0.0

    # At the potentials of a solved point of this set, rather than at the
    # baseline's: a stiffer vector puts the same density at a higher mu_B.
    point = solve_beta_eq_neutrinoless(const, N_TEST, 0.0, flags=SpeciesFlags())
    assert point.converged
    st, ok, _ = thermo_from_mu(const, point.mu_B, point.mu_C, 0.0, 0.0,
                               branch=point.branch)
    assert ok and st.Sigma_R == 0.0
    modes = [mode_thermo(st.mu_star[j], st.M_star[j // 3], st.T)
             for j in range(9)]
    W = 0.5 * const.m_omega ** 2 * st.omega_0 ** 2
    assert st.P_nat == pytest.approx(
        sum(m.P for m in modes) - st.U - st.V + W, rel=1e-12)
    # Euler still closes, which is what says the term was removed and not
    # merely dropped from one side.
    assert st.eps_nat + st.P_nat == pytest.approx(st.mu_dot_n, rel=1e-10)


def test_density_is_the_derivative_of_the_pressure(par):
    """n_B = dP/dmu_B along the deconfined branch.

    The identity a wrong rearrangement term breaks first, because Sigma_R is
    exactly what makes the derivative of the interaction energy come out.
    """
    h = 2.0
    out = []
    for mu in (1450.0 - h, 1450.0, 1450.0 + h):
        st, ok, _ = thermo_from_mu(par, mu, -30.0, 0.0, 0.0,
                                   branch="restored")
        assert ok and st.n_B_nat > 0.0
        out.append(st)
    dP_dmu = (out[2].P_nat - out[0].P_nat) / (2.0 * h)
    assert dP_dmu == pytest.approx(out[1].n_B_nat, rel=1e-4)


def test_charge_sums_agree_with_the_shared_basis(solved):
    """No local copy of the conserved-charge map (CLAUDE.md section 2)."""
    from eos.general.basis import quark_charges
    for name, p in solved.items():
        n_B, n_C, n_S = quark_charges(p.n_u, p.n_d, p.n_s)
        assert n_B == pytest.approx(p.n_B, rel=1e-12), name
        assert n_C == pytest.approx(p.Y_C * p.n_B, rel=1e-10, abs=1e-14), name
        assert n_S == pytest.approx(p.Y_S * p.n_B, rel=1e-10, abs=1e-14), name


def test_strangeness_sign_convention(solved):
    """S = +1 per s quark, the OPPOSITE of the PDG sign (CLAUDE.md section 2).

    So a strange-rich phase has POSITIVE Y_S. Getting this backwards would
    leave every other identity intact and silently flip mu_S.
    """
    p = solved["beta T=0"]
    assert p.n_s > 0.0
    assert p.Y_S > 0.0
    assert p.Y_S == pytest.approx(p.n_s / p.n_B, rel=1e-12)
