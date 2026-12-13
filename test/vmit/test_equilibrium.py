"""The physics of a vMIT state: what the equations mean, and what closes them.

The invariants themselves live in `eos.vmit.verify.run_full_check` -- Euler,
the free-energy identity, the mean-field self-consistency, the mode closures,
the free-gas limit, the residual gate and causality. This file runs that suite
and then pins the statements a test can make that an invariant cannot: the
conserved-charge conventions, the direction each parameter moves the EoS, and
the boundary between what the solver settles and what it leaves undetermined.
"""
import numpy as np
import pytest

from eos.general.basis import quark_charges, charge_potentials_from_quarks
from eos.general.physics_constants import hc, hc3
from eos.vmit import (
    Parameters, SpeciesFlags, vector_field, bag_pressure,
    solve_beta_eq_neutrinoless, solve_fixed_yc, solve_fixed_yc_ys,
    solve_beta_eq_neutrino_trapped, eos_point,
)
from eos.general.thermodynamics_leptons import photon_thermo
from eos.vmit.verify.run_full_check import run_full_check

#: Three flavours and nothing else. Every check below reads composition or
#: potentials, which no phase-common gas touches.
N = SpeciesFlags()


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def test_verify_suite_passes(par):
    report = run_full_check(par)
    assert report.all_passed, str(report)


def test_strangeness_counts_plus_one_per_s_quark(par):
    """S = +1 per s quark, the opposite of the PDG sign, so mu_S enters mu_s
    with a PLUS: mu_s = mu_B/3 - mu_C/3 + mu_S. Getting this backwards is the
    single most likely place for a sign to be lost in a hybrid construction."""
    r = solve_fixed_yc_ys(par, 0.8, 0.0, 1.0, 10.0, N)
    _, _, n_S = quark_charges(r.n_u, r.n_d, r.n_s)
    assert n_S == pytest.approx(r.n_s)
    assert n_S == pytest.approx(1.0 * 0.8, rel=1e-8)

    mu_B, mu_C, mu_S = charge_potentials_from_quarks(r.mu_u, r.mu_d, r.mu_s)
    assert r.mu_s == pytest.approx(mu_B / 3 - mu_C / 3 + mu_S, rel=1e-12)


def test_mu_S_is_reported_when_strangeness_is_imposed(par):
    """In fixed_YC_YS strangeness is a constraint, not an equilibrium, so
    mu_S is an output of the solve and must reach the caller."""
    r = solve_fixed_yc_ys(par, 0.8, 0.0, 1.0, 10.0, N)
    _, _, mu_S = charge_potentials_from_quarks(r.mu_u, r.mu_d, r.mu_s)
    assert r.mu_S == pytest.approx(mu_S, rel=1e-12)
    assert abs(r.mu_S) > 1.0        # MeV: strangeness is being forced


def test_strangeness_equilibrium_sets_mu_S_to_zero(par):
    """Where strangeness is NOT conserved -- every mode but fixed_YC_YS --
    weak equilibrium s <-> d gives mu_s = mu_d, i.e. mu_S = 0."""
    for r in (solve_beta_eq_neutrinoless(par, 0.8, 10.0, N),
              solve_fixed_yc(par, 0.8, 0.3, 10.0, N),
              solve_beta_eq_neutrino_trapped(par, 0.8, 0.4, 10.0, N)):
        assert r.mu_S == pytest.approx(0.0, abs=1e-8 * abs(r.mu_B))


def test_charge_excludes_leptons(par):
    """Y_C is the charge fraction of strongly-interacting matter only. In a
    charge-neutral mode n_C equals n_e -- a separate, additional condition --
    but n_C itself never counts the electrons."""
    r = solve_beta_eq_neutrinoless(par, 0.8, 10.0, N)
    _, n_C, _ = quark_charges(r.n_u, r.n_d, r.n_s)
    assert n_C == pytest.approx(r.n_e, rel=1e-8)
    assert n_C > 0.0                # quark matter is positively charged


def test_beta_equilibrium_reads_mu_C_plus_mu_e(par):
    """mu_C = mu_p - mu_n fixes the sign, so beta equilibrium is
    mu_C + mu_e = 0 -- here mu_u - mu_d + mu_e = 0."""
    r = solve_beta_eq_neutrinoless(par, 0.8, 10.0, N)
    _, mu_C, _ = charge_potentials_from_quarks(r.mu_u, r.mu_d, r.mu_s)
    assert mu_C + r.mu_e == pytest.approx(0.0, abs=1e-8 * abs(r.mu_B))
    assert r.mu_e > 0.0


def test_the_vector_field_is_what_stiffens_the_eos(par):
    """a is the only interaction that raises the pressure at fixed density,
    and it does so through V = a hbar c sum_q n_q."""
    pressures = []
    for a in (0.0, 0.1, 0.3):
        p = Parameters(name=f"a{a}", a=a, B4=par.B4, m_u=par.m_u,
                       m_d=par.m_d, m_s=par.m_s)
        r = solve_beta_eq_neutrinoless(p, 1.0, 0.0, N)
        assert r.converged
        pressures.append(r.P)
        V = vector_field(r.n_u, r.n_d, r.n_s, p)
        assert V == pytest.approx(a * hc * (r.n_u + r.n_d + r.n_s), rel=1e-12)
    assert pressures[0] < pressures[1] < pressures[2]


def test_the_bag_is_what_makes_the_pressure_negative(par):
    """P_B = -B/(hbar c)^3 is the confining term: raising B lowers P at fixed
    density, and low enough density leaves P negative -- unbound matter."""
    assert bag_pressure(par) == pytest.approx(-par.B / hc3, rel=1e-14)
    soft = solve_beta_eq_neutrinoless(Parameters(name="s", B4=150.0), 0.5, 0.0, N)
    hard = solve_beta_eq_neutrinoless(Parameters(name="h", B4=220.0), 0.5, 0.0, N)
    assert soft.P > hard.P
    assert hard.P < 0.0


def test_strange_quarks_are_suppressed_by_their_mass(par):
    """The s quark carries a current mass of order 100 MeV, so it populates
    only once mu_eff_s clears it: Y_s rises with density and with T."""
    cold_low = solve_beta_eq_neutrinoless(par, 0.45, 0.0, N)
    cold_high = solve_beta_eq_neutrinoless(par, 1.30, 0.0, N)
    hot_low = solve_beta_eq_neutrinoless(par, 0.45, 50.0, N)
    assert cold_low.Y_s < cold_high.Y_s
    assert cold_low.Y_s < hot_low.Y_s


def test_trapped_neutrinos_raise_the_electron_fraction(par):
    """Holding lepton number in the matter, rather than letting neutrinos
    stream away, keeps the matter less charge-asymmetric."""
    free = solve_beta_eq_neutrinoless(par, 0.8, 10.0, N)
    trapped = solve_beta_eq_neutrino_trapped(par, 0.8, 0.4, 10.0, N)
    assert trapped.n_nu > 0.0
    assert trapped.Y_e > free.Y_e


def test_leptonless_phase_is_charged(par):
    """What a mixed-phase construction needs from a pure phase: matter at a
    fixed non-leptonic charge fraction and no leptons at all, so global
    neutrality can be imposed across both phases afterwards."""
    r = solve_fixed_yc(par, 0.8, 0.3, 10.0, N, leptons=False)
    _, n_C, _ = quark_charges(r.n_u, r.n_d, r.n_s)
    assert r.n_e == 0.0
    assert n_C == pytest.approx(0.3 * 0.8, rel=1e-8)


def test_photons_and_leptons_do_not_disturb_the_quark_sector(par):
    """A charge-neutral fixed-Y_C state has the same quark composition
    whether or not the neutralizing electrons are actually included: the
    quark equations never see them."""
    lep = solve_fixed_yc(par, 0.8, 0.3, 10.0, N, leptons=True)
    bare = solve_fixed_yc(par, 0.8, 0.3, 10.0, N, leptons=False)
    for a, b in ((lep.n_u, bare.n_u), (lep.n_d, bare.n_d),
                 (lep.n_s, bare.n_s), (lep.mu_u, bare.mu_u)):
        assert a == pytest.approx(b, rel=1e-8)


def test_the_photon_flag_reaches_the_solver(par):
    """The gap ticket 81 named: before the flags object reached `solver.py`
    the raw solvers carried a photon gas at every value of `photons`, so this
    difference was identically zero. It is exactly one photon gas in P, eps
    and s, and exactly zero in the matter."""
    T = 30.0
    off = solve_beta_eq_neutrinoless(par, 0.8, T, SpeciesFlags(photons=False))
    on = solve_beta_eq_neutrinoless(par, 0.8, T, SpeciesFlags(photons=True))
    gamma = photon_thermo(T)
    assert on.P - off.P == pytest.approx(gamma.P, rel=1e-12)
    assert on.eps - off.eps == pytest.approx(gamma.e, rel=1e-12)
    assert on.s - off.s == pytest.approx(gamma.s, rel=1e-12)
    for a, b in ((on.n_u, off.n_u), (on.n_d, off.n_d), (on.n_s, off.n_s),
                 (on.mu_e, off.mu_e)):
        assert a == b
