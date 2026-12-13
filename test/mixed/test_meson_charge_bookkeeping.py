"""A thermal meson gas carries charge and strangeness, and must be counted.

CLAUDE.md section 2: Y_C and Y_S are the TOTAL non-leptonic fractions,
including the pi/K gas, not the baryon fractions. The gas is therefore part of
neutrality, of the fixed-Y_C condition and of the mixed-phase charge
residuals -- not only of eps, P and s.

This is worth pinning because the two readings coincide at T = 0 and diverge
quietly as the gas populates: at T = 40 MeV the pions carry about 15% of the
non-leptonic charge. A comment in `adapters.py` once claimed the adapter treated
the gas as a spectator; it did not, but nothing tested it either way.
"""
import pytest

from eos.dd2 import Parameters, SpeciesFlags, solve
from eos.dd2.thermodynamics import build_matter_ctx, meson_charges_nat
from eos.dd2.solver import warm_start
from eos.dd2.species import hadronic_charges
from eos.general.physics_constants import hc3
from eos.mixed.adapters import _dd2_frozen_block
from eos.mixed.adapters import hadronic_phase


@pytest.fixture(scope="module")
def setup():
    par = Parameters.named("DD2Y")
    flags = SpeciesFlags(hyperons=True, muons=True,
                         thermal_mesons=True)
    return par, flags


def meson_charge_density(par, flags, point, n_B, T):
    """(n_C, n_S) of the thermal gas alone at a solved point [fm^-3]."""
    ctx = build_matter_ctx(par, n_B, flags, T=T)
    ctx.nB_nat = n_B * hc3
    mu_C = -point.leptons.mu_e                  # beta equilibrium: mu_C + mu_e = 0
    n_C, n_S = meson_charges_nat(ctx, mu_C, point.matter.mu_S, point.matter.fields["omega0"],
                                 point.matter.fields["rho0"])
    return n_C / hc3, n_S / hc3


def test_the_gas_carries_a_sizeable_share_of_the_charge(setup):
    """If it did not, none of the rest of this file would matter."""
    par, flags = setup
    point = solve(par, 0.4, flags, T=40.0, charge_mode="neutral")
    n_C_meson, _ = meson_charge_density(par, flags, point, 0.4, 40.0)
    _, n_C_baryon, _ = hadronic_charges(flags, point.matter.densities)
    assert abs(n_C_meson / n_C_baryon) > 0.10


def test_eos_point_reports_the_total_not_the_baryon_fractions(setup):
    par, flags = setup
    point = solve(par, 0.4, flags, T=40.0, charge_mode="neutral")
    n_B_b, n_C_b, n_S_b = hadronic_charges(flags, point.matter.densities)
    n_C_meson, n_S_meson = meson_charge_density(par, flags, point, 0.4, 40.0)

    assert point.matter.Y_C == pytest.approx((n_C_b + n_C_meson) / n_B_b, rel=1e-8)
    assert point.matter.Y_S == pytest.approx((n_S_b + n_S_meson) / n_B_b, rel=1e-8)
    # and they really are different numbers
    assert point.matter.Y_C != pytest.approx(n_C_b / n_B_b, rel=1e-3)


def test_at_T_zero_the_two_readings_coincide(setup):
    """No gas, no difference -- which is why this went unnoticed."""
    par, flags = setup
    point = solve(par, 0.4, flags, T=0.0, charge_mode="neutral")
    n_B_b, n_C_b, n_S_b = hadronic_charges(flags, point.matter.densities)
    assert point.matter.Y_C == pytest.approx(n_C_b / n_B_b, rel=1e-12)
    assert point.matter.Y_S == pytest.approx(n_S_b / n_B_b, rel=1e-12)


def test_phase_adapter_counts_the_gas(setup):
    """The mixed engine's charge residuals read n_C and n_S off PhaseThermo,
    so the gas has to be in them there too."""
    par, flags = setup
    T = 40.0
    th = hadronic_phase(par, flags, 1200.0, -80.0, 20.0, T=T, n_B_guess=0.4)
    n_B_b, n_C_b, n_S_b = hadronic_charges(flags, th.densities)
    # The adapter's totals exceed the baryon sums by exactly the gas, whose
    # sign here is negative for charge and positive for strangeness.
    assert th.n_C != pytest.approx(n_C_b, rel=1e-3)
    assert th.n_S != pytest.approx(n_S_b, rel=1e-4)
    assert th.n_B == pytest.approx(n_B_b, rel=1e-10)   # mesons carry no B


@pytest.mark.parametrize("T", [0.0, 20.0, 40.0, 60.0])
def test_freezing_at_unit_scale_is_a_fixed_point(setup, T):
    """The identity behind the frozen sound speed.

    `sound_speed_frozen_hadronic` re-solves the state at Y_C and Y_S held and
    the density scaled. At scale = 1 that must return the state it started
    from -- otherwise the derivative is being taken about a different point
    than the one asked about. It holds only if the fractions frozen are the
    totals: freezing the baryon fractions instead lands 0.6% off in P at
    T = 40 MeV, because the fixed-Y_C condition it feeds is stated on the
    total.
    """
    par, flags = setup
    # n_B = 0.3, Y_C = 0.15 rather than 0.4 / 0.08: the ideal pion gas is
    # Bose-condensed at the latter (|mu*|/m = 1.09 at T = 20) and the solve now
    # refuses that state, since mu*_pi- = mu_e + Gamma_rho rho0 runs past m_pi
    # in matter this neutron-rich. Here the ratio stays near 0.78 at every T
    # below, so the gas is populated -- which is what this identity needs --
    # without leaving the model's domain.
    point = solve(par, 0.3, flags, T=T, charge_mode="fixed", Y_C=0.15,
                        strange_mode="fixed", Y_S=0.1, yc_leptons=False)
    x0 = warm_start(point, flags.hyperons and par.has_phi_coupling,
                          has_muS=flags.has_strange_baryons)
    P, eps, _ = _dd2_frozen_block(par, flags, point.n_B, point.matter.Y_C, point.matter.Y_S,
                                T, x0=x0)
    assert P == pytest.approx(point.P, rel=1e-12)
    assert eps == pytest.approx(point.eps, rel=1e-12)
