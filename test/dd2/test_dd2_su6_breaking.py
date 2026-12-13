"""The nine SU(6)-breaking factors on the hyperon vector couplings.

CLAUDE.md section 6: SU(6) spin-flavour symmetry is a quark-model assumption,
not a measurement, so the ratios it fixes are parameters with SU(6) as the
default rather than numbers in a source file. DD2Y leaves every factor at 1
(Fortin, Oertel & Providencia, PASA 35 (2018) e044, Table 1), so this checks
that 1 IS SU(6) bit-for-bit, and that the scalar inversion follows a rescaled
vector coupling at fixed potential depth.
"""
import math
from dataclasses import replace

import pytest

from eos.dd2.parameters import Parameters
from eos.dd2.couplings import SU6_HYPERON, MULTIPLET
from eos.dd2.nmp import from_hyperon_potentials
from eos.dd2.solver import solve_snm

_S2 = math.sqrt(2.0)

#: Fortin et al. 2018, Table 1, DD2Y row: R_MY = g_MY/g_MN (phi over g_omegaN).
DD2Y_TABLE_1 = {
    "Lambda": (2 / 3, 0.0, -_S2 / 3),
    "Sigma-": (2 / 3, 2.0, -_S2 / 3),
    "Xi-": (1 / 3, 1.0, -2 * _S2 / 3),
}


def test_dd2y_leaves_every_factor_at_one_and_one_is_su6():
    par = Parameters.named("DD2Y")
    for multiplet, y in par.su6_breaking.items():
        assert y == (1.0, 1.0, 1.0)
    coupling = par.hyperon_coupling_map
    for name, su6 in SU6_HYPERON.items():
        _, _, x_omega, x_rho, x_phi = coupling[name]
        assert x_omega == su6["x_omega"]
        assert x_rho == su6["x_rho"]
        assert x_phi == su6["phi_over_omegaN"]
    for name, expected in DD2Y_TABLE_1.items():
        assert coupling[name][2:] == pytest.approx(expected, abs=1e-2)


def test_the_factors_are_named_fields_a_sampler_can_vary():
    """Nine names, not a dict and not a single scalar: the shipped breaking
    pattern scales omega and phi while leaving rho alone."""
    par = replace(Parameters.named("DD2Y"),
                  y_omega_Lambda=1.5, y_phi_Lambda=1.5, y_omega_Xi=1.875)
    coupling = par.hyperon_coupling_map
    assert coupling["Lambda"][2] == pytest.approx(1.0, rel=1e-14)   # 1.5 x 2/3
    assert coupling["Lambda"][3] == 0.0                             # rho at SU(6)
    assert coupling["Lambda"][4] == pytest.approx(1.5 * -_S2 / 3, rel=1e-14)
    assert coupling["Xi-"][2] == pytest.approx(0.625, rel=1e-14)
    assert coupling["Xi-"][4] == pytest.approx(-2 * _S2 / 3, rel=1e-14)  # phi left


def U_Y(par, name):
    """U_Y = -Gamma_sigmaY sigma + Gamma_omegaY omega0 + Sigma^R at n_sat."""
    sat = solve_snm(par, par.n_sat)
    Gs, Gw, _, _, _, _ = par.couplings_at(par.n_sat)
    _, x_sigma, x_omega, _, _ = par.hyperon_coupling_map[name]
    return (-x_sigma * Gs * sat.matter.fields["sigma"]
            + x_omega * Gw * sat.matter.fields["omega0"] + sat.matter.Sigma_R)


def test_rescaling_moves_gamma_omega_and_the_scalar_follows_at_fixed_depth():
    su6 = from_hyperon_potentials(U_Lambda=-30.0)
    broken = from_hyperon_potentials(
        U_Lambda=-30.0,
        base=replace(Parameters.default(), y_omega_Lambda=1.5,
                     y_phi_Lambda=1.5))

    x_omega_su6 = su6.hyperon_coupling_map["Lambda"][2]
    x_omega_broken = broken.hyperon_coupling_map["Lambda"][2]
    assert x_omega_broken == pytest.approx(1.5 * x_omega_su6, rel=1e-14)

    x_sigma_su6 = su6.hyperon_coupling_map["Lambda"][1]
    x_sigma_broken = broken.hyperon_coupling_map["Lambda"][1]
    assert x_sigma_broken > x_sigma_su6
    assert U_Y(su6, "Lambda") == pytest.approx(-30.0, abs=1e-9)
    assert U_Y(broken, "Lambda") == pytest.approx(-30.0, abs=1e-9)

    # rescaling a finished set does NOT hold the depth, which is why the
    # inversion runs after the rescaling and the two are one call
    naive = replace(su6, y_omega_Lambda=1.5, y_phi_Lambda=1.5)
    assert U_Y(naive, "Lambda") > -30.0 + 1.0


def test_zero_phi_factors_are_the_no_phi_statement():
    par_y = Parameters.named("DD2Y")
    assert par_y.has_phi_coupling
    off = replace(par_y, y_phi_Lambda=0.0, y_phi_Sigma=0.0, y_phi_Xi=0.0)
    assert not off.has_phi_coupling
    assert all(row[4] == 0.0 for row in off.hyperon_coupling_map.values())


def test_delta_ratios_are_free_variables_with_no_factors():
    """The Delta sector takes no SU(6) factors: its three ratios are free."""
    par = replace(Parameters.default(), x_Delta_sigma=1.2,
                  x_Delta_omega=1.1, x_Delta_rho=0.9)
    assert (par.x_Delta_sigma, par.x_Delta_omega, par.x_Delta_rho) == (1.2, 1.1, 0.9)
    assert not any(name.startswith("Delta") for name in MULTIPLET)
