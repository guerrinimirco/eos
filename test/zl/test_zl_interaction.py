"""The ZL interaction: what the functional says, and what follows from it.

The invariants themselves live in `eos.zl.verify.run_full_check` -- Euler, the
free-energy identity, the mu_Hv = dV/dn and P_int Legendre identities, the
mode closures, the free-gas limit, isospin symmetry, the residual gate and
causality. This file runs that suite and then pins the statements a test can
make that an invariant cannot: which parameter moves which nuclear-matter
quantity, and the reading of the functional that is easy to get backwards.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

from eos.zl import (
    Parameters, SpeciesFlags, interaction_energy, interaction_potentials,
    interaction_pressure, solve_fixed_yc, thermo_from_n,
)
from eos.zl.verify.run_full_check import run_full_check


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def test_verify_suite_passes(par):
    report = run_full_check(par)
    assert report.all_passed, str(report)


def energy_per_baryon(par, n_B, Y_C, T=0.0):
    """E/A - m of cold matter at a fixed composition."""
    return thermo_from_n((1.0 - Y_C) * n_B, Y_C * n_B, T, par).e / n_B - par.m_n


def test_symmetry_energy_takes_both_brackets(par):
    """E_sym's potential part is (a1-a0) u + b1 u^g1 - b0 u^g, NOT a1 + b1.

    The a0/b0 term is a proton-neutron CROSS interaction -- it is proportional
    to 4 n_p n_n = n_B^2 (1 - delta^2), so it contributes -(a0 u + b0 u^g) to
    the delta^2 coefficient. Reading a1 + b1 as the potential symmetry energy
    gives -18.72 MeV for the published set, which with the kinetic gas would
    put E_sym near -6 MeV; the correct reading gives +19.07 and E_sym near 31.
    """
    n0 = par.n0
    wrong = par.a1 + par.b1
    right = (par.a1 - par.a0) + par.b1 - par.b0
    assert wrong == pytest.approx(-18.72, abs=1e-2)
    assert right == pytest.approx(19.07, abs=1e-2)

    # The functional itself, read at u = 1 as the delta^2 curvature of V/n_B.
    d = 1e-4
    def V_per_baryon(delta):
        n_p, n_n = 0.5 * n0 * (1 - delta), 0.5 * n0 * (1 + delta)
        return interaction_energy(n_p, n_n, par) / n0
    curvature = (V_per_baryon(d) - 2 * V_per_baryon(0.0)
                 + V_per_baryon(-d)) / d**2
    assert 0.5 * curvature == pytest.approx(right, rel=1e-6)


def test_nuclear_matter_parameters(par):
    """The published set saturates where zl.tex says it does.

    n_sat is the P = 0 root of cold symmetric matter and is NOT the n0 of the
    functional: they differ by 0.3%, and quoting E_sat at n0 rather than at
    n_sat is a systematic error of the same size.
    """
    n_sat = brentq(lambda n: thermo_from_n(0.5 * n, 0.5 * n, 0.0, par).P,
                   0.10, 0.25,
                   xtol=1e-12)
    assert n_sat == pytest.approx(0.15951, abs=1e-4)
    assert (par.n0 - n_sat) / par.n0 == pytest.approx(0.0031, abs=2e-4)

    E_sat = energy_per_baryon(par, n_sat, 0.5)
    assert E_sat == pytest.approx(-16.00, abs=0.02)

    h = 1e-3
    K_sat = 9 * n_sat**2 * (
        energy_per_baryon(par, n_sat + h, 0.5)
        - 2 * energy_per_baryon(par, n_sat, 0.5)
        + energy_per_baryon(par, n_sat - h, 0.5)) / h**2
    assert K_sat == pytest.approx(250.2, abs=0.5)

    def E_sym(n_B):
        d = 1e-3
        return 0.5 * (energy_per_baryon(par, n_B, 0.5 * (1 - d))
                      - 2 * energy_per_baryon(par, n_B, 0.5)
                      + energy_per_baryon(par, n_B, 0.5 * (1 + d))) / d**2
    assert E_sym(n_sat) == pytest.approx(30.85, abs=0.05)
    L_sym = 3 * n_sat * (E_sym(n_sat + h) - E_sym(n_sat - h)) / (2 * h)
    assert L_sym == pytest.approx(41.26, abs=0.1)


def test_interaction_pressure_is_not_the_interaction_energy(par):
    """P_int carries gamma, gamma1 on the power-law pieces and V does not.

    Equal values would mean V had been differentiated as if it were linear in
    the density, which is the classic slip in a density-dependent functional
    and moves the pressure by tens of MeV/fm^3 at twice saturation.
    """
    n_p, n_n = 0.1, 0.3
    V = interaction_energy(n_p, n_n, par)
    P_int = interaction_pressure(n_p, n_n, par)
    assert abs(P_int - V) > 10.0

    # ... and the difference is exactly the Legendre transform.
    mu_Hv_p, mu_Hv_n = interaction_potentials(n_p, n_n, par)
    assert P_int == pytest.approx(n_p * mu_Hv_p + n_n * mu_Hv_n - V, rel=1e-12)


def test_interaction_vanishes_at_zero_density(par):
    """The powers of u = n_B/n0 are singular at n_B = 0 for gamma < 2, so the
    functional is floored rather than evaluated there; every piece must return
    a clean zero rather than a nan."""
    for f in (interaction_energy, interaction_pressure):
        assert f(0.0, 0.0, par) == 0.0
    assert interaction_potentials(0.0, 0.0, par) == (0.0, 0.0)


def test_pure_neutron_matter_has_no_cross_term(par):
    """With n_p = 0 the 4 n_p n_n bracket drops out entirely, so the a0/b0
    parameters cannot move pure neutron matter except through the powers of
    n_B they share with the isovector term."""
    n_B = 0.32
    stiff = Parameters(**{**par.__dict__, "a0": par.a0 * 2, "b0": par.b0 * 2})
    ref = interaction_energy(0.0, n_B, par)
    assert interaction_energy(0.0, n_B, stiff) == pytest.approx(ref, rel=1e-14)
    # while symmetric matter moves a lot.
    assert interaction_energy(n_B / 2, n_B / 2, stiff) != pytest.approx(
        interaction_energy(n_B / 2, n_B / 2, par), rel=1e-3)


def test_charged_matter_is_charged(par):
    """leptons=False leaves n_C = Y_C n_B with no electrons to cancel it.

    This is what a mixed-phase construction consumes per pure phase, and Y_C
    stays the NON-leptonic charge fraction in both flavours: neutrality is a
    separate condition, not part of the definition of Y_C.
    """
    N = SpeciesFlags()
    charged = solve_fixed_yc(par, 0.32, 0.3, N, 10.0, leptons=False)
    neutral = solve_fixed_yc(par, 0.32, 0.3, N, 10.0, leptons=True)
    assert charged.converged and neutral.converged
    assert charged.n_e == 0.0
    assert neutral.n_e == pytest.approx(neutral.n_p, rel=1e-6)
    assert charged.n_p == pytest.approx(neutral.n_p, rel=1e-12)
    # The matter itself is identical; only the lepton gas differs.
    assert charged.mu_p == pytest.approx(neutral.mu_p, rel=1e-8)
    assert charged.P < neutral.P
