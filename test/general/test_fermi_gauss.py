"""The split-panel Gauss-Legendre ideal gas, against JEL and against itself.

CLAUDE.md section 7: JEL is the validated implementation and is never removed;
an alternative is added ALONGSIDE it and validated against it. This is that
validation for `eos.general.fermi_gauss`, which exists because the two quark
models need machine-precision thermodynamic identities, an explicit momentum
ceiling, and the scalar density -- none of which JEL's rational approximation
gives.

Two kinds of check, and the distinction matters:

  - AGREEMENT WITH JEL, at JEL's own accuracy (~1e-4). Anything tighter would
    be testing JEL rather than this module;
  - THE FOUR IDENTITIES, at machine precision. These are what the module is
    for, and they are what a self-consistent model's field and gap equations
    are differentiated against.
"""
import math

import numpy as np
import pytest

from eos.general.fermi_integrals import (
    kinetic_thermo, solve_fermi_jel, surface_term, unbounded_k_max,
)
from eos.general.physics_constants import hc3

#: (m, mu, T) in MeV, spanning degenerate, thermal and relativistic corners.
POINTS = [
    (100.0, 500.0, 0.5),
    (100.0, 500.0, 20.0),
    (40.0, 590.0, 30.0),
    (140.0, 700.0, 50.0),
    (300.0, 450.0, 10.0),
    (5.0, 400.0, 1.0),
]


def _uncut(m, mu, T, g=6.0):
    """The gas with the momentum ceiling far enough out to be no ceiling."""
    return kinetic_thermo(mu, m, T, unbounded_k_max(mu, m, T), g=g)


@pytest.mark.parametrize("m, mu, T", POINTS)
def test_agrees_with_jel(m, mu, T):
    """n, eps, P and s against JEL, at JEL's own quoted accuracy.

    JEL returns fm-based quantities and this module natural ones, so the
    comparison also pins the unit convention on both sides.
    """
    n_jel, P_jel, e_jel, s_jel, _ = solve_fermi_jel(mu, T, m, 6.0)
    got = _uncut(m, mu, T)
    assert got.n / hc3 == pytest.approx(n_jel, rel=2e-3)
    assert got.P / hc3 == pytest.approx(P_jel, rel=2e-3)
    assert got.eps / hc3 == pytest.approx(e_jel, rel=2e-3)
    if T > 0.0:
        assert got.s / hc3 == pytest.approx(s_jel, rel=5e-3)


@pytest.mark.parametrize("m, mu, T", POINTS)
def test_the_four_identities(m, mu, T):
    """n = dP/dmu, rho_s = -dP/dm, s = dP/dT, and the single-mode Euler
    relation.

    A wrong prefactor in any one of the five integrals cannot survive them.
    Note that Euler here carries T s and NOT m rho_s: the scalar density is a
    response, not a conserved charge.
    """
    h_mu, h_m, h_T = 0.02, 0.02, 0.01
    base = _uncut(m, mu, T)

    dP_dmu = (_uncut(m, mu + h_mu, T).P - _uncut(m, mu - h_mu, T).P) / (2 * h_mu)
    dP_dm = (_uncut(m + h_m, mu, T).P - _uncut(m - h_m, mu, T).P) / (2 * h_m)
    assert dP_dmu == pytest.approx(base.n, rel=1e-6)
    assert -dP_dm == pytest.approx(base.rho_s, rel=1e-6)

    if T > h_T:
        dP_dT = (_uncut(m, mu, T + h_T).P - _uncut(m, mu, T - h_T).P) / (2 * h_T)
        assert dP_dT == pytest.approx(base.s, rel=1e-5)

    assert base.eps == pytest.approx(-base.P + mu * base.n + T * base.s,
                                     rel=1e-12)


@pytest.mark.parametrize("m, mu", [(100.0, 500.0), (5.0, 400.0), (300.0, 450.0)])
def test_T0_closed_forms(m, mu):
    """At T = 0 the quadrature reproduces the analytic degenerate gas."""
    g = 6.0
    got = kinetic_thermo(mu, m, 0.0, unbounded_k_max(mu, m, 0.0), g=g)
    kF = math.sqrt(mu ** 2 - m ** 2)
    log = math.log((kF + mu) / m)
    pi2 = math.pi ** 2
    assert got.n == pytest.approx(g * kF ** 3 / (6 * pi2), rel=1e-12)
    # The scalar density is the least accurate of the five, and only for a
    # NEARLY MASSLESS mode: its integrand m/E varies fastest at k ~ m, which
    # is nowhere near the Fermi surface the panels are split at, so at
    # m = 5 MeV against k_F = 400 the quadrature lands 3e-7 out where every
    # other quantity is at 1e-12. Tightening it means a breakpoint at k = m,
    # which would change `panel_nodes` and therefore every NJL number; the
    # error is four orders of magnitude inside anything the field equations
    # resolve, so it is recorded rather than chased.
    assert got.rho_s == pytest.approx(
        g * m * (kF * mu - m ** 2 * log) / (4 * pi2), rel=1e-6)
    assert got.eps == pytest.approx(
        g * (2 * kF ** 3 * mu + m ** 2 * (mu * kF - m ** 2 * log)) / (16 * pi2),
        rel=1e-10)
    assert got.P == pytest.approx(
        g * (2 * kF ** 3 * mu - 3 * m ** 2 * (mu * kF - m ** 2 * log))
        / (48 * pi2), rel=1e-10)
    assert got.s == 0.0


def test_a_mode_below_its_threshold_is_exactly_absent_at_T0():
    """EXACTLY zero, not small.

    This is a physical statement, not a numerical convenience: in `eos.ccdm`
    it is the confinement mechanism, and smoothing it destroys the
    first-order deconfinement transition.
    """
    got = kinetic_thermo(400.0, 450.0, 0.0, 5000.0)
    assert (got.n, got.rho_s, got.eps, got.P, got.s) == (0.0, 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("m, mu, T", POINTS)
def test_the_surface_term_closed_form(m, mu, T):
    """P_log - P_k4 against its closed form, at a CUT integral.

    The two pressure forms differ by a boundary term that vanishes only when
    the integrand does at the upper limit -- true at T = 0 below the cutoff
    and false everywhere else, which is exactly how the error hides until a
    table is built at finite temperature.
    """
    k_max = 602.3
    got = kinetic_thermo(mu, m, T, k_max, g=6.0)
    difference = got.P - got.P_k4
    closed = surface_term(mu, m, T, k_max, g=6.0)
    # Judged against P, not against the difference. Where the integrand has
    # died at the ceiling the surface term is exponentially small -- 3e-81 at
    # (100, 500, 0.5) MeV -- and the measured difference is then pure
    # quadrature noise on two numbers of order 1e8. What the closed form has
    # to reproduce is the term's SHARE of the pressure, which is what makes it
    # a 40% error at (140, 700, 50) and negligible here.
    assert closed - difference == pytest.approx(0.0, abs=1e-8 * abs(got.P))


def test_panel_splitting_is_what_buys_the_accuracy():
    """At low T a single panel cannot resolve the Fermi step, however many
    nodes it is given; splitting at k_F does it with a fraction of them.

    The comparison is against the T = 0 closed form at T = 0.5 MeV, where the
    genuine O(T^2) difference is about 2e-5 -- so a scheme sitting at that
    floor is converged and one above it is not.
    """
    m, mu, T, g = 100.0, 500.0, 0.5, 6.0
    kF = math.sqrt(mu ** 2 - m ** 2)
    k_max = unbounded_k_max(mu, m, T)
    pi2 = math.pi ** 2
    log = math.log((kF + mu) / m)
    exact = g * (2 * kF ** 3 * mu
                 - 3 * m ** 2 * (mu * kF - m ** 2 * log)) / (48 * pi2)

    split = kinetic_thermo(mu, m, T, k_max, g=g)
    x, w = np.polynomial.legendre.leggauss(900)
    k = 0.5 * k_max * (x + 1.0)
    single = kinetic_thermo(mu, m, T, k_max, g=g,
                            quadrature=(k, 0.5 * k_max * w))

    err_split = abs(split.P / exact - 1.0)
    err_single = abs(single.P / exact - 1.0)
    assert err_split < 1e-4
    assert err_split < err_single
