"""The cut medium integrals: the four derivative identities, and the surface
term that makes the two pressure forms differ.

These are model physics rather than shared integrals (CLAUDE.md section 7's
carve-out for cutoff-regularized NJL integrals), so they are tested here
rather than with `eos.general`.
"""
import math

import numpy as np
import pytest

from eos.general.pairing import panel_nodes
from eos.njl import Parameters, kinetic_thermo, surface_term

#: (M, mu, T, cutoff), spanning T = 5-50 MeV, cut and uncut.
CASES = ((100.0, 500.0, 20.0, 602.3), (40.0, 590.0, 30.0, 602.3),
         (140.0, 700.0, 5.0, 602.3), (140.0, 700.0, 50.0, 602.3),
         (300.0, 400.0, 10.0, 1.0e6))


def _rule(m, mu, T, cut):
    """One quadrature rule for a whole stencil, so a finite difference does not
    also difference the panel layout."""
    k_F = math.sqrt(mu ** 2 - m ** 2) if abs(mu) > abs(m) else 0.0
    return panel_nodes([k_F] if k_F > 0.0 else [], T, cut)


@pytest.mark.parametrize("m,mu,T,cut", CASES)
def test_euler_relation_per_mode(m, mu, T, cut):
    """eps = -P + mu n + T s, integrand by integrand, so it survives the cut."""
    r = kinetic_thermo(mu, m, T, cut)
    assert r.eps == pytest.approx(-r.P + mu * r.n + T * r.s, rel=1e-12)


@pytest.mark.parametrize("m,mu,T,cut", CASES)
def test_density_is_the_pressure_derivative(m, mu, T, cut):
    """n = dP/dmu."""
    h, rule = 1e-3, _rule(m, mu, T, cut)
    fd = (kinetic_thermo(mu + h, m, T, cut, quadrature=rule).P
          - kinetic_thermo(mu - h, m, T, cut, quadrature=rule).P) / (2 * h)
    assert fd == pytest.approx(kinetic_thermo(mu, m, T, cut,
                                              quadrature=rule).n, rel=1e-8)


@pytest.mark.parametrize("m,mu,T,cut", CASES)
def test_scalar_density_is_minus_the_mass_derivative(m, mu, T, cut):
    """rho_s = -dP/dM."""
    h, rule = 1e-3, _rule(m, mu, T, cut)
    fd = -(kinetic_thermo(mu, m + h, T, cut, quadrature=rule).P
           - kinetic_thermo(mu, m - h, T, cut, quadrature=rule).P) / (2 * h)
    assert fd == pytest.approx(kinetic_thermo(mu, m, T, cut,
                                              quadrature=rule).rho_s, rel=1e-8)


def test_entropy_is_the_temperature_derivative():
    """s = dP/dT, on the cases where a finite difference can resolve it.

    (140, 700, 5) MeV is excluded: there s = 0.275 against P = 1.66e9, ten
    orders of magnitude down, so a central difference of P cannot see it to
    better than a part in 1e4 however exact the integrand is. That case is
    covered by the Euler test above, which needs no differencing.
    """
    for m, mu, T, cut in CASES:
        if T < 10.0:
            continue
        h, rule = 1e-3, _rule(m, mu, T, cut)
        fd = (kinetic_thermo(mu, m, T + h, cut, quadrature=rule).P
              - kinetic_thermo(mu, m, T - h, cut, quadrature=rule).P) / (2 * h)
        assert fd == pytest.approx(kinetic_thermo(mu, m, T, cut,
                                                  quadrature=rule).s, rel=1e-6)


@pytest.mark.parametrize("m,mu,T,cut", CASES[:4])
def test_surface_term_closed_form(m, mu, T, cut):
    """P_log - P_k4 against the boundary term of the integration by parts."""
    r = kinetic_thermo(mu, m, T, cut)
    assert surface_term(mu, m, T, cut) == pytest.approx(r.P - r.P_k4, rel=1e-7)


def test_the_surface_term_is_large_enough_to_matter():
    """0.1% of P at (100, 500, 20) MeV and 40% at (140, 700, 50).

    This is why P comes from the logarithm form. At T = 0 below the cutoff the
    two agree, which is exactly how the error hides until a table is built at
    finite temperature.
    """
    shares = []
    for m, mu, T, cut in CASES[:4]:
        r = kinetic_thermo(mu, m, T, cut)
        shares.append((r.P - r.P_k4) / r.P)
    assert shares[0] == pytest.approx(0.001, abs=0.001)
    assert shares[1] == pytest.approx(0.105, abs=0.005)
    assert shares[3] == pytest.approx(0.399, abs=0.005)


def test_cold_gas_has_no_entropy():
    assert kinetic_thermo(500.0, 100.0, 0.0, 602.3).s == 0.0


def test_uncut_integral_is_insensitive_to_the_cutoff():
    """Below the Fermi surface the medium integral is self-limiting."""
    a = kinetic_thermo(400.0, 300.0, 0.0, 1.0e5)
    b = kinetic_thermo(400.0, 300.0, 0.0, 1.0e6)
    assert a.n == pytest.approx(b.n, rel=1e-12)
    assert a.P == pytest.approx(b.P, rel=1e-12)
