"""The vacuum-fixed block: the closed forms of section 8, and what they buy.

Everything here is arithmetic on the parameter object -- no solve -- so it is
the fastest thing in the suite and the first thing to break if the derived
constants are edited.
"""
import math

import pytest

from eos.ccdm import Parameters, bag_constant, chiral_potential, glue_potential
from eos.ccdm.thermodynamics import PHI_CEIL, chiral_derivatives
from eos.general.physics_constants import hc3


@pytest.mark.parametrize("name, expected, rtol", [
    ("zeta_0", 94.045, 1e-4),
    ("lam", 16.3866, 1e-4),
    ("lam_zeta", 31.4135, 1e-4),
    ("v_zeta2", -4039.3, 1e-4),
    ("C_0", 2.4352e9, 1e-4),
    ("phi_0", 56.25, 1e-10),
])
def test_derived_constants_match_the_specification(name, expected, rtol):
    """Section 8 of docs/ccdm_implementation.md quotes each of these."""
    got = getattr(Parameters.default().derived, name)
    assert got == pytest.approx(expected, rel=rtol)


def test_v_is_the_square_root_of_a_positive_number_and_v_zeta_is_not():
    """v_zeta^2 is NEGATIVE at the baseline m_zeta.

    The strange quartic is convex, explicit breaking dominating, so the
    strange sector does not break chirally on its own in this truncation. An
    implementation storing v_zeta rather than v_zeta^2 would take the square
    root of a negative number; the sign flips only between m_zeta = 1100 and
    1150 MeV, so a test written at a heavier m_zeta would not catch it.
    """
    d = Parameters.default().derived
    assert d.v2 > 0.0
    assert d.v_zeta2 < 0.0
    assert math.sqrt(d.v2) == pytest.approx(86.5265, rel=1e-5)


def test_v_zeta_squared_turns_positive_at_a_heavier_strange_scalar():
    """...and it does flip, between m_zeta = 1100 and 1150 MeV."""
    import dataclasses
    par = Parameters.default()
    assert dataclasses.replace(par, m_zeta=1100.0).derived.v_zeta2 < 0.0
    assert dataclasses.replace(par, m_zeta=1150.0).derived.v_zeta2 > 0.0


def test_both_potentials_vanish_in_the_physical_vacuum():
    """V(sigma_0, zeta_0) = 0 and U(phi_bar = 1) = 0.

    This is what lets Omega be assembled with NO vacuum subtraction, unlike
    the NJL companion where the Dirac sea has to be subtracted from Omega and
    eps alike.
    """
    par = Parameters.default()
    d = par.derived
    assert chiral_potential(par, d.sigma_0, d.zeta_0) == pytest.approx(
        0.0, abs=1e-6 * par.B_g)
    assert glue_potential(par, PHI_CEIL) == pytest.approx(
        0.0, abs=1e-6 * par.B_g)


def test_the_vacuum_is_a_stationary_point_of_V():
    """dV/dsigma and dV/dzeta vanish at (sigma_0, zeta_0).

    The linear explicit-breaking terms are what shift the Mexican-hat minima
    there, so this is the statement that eps_sigma and eps_zeta were derived
    consistently with lambda and v rather than fitted separately.
    """
    par = Parameters.default()
    d = par.derived
    dV_ds, dV_dz = chiral_derivatives(par, d.sigma_0, d.zeta_0)
    assert dV_ds == pytest.approx(0.0, abs=1e-6 * abs(d.eps_sigma))
    assert dV_dz == pytest.approx(0.0, abs=1e-6 * abs(d.eps_zeta))


def test_curvatures_of_V_return_the_scalar_masses():
    """Section 9.1's startup assertion, to better than 0.5 MeV."""
    par = Parameters.default()
    d = par.derived
    h = 1e-3
    V0 = chiral_potential(par, d.sigma_0, d.zeta_0)
    d2s = (chiral_potential(par, d.sigma_0 + h, d.zeta_0) - 2 * V0
           + chiral_potential(par, d.sigma_0 - h, d.zeta_0)) / h ** 2
    d2z = (chiral_potential(par, d.sigma_0, d.zeta_0 + h) - 2 * V0
           + chiral_potential(par, d.sigma_0, d.zeta_0 - h)) / h ** 2
    assert math.sqrt(d2s) == pytest.approx(par.m_sigma, abs=0.5)
    assert math.sqrt(d2z) == pytest.approx(par.m_zeta, abs=0.5)


def test_the_bag_constant_is_derived_and_the_chiral_part_is_the_larger():
    """B_eff = (239.7 MeV)^4 = 429 MeV/fm^3, with B_chi > B_g.

    Quoting B_g alone as "the bag constant" of this model is wrong by a factor
    of six in energy density, which is the number this test exists to pin.
    """
    par = Parameters.default()
    B_eff = bag_constant(par)
    B_chi = B_eff - par.B_g
    assert B_eff / hc3 == pytest.approx(429.4, rel=1e-3)
    assert B_eff ** 0.25 == pytest.approx(239.66, rel=1e-4)
    assert B_chi ** 0.25 == pytest.approx(229.89, rel=1e-4)
    assert B_chi > par.B_g


def test_p_is_free_above_zero_and_q_is_restricted():
    """The structural choices: p is a knob, q is a two-valued declaration.

    p > 0 is the whole constraint -- p <= 0 does not close the dielectric at
    the vacuum dilaton, which is the confinement mechanism itself. The derived
    constants do not read p (phi_0 comes from U'' alone), so nothing downstream
    of the parameter object was built for p = 1 in particular.
    """
    import dataclasses
    par = Parameters.default()
    assert dataclasses.replace(par, p=2).p == 2
    assert dataclasses.replace(par, p=2).derived == par.derived
    with pytest.raises(ValueError):
        dataclasses.replace(par, p=0.0)
    with pytest.raises(ValueError):
        dataclasses.replace(par, p=-1.0)
    with pytest.raises(ValueError):
        dataclasses.replace(par, q=4)


def test_published_sets_are_reachable_by_name():
    for name in ("baseline", "novector", "dressed", "stiff"):
        assert isinstance(Parameters.named(name), Parameters)
    with pytest.raises(KeyError):
        Parameters.named("nonexistent")
