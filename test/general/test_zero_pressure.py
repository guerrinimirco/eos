"""The P = 0 locator, driven by callables rather than by a model.

`eos.general.zero_pressure` takes the state as a function of density, which is
what keeps it above every model in the layering (CLAUDE.md section 1). That
also makes it testable without solving anything: a hand-written P(n_B) with a
known root pins the bracket rule and the failure reports exactly, and the
per-model checks in each `verify/` suite then test the models rather than
re-testing this.
"""
import math

import pytest

from eos.general.physics_constants import E_per_A_iron
from eos.general.zero_pressure import ZeroPressurePoint, locate_zero_pressure


def constant_state(P_of_n, E_per_A=900.0, mu_B=900.0, Y_S=0.0, mu_S=0.0):
    """A `point_at` whose pressure is `P_of_n` and whose state is fixed."""
    def point_at(n_B):
        return P_of_n(n_B), E_per_A, mu_B, Y_S, mu_S
    return point_at


def test_locates_a_simple_root():
    """A straight line through zero at 0.4 fm^-3 is found to machine precision."""
    located = locate_zero_pressure(constant_state(lambda n: 100.0 * (n - 0.4)))

    assert located.ok
    assert located.n_B == pytest.approx(0.4, abs=1e-12)
    assert abs(located.P) < 1e-9


def test_takes_the_lowest_rising_crossing():
    """The SURFACE is the first rise through zero, not any later one.

    A self-bound phase whose pressure dips back below zero and rises again --
    a first-order transition inside the branch -- has more than one root, and
    only the lowest is where the matter ends. This is the case a bare two-point
    bracket cannot tell apart, and it is why the locator scans first: it is
    what finds `eos.njl`'s surface at 0.382 fm^-3, which a plain bracket over
    the same interval walks straight past.
    """
    # Roots at 0.3, 0.6 and 0.9. P is negative below 0.3 and rises through
    # it; the crossing at 0.6 FALLS, so it is the top of the mechanically
    # unstable region rather than a surface; 0.9 rises again on the branch
    # above it.
    def P(n):
        return 1000.0 * (n - 0.3) * (n - 0.6) * (n - 0.9)

    assert P(0.2) < 0.0 and P(0.45) > 0.0 and P(0.75) < 0.0

    located = locate_zero_pressure(constant_state(P))

    assert located.ok
    assert located.n_B == pytest.approx(0.3, abs=1e-9)


def test_a_falling_crossing_is_not_a_surface():
    """Pressure that only ever falls through zero has no surface."""
    located = locate_zero_pressure(constant_state(lambda n: 100.0 * (0.4 - n)))

    assert not located.ok
    assert "does not rise through zero" in located.message


def test_no_root_at_all_is_a_status_and_not_an_exception():
    """A parameter set with no self-bound surface is a normal sampler draw.

    CLAUDE.md section 6: non-convergence is a return value at every public
    boundary. A sampler walks into this constantly and must be able to score
    the point and move on.
    """
    located = locate_zero_pressure(constant_state(lambda n: 50.0 + n))

    assert isinstance(located, ZeroPressurePoint)
    assert not located.ok
    assert located.E_per_A == 0.0


def test_a_model_that_never_converges_is_reported():
    """No usable scan point at all still comes back as a status."""
    located = locate_zero_pressure(lambda n_B: None)

    assert not located.ok
    assert "no bracket" in located.message


def test_a_gap_inside_the_bracket_is_reported_not_papered_over():
    """A solve that fails BETWEEN two that succeeded must not fake a root.

    The scan proves a sign change between two densities the model reached; it
    does not prove the model reaches every density between them. `eos.ccdm`'s
    shipped set does exactly this. Feeding the root finder a sentinel pressure
    at the gap would invent a crossing the model never produced, so the gap
    comes back as a status naming the density.
    """
    def point_at(n_B):
        if 0.35 < n_B < 0.65:
            return None
        return 100.0 * (n_B - 0.5), 900.0, 900.0, 0.0, 0.0

    located = locate_zero_pressure(point_at, n_lo=0.1, n_hi=1.0, n_scan=11)

    assert not located.ok
    assert "did not converge" in located.message
    assert not math.isnan(located.E_per_A)


def test_the_identity_uses_the_full_form_not_mu_B_alone():
    """E/A = mu_B + Y_S mu_S, which is not E/A = mu_B when mu_S is nonzero.

    The colour-flavour locked surface of `eos.alphabag` is the real case:
    locking pairs equal densities at unequal masses, so mu_S is about 41 MeV
    there and mu_B alone misses E/A by that much. The numbers below are that
    surface's, measured for the shipped set at Delta0 = 100 MeV.
    """
    E_per_A, mu_B, Y_S, mu_S = 936.5549, 895.8739, 1.0, 40.6810

    full = locate_zero_pressure(constant_state(
        lambda n: 100.0 * (n - 0.36), E_per_A=E_per_A, mu_B=mu_B, Y_S=Y_S,
        mu_S=mu_S))
    assert full.ok
    assert full.identity_error < 1e-6

    # The same surface read through mu_B alone, which is what a helper that
    # dropped the strangeness term would compute.
    assert abs(E_per_A - mu_B) == pytest.approx(40.681, abs=1e-3)


def test_below_iron_is_reported_and_names_no_verdict():
    """`below_iron` is a fact about the number, not a pass or a fail.

    The same True means opposite things on the two arms -- absolutely stable
    strange quark matter on the three-flavour one, an EXCLUDED set on the
    two-flavour one -- so the locator reports it and leaves the reading to the
    caller. No `verify/` suite asserts it.
    """
    stable = locate_zero_pressure(constant_state(
        lambda n: 100.0 * (n - 0.4), E_per_A=831.58))
    excluded = locate_zero_pressure(constant_state(
        lambda n: 100.0 * (n - 0.4), E_per_A=1046.17))

    assert stable.below_iron is True
    assert excluded.below_iron is False
    assert E_per_A_iron == pytest.approx(930.4, abs=0.05)


def test_the_requested_content_and_the_found_content_are_both_carried():
    """`two_flavour` is what was asked for; `Y_S` is what was found.

    They come apart whenever a set's surface sits below the strange quark's
    threshold: a three-flavour REQUEST then returns Y_S = 0 and the
    two-flavour number. `eos.njl`'s shipped set does this at 0.382 fm^-3.
    """
    located = locate_zero_pressure(
        constant_state(lambda n: 100.0 * (n - 0.4), Y_S=0.0),
        two_flavour=False)

    assert located.two_flavour is False
    assert located.Y_S == 0.0
