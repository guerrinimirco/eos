"""Z_sat, the fourth density derivative of E/A, reported analytically.

What must hold: every new closed form -- the fourth derivative of the
Typel-Wolter coupling, the third partials of n_s, and mu''' from the gap
equation differentiated a third time -- is the limit of a central difference
of the closed form one order below it, which is already tested; DD2's own
Z_sat stays where it was first measured; and the inversion's prediction is the
forward map of the couplings it returned.

Tolerances measured on python.org 3.14.2 / numpy 2.3.5 / scipy 1.17.0, each
stated where it is used, with one to two orders of margin.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, compute_nmp, invert_nmp
from eos.dd2.couplings import (derived_a, derived_d, rational_d3f,
                               rational_d4f)
from eos.dd2.nmp import _ns_partials, snm_derivatives


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def test_fourth_derivative_of_the_coupling():
    """rational_d4f against Richardson(h, h/2) of a central difference of
    rational_d3f. Richardson rather than one difference because f'''' crosses
    zero twice (1 - 10w + 5w^2), where a plain h^2 error swamps any relative
    tolerance. Measured worst gap 1.6e-09 absolute on values up to ~160.
    """
    rng = np.random.default_rng(7)

    def d(x, h, *shape):
        return (rational_d3f(x + h, *shape) - rational_d3f(x - h, *shape)) / (2 * h)

    for _ in range(200):
        b, c = rng.uniform(0.05, 3.0), rng.uniform(0.1, 3.0)
        dd = derived_d(c)
        shape = (derived_a(b, c, dd), b, c, dd)
        for x in (0.2, 1.0, 2.5, 6.0):
            h = 1e-3
            richardson = (4 * d(x, h / 2, *shape) - d(x, h, *shape)) / 3
            assert rational_d4f(x, *shape) == pytest.approx(
                richardson, rel=1e-7, abs=1e-8)


@pytest.mark.parametrize("m, kF", [(600.0, 260.0), (400.0, 330.0),
                                   (850.0, 150.0)])
def test_third_partials_of_the_scalar_density(m, kF):
    """(ns_mmm, ns_mmk, ns_mkk, ns_kkk) against differences of the second
    partials. Worst measured relative gap 1.7e-9 at e = 1e-3 MeV."""
    third = _ns_partials(m, kF, third=True)[6:]
    e = 1e-3

    def d_m(i):
        return (_ns_partials(m + e, kF)[i] - _ns_partials(m - e, kF)[i]) / (2 * e)

    def d_k(i):
        return (_ns_partials(m, kF + e)[i] - _ns_partials(m, kF - e)[i]) / (2 * e)

    # ns_mm -> mmm and mmk; ns_mk -> mkk; ns_kk -> kkk
    for value, fd in zip(third, (d_m(3), d_k(3), d_k(4), d_k(5))):
        assert value == pytest.approx(fd, rel=1e-7)


def _mus(par, n):
    """(mu', mu'', mu''') [fm units] read back from the K, Q and Z rows.

    The rows are 9 n mu', 27 n (n mu'' - 3 mu') and
    81 n (n^2 mu''' - 4 n mu'' + 12 mu') at ANY n, so the chain inverts
    exactly; only at P = 0 are they the saturation parameters.
    """
    s = snm_derivatives(par, n)
    m1 = s["K_sat"] / (9 * n)
    m2 = (s["Q_sat"] / (27 * n) + 3 * m1) / n
    m3 = (s["Z_sat"] / (81 * n) + 4 * n * m2 - 12 * m1) / n ** 2
    return m1, m2, m3


@pytest.mark.parametrize("n", [0.08, 0.149077, 0.3, 0.5])
def test_mu_third_derivative_is_the_limit_of_mu_second(par, n):
    """mu''' against Richardson(h, h/2) of a central difference of mu''.

    Measured relative gap 7e-9 at 0.08 fm^-3 (the worst), 5e-10 at
    saturation, 1e-11 at 0.5 -- against a stencil scatter of 1e-4 to 6e-6, so
    the closed form sits well inside what the stencil can resolve.
    """
    def d(h):
        return (_mus(par, n + h)[1] - _mus(par, n - h)[1]) / (2 * h)

    h = 1e-3
    richardson = (4 * d(h / 2) - d(h)) / 3
    assert _mus(par, n)[2] == pytest.approx(richardson, rel=1e-7)


def test_published_Z_sat(par):
    """DD2's published couplings give Z_sat = 5232.9493 MeV.

    First measured before the closed form existed, as a Richardson difference
    of the analytic (E/A)''' -- 5232.95 +- 1.1 -- and the closed form lands on
    it. The fourth finite difference of E/A this replaces said 4547 with a
    spread of 4.8e+04.
    """
    assert compute_nmp(par)["Z_sat"] == pytest.approx(5232.949303864592,
                                                       rel=1e-9)


@pytest.mark.parametrize("impose_Q_sat", [False, True])
def test_inversion_predicts_Z_sat_as_its_forward_map(par, impose_Q_sat):
    """status.predictions["Z_sat"] is compute_nmp of the returned couplings.

    Both closures leave Z_sat free, so it is a prediction in either. Measured
    gap 2e-9 MeV on a value of ~5000.
    """
    nmp = compute_nmp(par)
    inv, status = invert_nmp(nmp, impose_Q_sat=impose_Q_sat)
    assert status.ok
    assert status.predictions["Z_sat"] == pytest.approx(
        compute_nmp(inv)["Z_sat"], abs=1e-6)
