"""The coupling functionals: the shape, the blend, and the SU(3) vector sector.

These are the pieces every number in the model is built from, so they are
tested against closed forms and limits rather than against solved states --
if one of them is wrong, everything downstream is wrong in a way that is much
harder to read.
"""
import math

import numpy as np
import pytest

from eos.did import (
    ALPHA_IDEAL, Parameters, TAN_THETA_IDEAL, Z_SU6, blend,
    coupling, g8_from_aggregate, shape, su3_vector_ratios,
)
from eos.did.couplings import dblend_dbeta, dblend_dx, dshape_dx


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


# ---------------------------------------------------------------------------
# The density shape
# ---------------------------------------------------------------------------
def test_shape_derivative_matches_finite_difference():
    a, b, c, d = 0.153, 0.80, 3.5, 1.8
    for x in (0.1, 0.5, 1.0, 2.0, 3.5, 6.0):
        h = 1e-6
        numeric = (shape(x + h, a, b, c, d) - shape(x - h, a, b, c, d)) / (2 * h)
        assert dshape_dx(x, a, b, c, d) == pytest.approx(numeric, rel=1e-6)


def test_infinite_c_is_the_exponential_branch_alone():
    """c = infinity removes the high-density plateau, which is what the
    published sigma sector uses: b and d become irrelevant there, and feeding
    inf to tanh would give nan rather than the intended limit."""
    a = 0.164
    for x in (0.2, 1.0, 4.0):
        expected = math.exp(1.0 - ((x + 1.0) / 2.0) ** (2.0 * a))
        assert shape(x, a, 0.0, math.inf, 1.8) == pytest.approx(expected)
        assert shape(x, a, 0.9, math.inf, 99.0) == pytest.approx(expected)
        assert np.isfinite(dshape_dx(x, a, 0.0, math.inf, 1.8))


def test_shape_reaches_its_plateau():
    """Far above the transition the shape is b_M, which is what 'the ratio of
    the high-density coupling to g_0' means."""
    assert shape(50.0, 0.153, 0.80, 3.5, 1.8) == pytest.approx(0.80, abs=1e-9)


# ---------------------------------------------------------------------------
# The isospin blend
# ---------------------------------------------------------------------------
def test_blend_vanishes_in_symmetric_matter_and_at_zero_density():
    """Both are structural: w = 0 at beta = 0 by construction, and the
    tanh(x/e) factor switches the isospin dependence off at zero density,
    which is what keeps Sigma^t (carrying a 1/n_B prefactor) finite there."""
    for x in (0.1, 1.0, 5.0):
        assert blend(x, 0.0) == 0.0
        assert dblend_dbeta(x, 0.0) == 0.0
    for beta in (-1.0, -0.3, 0.5):
        assert blend(0.0, beta) == 0.0
        assert dblend_dbeta(0.0, beta) == 0.0


def test_blend_derivatives_match_finite_differences():
    """Only below x ~ 2: the blend saturates as tanh(3x), so above that its
    x-derivative is ~1e-8 while the difference it is compared against is two
    numbers agreeing to fifteen digits. The analytic form is exact there; the
    finite difference is not."""
    for x, beta in ((0.2, -0.6), (0.5, -1.0), (1.0, 0.4)):
        h = 1e-6
        assert dblend_dx(x, beta) == pytest.approx(
            (blend(x + h, beta) - blend(x - h, beta)) / (2 * h), rel=1e-6)
        assert dblend_dbeta(x, beta) == pytest.approx(
            (blend(x, beta + h) - blend(x, beta - h)) / (2 * h), rel=1e-6)


def test_coupling_interpolates_between_the_two_branches():
    """beta = 0 is the symmetric branch; |beta| = 1 at high density is the
    neutron-matter branch, up to tanh(x/e) which is 1 to 1e-5 by x = 4."""
    args = (0.153, 0.80, 3.5, 1.8)
    g, _, _ = coupling(10.0, 12.0, 4.0, 0.0, *args)
    assert g == pytest.approx(10.0 * shape(4.0, *args))
    g, _, _ = coupling(10.0, 12.0, 4.0, -1.0, *args)
    assert g == pytest.approx(12.0 * shape(4.0, *args), rel=1e-5)


def test_coupling_derivatives_match_finite_differences():
    args = (0.153, 0.80, 3.5, 1.8)
    for x, beta in ((0.5, -0.8), (2.0, -0.3), (4.0, 0.6)):
        h = 1e-6
        g, dg_dx, dg_dbeta = coupling(9.0, 9.5, x, beta, *args)
        num_x = (coupling(9.0, 9.5, x + h, beta, *args)[0]
                 - coupling(9.0, 9.5, x - h, beta, *args)[0]) / (2 * h)
        num_b = (coupling(9.0, 9.5, x, beta + h, *args)[0]
                 - coupling(9.0, 9.5, x, beta - h, *args)[0]) / (2 * h)
        assert dg_dx == pytest.approx(num_x, rel=1e-5)
        assert dg_dbeta == pytest.approx(num_b, rel=1e-5)


# ---------------------------------------------------------------------------
# SU(3) and the aggregated omega-phi strength
# ---------------------------------------------------------------------------
def test_su6_limit():
    """The check that fixes the g_phiXi coefficient: arXiv:2511.15646 Eq. (6)
    prints it with a factor 2 that breaks all four of these ratios."""
    ratios = su3_vector_ratios(Z_SU6, ALPHA_IDEAL, TAN_THETA_IDEAL)
    g_omega_N = ratios["N"][0]
    expected = {"N": (1.0, 0.0),
                "Lambda": (2 / 3, -math.sqrt(2) / 3),
                "Sigma": (2 / 3, -math.sqrt(2) / 3),
                "Xi": (1 / 3, -2 * math.sqrt(2) / 3)}
    for multiplet, (r_omega, r_phi) in expected.items():
        got_omega, got_phi = ratios[multiplet]
        assert got_omega / g_omega_N == pytest.approx(r_omega, abs=1e-14)
        assert got_phi / g_omega_N == pytest.approx(r_phi, abs=1e-14)


def test_aggregate_inversion_round_trips(par):
    """g_8 is recovered from the fitted aggregate, so the two vector couplings
    the model carries always reproduce the number that was actually fitted."""
    for g_tilde in (par.g_tilde_omega_N_S, par.g_tilde_omega_N_N, 9.0, 13.5):
        g8 = g8_from_aggregate(g_tilde, par.z, par.m_omega, par.m_phi)
        A_omega, A_phi = su3_vector_ratios(par.z)["N"]
        g_omega, g_phi = g8 * A_omega, g8 * A_phi
        rebuilt = g_omega * math.sqrt(
            1.0 + ((g_phi / par.m_phi) / (g_omega / par.m_omega)) ** 2)
        assert rebuilt == pytest.approx(g_tilde, rel=1e-13)


def test_nucleon_carries_a_phi_coupling(par):
    """Unlike DD2Y, DID gives the nucleon a phi coupling: at the published z
    it is -5.2, so the phi field is active in nucleonic matter and dropping it
    would change the model rather than switch off a sector."""
    strengths = par.strengths()
    assert strengths[("phi", "N")][0] == pytest.approx(-5.2630, abs=1e-3)


# ---------------------------------------------------------------------------
# The parameter object
# ---------------------------------------------------------------------------
def test_hyperon_branches_are_tied_by_the_nucleon_ratio(par):
    """'The g^{N(0)}_{sigma Y} are in the same proportions to g^{N(0)}_{sigma N}
    as their ISM counterparts' -- so a hyperon carries one fitted number per
    meson, not two."""
    strengths = par.strengths()
    ratio = par.g_sigma_N_N / par.g_sigma_N_S
    for multiplet in ("Lambda", "Sigma", "Xi"):
        g_S, g_N = strengths[("sigma", multiplet)]
        assert g_N == pytest.approx(g_S * ratio, rel=1e-13)
    assert strengths[("rho", "Lambda")] == (0.0, 0.0)


def test_delta_ratios_multiply_both_nucleon_branches(par):
    with_deltas = par.with_deltas(x_sigma=1.1, x_omega=0.9, x_rho=1.2)
    strengths = with_deltas.strengths()
    for meson, ratio in (("sigma", 1.1), ("omega", 0.9), ("rho", 1.2)):
        for branch in (0, 1):
            assert strengths[(meson, "Delta")][branch] == pytest.approx(
                ratio * strengths[(meson, "N")][branch])
    assert strengths[("phi", "Delta")] == (0.0, 0.0)


def test_named_sets(par):
    """DID and DIDY are one parameter set; the hyperons are a species flag."""
    assert Parameters.named("DID") == par
    assert Parameters.named("DIDY") == par
    with pytest.raises(KeyError):
        Parameters.named("DD2")
