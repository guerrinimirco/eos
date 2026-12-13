"""The vector coupling, its effective exponent and its rearrangement term.

What is being tested is the reason the density-dependent forms exist: the
asymptotic sound speed is max(1 - alpha, 1/3), so a constant coupling sends
c_s^2 to 1 and only alpha >= 2/3 leaves it conformal.
"""
import math

import pytest
from dataclasses import replace

from eos.general.physics_constants import hc3
from eos.njl import (
    Parameters, SpeciesFlags, effective_exponent, singlet_vector_terms, solve,
    vector_coupling, vector_energy, vector_self_energy,
)


def test_constant_form_has_no_density_dependence():
    par = replace(Parameters.default(), eta_V=0.7)
    assert vector_coupling(par, 1e8) == vector_coupling(par, 1e10)
    assert vector_coupling(par, 1e8) == pytest.approx(0.7 * par.G_S)
    assert effective_exponent(par, 1e9) == 0.0


def test_constant_form_gives_the_naive_self_energy():
    """Sigma_V = 2 G_V n exactly when the coupling does not move."""
    par = replace(Parameters.default(), eta_V=0.7)
    n = 5.0e7
    assert vector_self_energy(par, n) == pytest.approx(
        2.0 * vector_coupling(par, n) * n)


@pytest.mark.parametrize("alpha", [1 / 3, 2 / 3, 1.0])
def test_power_law_exponent_and_rearrangement(alpha):
    """Sigma_V = (2 - alpha) G_V n, not 2 G_V n.

    The ratio is 0.833 at alpha = 1/3 and 0.667 at 2/3; using the naive form
    instead shifts P by about 5% and breaks n = dP/dmu at the first digit.
    """
    par = replace(Parameters.default(), vector_form="power_law", eta_V=0.5,
                  alpha=alpha)
    n = 5.0e7
    assert effective_exponent(par, n) == pytest.approx(alpha)
    naive = 2.0 * vector_coupling(par, n) * n
    assert vector_self_energy(par, n) / naive == pytest.approx(
        (2.0 - alpha) / 2.0)


def test_power_law_is_the_coupling_at_the_reference_density():
    par = replace(Parameters.default(), vector_form="power_law", eta_V=0.5)
    assert vector_coupling(par, par.n_ref * hc3) == pytest.approx(
        0.5 * par.G_S)


def test_power_law_reduces_to_the_constant_form_at_zero_exponent():
    par = replace(Parameters.default(), vector_form="power_law", eta_V=0.5,
                  alpha=0.0)
    constant = replace(Parameters.default(), eta_V=0.5)
    for n in (1e6, 1e9):
        assert vector_coupling(par, n) == pytest.approx(
            vector_coupling(constant, n))


@pytest.mark.parametrize("n_q,ratio,alpha_eff", [
    (1e6, 0.4635, 0.0486), (1e8, 0.1856, 0.4192),
    (1e9, 0.0564, 0.5915), (1e10, 0.0133, 0.6489),
])
def test_gluon_exchange_reaches_the_conformal_exponent_untuned(n_q, ratio,
                                                               alpha_eff):
    """G_V/G_S and alpha_eff against section 9.5 of the specification.

    alpha_eff climbs to 2/3 as a consequence of the form's own structure, with
    no fitting -- which is why this is the recommended vector variant rather
    than an interpolation chosen to land there.
    """
    par = Parameters.named("gluon_exchange")
    assert vector_coupling(par, n_q) / par.G_S == pytest.approx(ratio,
                                                                abs=1e-4)
    assert effective_exponent(par, n_q) == pytest.approx(alpha_eff, abs=1e-4)


@pytest.mark.parametrize("alpha_s,m_g,n_B", [
    (3.0, 400.0, 0.8), (3.0, 400.0, 3.2), (1.5, 600.0, 0.3)])
def test_gluon_exchange_is_song_eq_23(alpha_s, m_g, n_B):
    """Eq. (23) of Song, Baym, Hatsuda and Kojo [arXiv:1905.01005], written in
    their own variables: g_V = (4 pi alpha_s/3)/(9 m_g^2 + 8 p_F^2), with the
    three-flavour free-quark p_F of n_q = 3 p_F^3/pi^2 and G_V0 their
    p_F -> 0 limit 4 pi alpha_s/(27 m_g^2). A two-flavour k_F misses this by
    13% at 5 n_0 and by 24% asymptotically; their "p_F ~ 400 MeV at 5 n_0" is
    pinned beside it.
    """
    G_V0 = 4.0 * math.pi * alpha_s / (27.0 * m_g ** 2)
    par = replace(Parameters.named("gluon_exchange"), M_g=m_g)
    par = replace(par, G_V0_over_GS=G_V0 / par.G_S)
    n_q = 3.0 * n_B * hc3
    p_F = (math.pi ** 2 * n_q / 3.0) ** (1.0 / 3.0)
    song = (4.0 * math.pi * alpha_s / 3.0) / (9.0 * m_g ** 2 + 8.0 * p_F ** 2)
    assert vector_coupling(par, n_q) == pytest.approx(song, rel=1e-12)
    if n_B == 0.8:
        assert p_F == pytest.approx(393.0, abs=1.0)


def test_gluon_exchange_exponent_tends_to_two_thirds():
    par = Parameters.named("gluon_exchange")
    assert effective_exponent(par, 1e14) == pytest.approx(2 / 3, abs=1e-3)


def test_vector_energy_and_self_energy_are_consistent():
    """Sigma_V = dW/dn_q, against a finite difference of W."""
    for name in ("constant", "power_law", "gluon_exchange"):
        par = replace(Parameters.named("gluon_exchange"), vector_form=name,
                      eta_V=0.5)
        n = 5.0e7
        h = 1e-4 * n
        fd = (vector_energy(par, n + h) - vector_energy(par, n - h)) / (2 * h)
        assert vector_self_energy(par, n) == pytest.approx(fd, rel=1e-7)


@pytest.mark.parametrize("csc", [False, True])
@pytest.mark.parametrize("form, knob", [("constant", "eta_V"),
                                        ("gluon_exchange", "G_V0_over_GS")])
def test_singlet_vector_is_an_exact_shift_at_fixed_density(form, knob, csc):
    """At fixed n_B the singlet term moves P and eps by `singlet_vector_terms`
    and nothing else: the masses and the gaps are those of the same state
    without it, because Sigma_V shifts every quark potential alike. This is
    what lets a line solved at eta_V = 0 stand for every eta_V.

    The paired case holds one pattern (2SC). A pattern can have several
    roots, and which one a solve converges to depends on its seed: with the
    gluon-exchange coupling at n_B = 0.9, CFL with the vector term lands on a
    root of f = 1191.1 MeV/fm^3 while the bare CFL root plus this shift sits
    at 1167.7, below 2SC (1168.3) -- the shift is exact, the root choice is
    not, so the identity is tested on a root both solves find."""
    par = replace(Parameters.default(), vector_form=form, **{knob: 0.6})
    off = replace(par, **{knob: 0.0})
    flags = SpeciesFlags(csc=csc)
    patterns = ("2SC",) if csc else None
    for n_B in (0.4, 0.9):
        on = solve(par, "beta_eq_neutrinoless", n_B, 0.0, flags,
                   patterns=patterns)
        bare = solve(off, "beta_eq_neutrinoless", n_B, 0.0, flags,
                     patterns=patterns)
        (P_V,), (eps_V,) = singlet_vector_terms(par, n_B)
        assert P_V > 0.0 and eps_V > 0.0
        assert on.P == pytest.approx(bare.P + P_V, rel=1e-8)
        assert on.eps == pytest.approx(bare.eps + eps_V, rel=1e-8)
        assert on.M == pytest.approx(bare.M, rel=1e-8)
        assert on.Delta == pytest.approx(bare.Delta, rel=1e-8, abs=1e-8)


def test_singlet_vector_terms_vanish_without_a_coupling():
    P_V, eps_V = singlet_vector_terms(Parameters.default(), [0.3, 0.6])
    assert list(P_V) == [0.0, 0.0] and list(eps_V) == [0.0, 0.0]


def test_unknown_form_raises():
    """An unknown form is refused when the parameter set is BUILT, so it never
    reaches `vector_coupling` at all."""
    with pytest.raises(ValueError, match="unknown vector_form"):
        replace(Parameters.default(), vector_form="magic")
