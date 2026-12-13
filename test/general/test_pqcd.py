"""The perturbative-QCD pressure: the coupling, the series, and the band.

Nothing here is fitted, so these check the transcription rather than a model:
that the running coupling lands on the value the source papers start from, that
the series sits where those papers quote it, that the CFL gap enters as the one
additive term it is, and that the two places the expression stops being a
prediction -- below Lambda_MSbar, and below the scale the band is quoted at --
say so instead of returning numbers.
"""
import numpy as np
import pytest

from eos.general import pqcd


def test_coupling_matches_the_reference_scale():
    # alpha_s(2 GeV) = 0.2994 is where Gorda et al. and Tang et al. start their
    # four-loop running; two-loop from Lambda_MSbar = 378 MeV agrees there, and
    # that agreement is the whole reason this Lambda is the one stored.
    assert pqcd.alpha_s(2000.0) == pytest.approx(0.2994, abs=5e-4)


def test_coupling_refuses_below_lambda():
    with pytest.raises(ValueError, match="Lambda_MSbar"):
        pqcd.alpha_s(0.9 * pqcd.LAMBDA_MS)


def test_free_gas_is_the_three_flavour_stefan_boltzmann_limit():
    # p_free = 3 mu_q^4 / (4 pi^2) at mu_q = mu_B/3, written the other way.
    from eos.general.physics_constants import hc3
    mu_B = 2600.0
    mu_q = mu_B / 3.0
    assert pqcd.free_pressure(mu_B) == pytest.approx(
        3.0 * mu_q ** 4 / (4.0 * np.pi ** 2) / hc3, rel=1e-12)


def test_series_sits_where_the_papers_quote_it():
    # p/p_free at the scale the band starts from. The published N3LO band at
    # mu_B = 2.6 GeV runs a little under 0.6 to a little over 0.7; a
    # transcription error in any one coefficient moves this well outside.
    mu_B = pqcd.MU_B_MIN
    ratio = pqcd.pressure(mu_B, X=1.0) / pqcd.free_pressure(mu_B)
    assert 0.5 < ratio < 0.9

    # And it tends to the free gas from below as the coupling runs away.
    high = 1e5
    assert 0.9 < pqcd.pressure(high, X=1.0) / pqcd.free_pressure(high) < 1.0


def test_gap_enters_as_one_additive_term():
    mu_B, X, Delta = 2600.0, 1.0, 100.0
    gamma_1 = 4.0 + 40.9 * pqcd.alpha_s(2.0 * X * mu_B / 3.0)
    expected = pqcd.free_pressure(mu_B) * gamma_1 * (3.0 * Delta / mu_B) ** 2

    paired = pqcd.pressure(mu_B, X, Delta=Delta)
    unpaired = pqcd.pressure(mu_B, X, Delta=0.0)
    assert paired - unpaired == pytest.approx(expected, rel=1e-12)

    # Condensation lowers the free energy, so pairing can only raise P.
    assert paired > unpaired


def test_c0_is_not_a_detail():
    # The docstring's reason for not defaulting c0 to zero: at the low-X edge
    # the four-loop term is what keeps the series below the free gas.
    mu_B = pqcd.MU_B_MIN
    at_zero = pqcd.pressure(mu_B, X=0.5, c0=0.0) / pqcd.free_pressure(mu_B)
    at_default = pqcd.pressure(mu_B, X=0.5) / pqcd.free_pressure(mu_B)
    assert at_zero > 1.0
    assert at_default < 1.0


def test_band_brackets_the_curves_it_sweeps():
    mu_B = np.linspace(pqcd.MU_B_MIN, 3600.0, 12)
    lower, upper = pqcd.band(mu_B)
    assert np.all(lower <= upper)
    for X in (0.5, 1.0, 2.0):
        inside = pqcd.pressure(mu_B, X)
        assert np.all(inside >= lower * (1.0 - 1e-12))
        assert np.all(inside <= upper * (1.0 + 1e-12))

    # A gap only ever pushes the whole band up.
    gapped_lower, _ = pqcd.band(mu_B, Delta=100.0)
    assert np.all(gapped_lower > lower)


def test_band_refuses_where_the_series_is_not_quoted():
    with pytest.raises(ValueError, match="not quoted below"):
        pqcd.band(np.array([2000.0, 3000.0]))


# =============================================================================
# B. NLO at any flavour potentials and temperature
# =============================================================================
from scipy.optimize import brentq

from eos.general.physics_constants import hc3


def _neutral_unpaired_mu_C(mu_B, order=1):
    """mu_C of unpaired matter neutralised by electrons (mu_e = -mu_C), T = 0."""
    def charge(mu_C):
        n_e = (-mu_C) ** 3 / (3.0 * np.pi ** 2 * hc3)
        return pqcd.thermo_from_mu(mu_B, mu_C, 0.0, 0.0, "unpaired",
                                   order=order).n_C - n_e
    return brentq(charge, -80.0, 0.0)


def test_free_limits_of_the_nlo_pieces():
    # Eqs. (5)-(6) at alpha_s = 0 are the Stefan-Boltzmann gluon gas and the
    # textbook massless quark flavour N_c [7 pi^2 T^4/180 + mu^2 T^2/6
    # + mu^4/(12 pi^2)] -- a transcription check on the coefficients.
    mu, T = 700.0, 60.0
    quark = 3.0 * (7.0 * np.pi ** 2 * T ** 4 / 180.0 + mu ** 2 * T ** 2 / 6.0
                   + mu ** 4 / (12.0 * np.pi ** 2))
    assert pqcd._massless_flavour_pressure_nat(mu, T, 0.0) == pytest.approx(
        quark, rel=1e-13)
    assert pqcd._gluon_pressure_nat(T, 0.0) == pytest.approx(
        8.0 * np.pi ** 2 * T ** 4 / 45.0, rel=1e-13)


def test_nlo_is_the_first_two_terms_of_the_series():
    # On part A's line (symmetric, T = 0, m_s -> 0) the NLO pressure must be
    # p_free (1 - 2 alpha_s/pi): the first two terms of Eq. (2), at the same
    # X, through the same scale.
    for X in (0.5, 1.0, 2.0):
        mu_B = 3000.0
        a = pqcd.alpha_s(2.0 * X * mu_B / 3.0) / np.pi
        nlo = pqcd.pressure_from_mu(mu_B, X=X, m_s_2GeV=0.0, order=1)
        assert nlo == pytest.approx(pqcd.free_pressure(mu_B) * (1.0 - 2.0 * a),
                                    rel=1e-12)


def test_unpaired_under_neutron_star_conditions_matches_its_expansion():
    # Eq. (11) of Geissel et al. is the m_s-expanded NLO pressure of neutral,
    # beta-equilibrated unpaired matter. The exact massive gas plus Eq. (8)
    # must agree with it up to the O(alpha_s m^4) terms the expansion drops.
    mu_B = 2600.0
    mu_C = _neutral_unpaired_mu_C(mu_B)
    P = (pqcd.pressure_from_mu(mu_B, mu_C, order=1)
         + mu_C ** 4 / (12 * np.pi ** 2 * hc3))
    mu = mu_B / 3.0
    scale = pqcd.renormalization_scale(mu)
    a_s = pqcd.alpha_s(scale)
    m_bar = pqcd.running_m_s(scale) / mu
    expansion = (1 - m_bar ** 2 + (7 - 12 * np.log(m_bar / 2)) * m_bar ** 4 / 24
                 - 2 * a_s / np.pi
                 - (2 * a_s * m_bar ** 2 / (3 * np.pi))
                 * (5 + 6 * np.log(scale / (2 * mu))))
    assert P / pqcd.free_pressure(mu_B) == pytest.approx(expansion, rel=2e-3)


def test_cfl_against_neutron_star_matter_is_their_eq_10():
    # P_CFL - P_unpaired^NS = p_free (gamma_1 Delta_bar^2 - m_bar^4/4),
    # Eq. (10) of Geissel et al., with gamma_1 = 4 - 4 m_bar^2/3 + 40.9 a_s.
    mu_B, Delta_star = 2600.0, 100.0
    mu_C = _neutral_unpaired_mu_C(mu_B)
    P_ns = (pqcd.pressure_from_mu(mu_B, mu_C, order=1)
            + mu_C ** 4 / (12 * np.pi ** 2 * hc3))
    P_cfl = pqcd.pressure_from_mu(mu_B, phase="CFL", Delta_star=Delta_star,
                                  order=1)
    mu = mu_B / 3.0
    scale = pqcd.renormalization_scale(mu)
    a_s = pqcd.alpha_s(scale)
    m_bar = pqcd.running_m_s(scale) / mu
    gamma_1 = 4.0 - 4.0 * m_bar ** 2 / 3.0 + 40.9 * a_s
    expected = pqcd.free_pressure(mu_B) * (
        gamma_1 * (Delta_star / mu) ** 2 - m_bar ** 4 / 4.0)
    assert P_cfl - P_ns == pytest.approx(expected, rel=1e-3)


def test_cfl_is_locked():
    # n_u = n_d = n_s: n_C = 0 and n_S = n_B at any mu_C and mu_S, the
    # scale's chain rule included.
    for mu_C, mu_S in ((0.0, 0.0), (-40.0, 0.0), (40.0, 30.0)):
        th = pqcd.thermo_from_mu(3000.0, mu_C, mu_S, 0.0, "CFL",
                                 Delta_star=100.0)
        assert abs(th.n_C) < 1e-9 * th.n_B
        assert th.n_S == pytest.approx(th.n_B, rel=1e-9)
    # ... and rigid in mu_C: the pressure does not see it.
    assert (pqcd.pressure_from_mu(3000.0, -60.0, phase="CFL", Delta_star=80.0)
            == pqcd.pressure_from_mu(3000.0, 0.0, phase="CFL",
                                     Delta_star=80.0))


def test_pairing_raises_the_pressure_where_the_phase_exists():
    for phase in ("2SC", "CFL"):
        paired = pqcd.pressure_from_mu(3000.0, phase=phase, Delta_star=100.0)
        assert paired > pqcd.pressure_from_mu(3000.0)


def test_nan_marks_where_a_paired_phase_does_not_exist():
    # 2SC turns gapless once |mu_u - mu_d|/2 = |mu_C|/2 > Delta/sqrt 2.
    Delta_star = 50.0
    assert np.isfinite(pqcd.pressure_from_mu(3000.0, -60.0, phase="2SC",
                                             Delta_star=Delta_star))
    assert np.isnan(pqcd.pressure_from_mu(3000.0, -80.0, phase="2SC",
                                          Delta_star=Delta_star))
    # CFL turns gapless once Delta < m_s^2/(2 mu_q): a few MeV here.
    assert np.isnan(pqcd.pressure_from_mu(3000.0, phase="CFL", Delta_star=2.0))
    # No gap means no paired phase at all.
    for phase in ("2SC", "CFL"):
        assert np.isnan(pqcd.pressure_from_mu(3000.0, phase=phase))
    assert np.all(np.isnan(pqcd.thermo_from_mu(3000.0, phase="CFL")))


def test_paired_phases_refuse_finite_temperature():
    # The NLO pairing term is known at T = 0 only (docstring B.2).
    for phase in ("2SC", "CFL"):
        with pytest.raises(ValueError, match="T > 0"):
            pqcd.pressure_from_mu(3000.0, 0.0, 0.0, 10.0, phase,
                                  Delta_star=60.0)


def test_nlo_matter_is_stable_and_causal_where_quoted():
    # Paired phases exist at T = 0 only (docstring B.2).
    cases = (("unpaired", 0.0, (0.0, 50.0, 100.0)), ("CFL", 80.0, (0.0,)))
    for phase, Delta_star, temperatures in cases:
        for T in temperatures:
            mu_B = np.linspace(pqcd.MU_B_MIN, 4000.0, 15)
            n_B = np.array([pqcd.thermo_from_mu(m, 0.0, 0.0, T, phase,
                                                Delta_star=Delta_star).n_B
                            for m in mu_B])
            assert np.all(np.diff(n_B) > 0.0)
            if T == 0.0:
                dn_dmu = np.gradient(n_B, mu_B)
                cs2 = n_B / (mu_B * dn_dmu)
                assert np.all((cs2 > 0.0) & (cs2 < 1.0))


def test_euler_relation_holds_by_construction():
    th = pqcd.thermo_from_mu(2800.0, -30.0, 0.0, 40.0, "unpaired")
    residual = (th.eps + th.P - 40.0 * th.s
                - 2800.0 * th.n_B + 30.0 * th.n_C - 0.0 * th.n_S)
    assert abs(residual) < 1e-10 * th.eps


def test_unknown_phase_raises():
    with pytest.raises(ValueError, match="unknown phase"):
        pqcd.pressure_from_mu(3000.0, phase="LOFF")


def test_n2lo_is_the_series_without_its_last_term():
    # order=2 drops exactly the alpha_s^3 term, so c0 cannot enter.
    mu_B, X = 3000.0, 1.3
    a = pqcd.alpha_s(2.0 * X * mu_B / 3.0) / np.pi
    L = np.log(3.0 * a)
    expected = pqcd.free_pressure(mu_B) * (
        1.0 - 2.0 * a - 3.0 * a ** 2 * (L + 3.0 * np.log(X) + 5.0021))
    for c0 in (-40.0, 0.0, 40.0):
        assert pqcd.pressure(mu_B, X, c0=c0, order=2) == pytest.approx(
            expected, rel=1e-12)
    with pytest.raises(ValueError, match="order"):
        pqcd.pressure(mu_B, order=4)



# --- order=2: the O(g^5) pressure of B.1b ------------------------------------
def test_hurwitz_zeta_derivative_against_mpmath():
    mp = pytest.importorskip("mpmath")
    for n in range(4):
        for a in (0.5 - 0.1j, 0.5 - 3j, 0.5 + 40j, 1.0 - 250j, 1.0 + 3.3j):
            reference = complex(mp.zeta(-n, a, derivative=1))
            assert pqcd._hurwitz_zeta_derivative(n, a) == pytest.approx(
                reference, rel=1e-9)


def test_order_2_is_part_a_n2lo_on_its_line():
    # Massless, equal potentials, T -> 0: (10a) must be Eq. (2) at N2LO,
    # the constant 5.0021 included -- a check on every T = 0 term of p_3,
    # p_DR and p_HTL at once.
    for X in (0.5, 1.0, 2.0):
        for mu_B in (2600.0, 4000.0):
            assert pqcd.pressure_from_mu(mu_B, X=X, m_s_2GeV=0.0) == (
                pytest.approx(pqcd.pressure(mu_B, X, order=2), rel=3e-5))


def test_ln_T_of_p3_cancels_the_soft_one_for_unequal_potentials():
    # p_3 diverges like ln T with the coefficient -d_A (sum mu^2)^2/(4 (2pi)^6)
    # that p_HTL cancels [5]; the cross-flavour terms decide it when the
    # potentials differ.
    mu = (900.0, 750.0, 600.0)
    T1, T2, Lambda_bar = 0.01, 0.001, 1500.0
    slope = ((pqcd._three_loop_nat(mu, T1, Lambda_bar)
              - pqcd._three_loop_nat(mu, T2, Lambda_bar)) / np.log(T1 / T2))
    expected = -8.0 * np.sum(np.square(mu)) ** 2 / (4.0 * (2 * np.pi) ** 6)
    assert slope == pytest.approx(expected, rel=1e-6)


def test_order_2_has_a_smooth_zero_temperature_limit():
    # Across T_FLOOR the pressure moves only by its thermal part, ~ mu^2 T^2,
    # and by the ~1e-5 between the massive gas at T = 0 (closed form) and
    # T > 0 (JEL), which order=1 has too.
    P_0 = pqcd.pressure_from_mu(2800.0, -100.0)
    for T in (0.05, 0.2, 0.5):
        P = pqcd.pressure_from_mu(2800.0, -100.0, 0.0, T)
        assert abs(P - P_0) < 3e-5 * P_0


def test_order_2_matter_is_stable_and_causal_where_quoted():
    for X in (0.5, 1.0, 2.0):
        for T in (0.0, 50.0):
            mu_B = np.linspace(pqcd.MU_B_MIN, 4000.0, 15)
            n_B = np.array([pqcd.thermo_from_mu(m, 0.0, 0.0, T, X=X).n_B
                            for m in mu_B])
            assert np.all(np.diff(n_B) > 0.0)
            if T == 0.0:
                cs2 = n_B / (mu_B * np.gradient(n_B, mu_B))
                assert np.all((cs2 > 0.0) & (cs2 < 1.0))


def test_order_2_refuses_where_the_soft_expansion_stops():
    with pytest.raises(ValueError, match="X_HTL_MAX"):
        pqcd.pressure_from_mu(1200.0, 0.0, 0.0, 150.0)
    assert np.isfinite(pqcd.pressure_from_mu(1200.0, 0.0, 0.0, 150.0, order=1))
    with pytest.raises(ValueError, match="order"):
        pqcd.pressure_from_mu(3000.0, order=3)


def test_order_2_keeps_cfl_locked():
    th = pqcd.thermo_from_mu(3000.0, -40.0, 0.0, 0.0, "CFL", Delta_star=100.0)
    assert abs(th.n_C) < 1e-9 * th.n_B
    assert th.n_S == pytest.approx(th.n_B, rel=1e-9)
