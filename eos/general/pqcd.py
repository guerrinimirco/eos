"""
general/pqcd.py
===============
The perturbative-QCD pressure of deconfined quark matter, and the band that
reports its truncation error.

At asymptotically high density QCD is weakly coupled and the pressure of quark
matter is known as a series in alpha_s. It is the one first-principles
statement about the same quantity the models in this repository parametrize,
so it belongs beside the observational constraints rather than inside any one
model: nothing here is fitted and nothing here is a free parameter of a model.

Two expressions live here, and they answer different questions.

  A. `pressure` and `band`: the state-of-the-art N3LO series, but ONLY on the
     beta-equilibrium line of three massless flavours at T = 0. This is the
     number the literature quotes and the pQCD constraint anchors to.
  B. `pressure_from_mu` and `thermo_from_mu`: the pressure at ANY flavour
     potentials and temperature, with a running massive strange quark and
     three phases -- unpaired at any temperature, 2SC and CFL at T = 0 only
     (B.2). By default (`order=2`) it is the complete O(g^5) result of [5]
     with the strange mass of [7] (B.1b); `order=1` is the NLO, O(alpha_s),
     pressure alone. This is what a phase construction needs: each phase
     evaluated at imposed, non-neutral, non-symmetric (mu_B, mu_C, mu_S, T).

Natural units (hbar = c = 1, energies in MeV) are used in the equations below;
the public functions return MeV/fm^3 and fm^-3.

A. THE N3LO SERIES ON THE SYMMETRIC T = 0 LINE
----------------------------------------------
Three massless flavours in beta equilibrium, so mu_u = mu_d = mu_s = mu_B/3
and the free gas is

    p_free(mu_B) = mu_B^4 / (108 pi^2)                                     (1)

The unpaired pressure is carried to N3LO [1] as

    p_N3LO / p_free = 1 - 2a - 3 a^2 [ L + 3 lnX + 5.0021 ]
                        + 9 a^3 [ (11/12) L^2 + (-6.5968 - 3 lnX) L
                                  + 5.1342 + (2/3) c0
                                  - 18.284 lnX - 4.5 ln^2 X ]              (2)

with a = alpha_s/pi and L = ln(3 alpha_s/pi). A colour-flavour-locked
condensate adds its condensation energy, known to NLO [2],

    p_CFL = p_free gamma_1 Delta_bar^2 ,
    gamma_1 = 4 + 40.9 alpha_s ,      Delta_bar = Delta / (mu_B/3)         (3)

so `pressure(..., Delta=0.0)` is the unpaired result and a non-zero `Delta`
is the CFL one -- at this order the gap enters as one additive term and no
gap equation is solved: Delta is GIVEN, exactly as it is to the CFL modes of
`eos.abpr` and `eos.alphabag`. The strange-quark mass is dropped in (2)-(3).

`c0` is the IR-finite remainder of the unresummed four-loop diagrams and is
still unknown. It is NOT a detail that can be set to zero: 9 a^3 (2/3) c0 is
the term that decides the low-X edge, and at c0 = 0 the band reaches
p/p_free = 1.7 at mu_B = 2.6 GeV, which is the series failing rather than a
prediction. The default here is the posterior median of [3], which is also
what that paper's own comparison figures use. That posterior is conditioned
on neutron-star data, so a use that must stay free of astrophysical input
passes `order=2` instead: the series stops at alpha_s^2 (N2LO), every term of
which is known, and c0 does not enter.

B. NLO AT ANY FLAVOUR POTENTIALS AND TEMPERATURE
------------------------------------------------
The flavour potentials follow from the conserved-charge ones through
`eos.general.basis.quark_potentials`,

    mu_u = mu_B/3 + 2 mu_C/3 ,  mu_d = mu_B/3 - mu_C/3 ,  mu_s = mu_d + mu_S

B.1 Unpaired quark matter. The pressure is a sum of independent pieces,

    P = P_g(T) + P_q(mu_u, T) + P_q(mu_d, T) + P_s(mu_s, T; m_s)           (4)

The gluons, to O(alpha_s) [4, 5]:

    P_g = (8 pi^2/45) T^4 (1 - 15 alpha_s/(4 pi))                          (5)

A massless flavour -- three colours, two spins, quarks and antiquarks -- to
O(alpha_s) at any T and mu [4, 5]:

    P_q = (7/60) pi^2 T^4 (1 - 50 alpha_s/(21 pi))
          + ( mu^2 T^2 / 2 + mu^4 / (4 pi^2) ) (1 - 2 alpha_s/pi)          (6)

This is Eqs. (B2)-(B3) of [5] for one flavour, the gluon part of (B2)-(B3)
being (5); u and d are taken massless (m_u, m_d of a few MeV change P by
parts in 1e5 at these densities).

The strange quark carries its running mass m = m_s(Lambda_bar):

    P_s = P_free(mu, T; m) - Omega_1(mu; m) - alpha_s (5 pi T^4/18
                                                       + mu^2 T^2/pi)       (7)

  * P_free is the ideal massive Fermi gas (g = 6, with antiquarks) from
    `eos.general.fermi_integrals` -- the closed T = 0 form, and JEL at T > 0.
  * Omega_1 is the T = 0 exchange term of a massive flavour in MSbar [6],

      Omega_1 = alpha_s (N_c^2 - 1)/(16 pi^3) [ 3 (m^2 l - mu k)^2 - 2 k^4
                + m^2 (6 ln(Lambda_bar/m) + 4) (mu k - m^2 l) ]            (8)

    with k = sqrt(mu^2 - m^2) and l = ln((mu + k)/m); it reduces to
    alpha_s mu^4/(2 pi^3), the T = 0 exchange term of (6), as m -> 0.
  * The last term of (7) is the thermal part of the massless exchange term of
    (6). Its mass dependence, O(alpha_s m^2 T^2), is not carried; the
    finite-T massive result is Gorda and Saeppi [7].

The coupling runs at two loops (`alpha_s`) and the mass as [6]

    m_s(Lambda_bar) = m_hat (alpha_s/pi)^(4/9) [1 + 0.895062 alpha_s/pi]   (9)

with the invariant mass m_hat fixed by m_s(2 GeV) = 93.8 MeV, the MSbar value
[2] use. The scale is flavour-blind: it depends on T and on the mean quark
potential mu_q = (mu_u + mu_d + mu_s)/3 = (mu_B + mu_S)/3 only,

    Lambda_bar = X sqrt( (2 mu_q)^2 + (0.723 x 4 pi T)^2 )                 (10)

the root mean square of the T = 0 scale 2 mu_q and the mu = 0 scale
0.723 x 4 pi T, as in [5, 7]. It is Lambda_bar = 2 X mu_B/3 of part A at T = 0
(the same X), and the SU(3)-Cartan prescription of [8]. mu_q does not contain
mu_C, so the chain rule through alpha_s(Lambda_bar) and m_s(Lambda_bar) never
reaches n_C; and it enters n_B and n_S equally, so the locking identity
n_S = n_B of CFL (B.4) survives the running [8].

B.1b Beyond NLO (`order=2`, the default). The complete O(g^5) pressure of
massless quarks at any T and independent mu_f is [5]; the strange mass
corrections to the same order are [7], whose Delta Omega(m) is written as a
correction to exactly that massless result. Here

    P = P_NLO + g^4 p_3 + p_DR + p_HTL + Delta p_DR(m_s)                  (10a)

with P_NLO of Eqs. (4)-(9), g^2 = 4 pi alpha_s, and:

  * p_3, the three-loop term of the unresummed expansion for massless
    flavours: [14] Eqs. (3.6)-(3.14), as reproduced in [5] Eq. (B4) with the
    typo of [14] corrected [15]. It is written with
    aleph(n, z) = zeta'(-n, z) + (-1)^(n+1) zeta'(-n, z*), z = 1/2 - i mu/(2 pi T),
    zeta' the s-derivative of the Hurwitz zeta function at complex argument,
    computed by recurrence and the asymptotic series
    (`_hurwitz_zeta_derivative`, 1e-10 against mpmath).
  * p_DR, the static gluon sector [5] Eq. (4), with g_E^2 = g^2 T and
        m_E^2 = (g^2/3) [ (N_c + N_f/2) T^2 + (3/(2 pi^2)) sum_f mu_f^2 ]
        p_DR/T = d_A m_E^3/(12 pi)
                 + d_A C_A g_E^2 m_E^2/(4 pi)^2 [-3/4 - ln(Lambda_bar/(2 m_E))]
                 + d_A C_A^2 g_E^4 m_E/(4 pi)^3 [-89/24 - pi^2/6 + (11/6) ln 2]
    Its 1/eps pole cancels the one of p_3; both are dropped.
  * p_HTL = d_A m_E^4/(256 pi^2) f(T/m_E), the soft non-static modes [5]
    Eqs. (10)-(11), with f expanded to O(x^2) in x = T/m_E:
        f(x) = 4 ln x + 11 - 4 gamma - 2 pi^2/3 + (14/3) ln 2
               + (16/3) ln^2 2 + 4 ln pi - delta - (64 pi/3) x
               - (32 pi^2/9) x^2 [ln x - ln(4/pi) - gamma + zeta'(2)/zeta(2)]
    with delta = -0.8563832. The next term is O(x^(8/3)), so
    `pressure_from_mu` refuses x > X_HTL_MAX = 0.25. At mu_B >= 2.6 GeV and
    T <= 100 MeV, x <= 0.17.
  * Delta p_DR(m_s) = -T d_A m_E g^2 m_s^2/(32 pi^3), [7] Eq. (12). The strange
    mass is otherwise carried at NLO and exactly, by Eqs. (7)-(8). Its
    O(alpha_s^2 m^2) terms are beyond this order when m ~ g mu [7], and its
    O(alpha_s m^2 T^2) exchange term is the one (7) leaves out.

The ln T of p_3 and of p_HTL cancel [5], and T = 0 is evaluated at
T_FLOOR = 0.1 MeV, where the O(T^2 ln T) remainder is ~1e-8 of P. Checks
(tests): with m_s = 0 and equal potentials at T -> 0, (10a) is part A's N2LO
Eq. (2), constant 5.0021 included; for unequal potentials, the ln T of p_3
cancels that of p_HTL. The T -> 0 form [5] Eq. (B7) is not used: besides the
1/48 that [7] corrects, as transcribed here it does not reproduce (B4) for
unequal potentials. The paired phases add (10a)'s higher orders at their
own potentials: (mu_u, mu_d, mu_s) for 2SC, the locked mu_q for CFL.

B.2 The gap, and why the paired phases stop at T = 0. The zero-temperature
gap is one power law [2], in the same flavour-blind combination,

    Delta(mu_q) = Delta_star (3 mu_q / 2600 MeV)^sigma                     (11)

(3 mu_q = mu_B at mu_S = 0), with Delta_star and sigma GIVEN, as in part A.
A paired phase adds a condensation pressure dP_0 at T = 0, Eqs. (12)-(13).

The NLO pairing pressure at T > 0 has not been computed. What weak coupling
does give is leading order: a BCS-shaped Delta(T) that closes at
T_c = (e^gamma/pi) Delta = 0.57 Delta for 2SC and 2^(1/3) 0.57 Delta = 0.72
Delta for CFL [9]. That cannot be attached to (12)-(13). Integrating
dP/dT = s from T = 0 to T_c, where the two phases meet,

    dP_0 = int_0^T_c (s_normal - s_paired) dT  <=  gamma_pair T_c^2 / 2   (11a)

since s_paired >= 0; gamma_pair T is the normal-phase entropy of the paired
quarks from Eq. (6), 3 mu_q^2 (1 - 2 alpha_s/pi) for the nine CFL modes and
(4/3) mu_ud^2 (1 - 2 alpha_s/pi) for the four 2SC ones (the T^4 terms
loosen it by a few % at T_c ~ 100 MeV). The NLO dP_0 breaks (11a) at the
weak-coupling T_c once alpha_s >~ 0.13; at mu_B = 2.6 GeV alpha_s =
0.23-0.64 over X in [1/2, 2]. Any T-dependence would therefore be a model,
so `pressure_from_mu` refuses 2SC and CFL at T > 0 rather than invent one.
A thermal model on top of the cold pressure, when one is wanted, is [13].

B.3 2SC. Up and down quarks of two colours pair; blue up and down, and all
strange quarks, stay unpaired. The paired quarks share the common potential
mu_ud = (mu_u + mu_d)/2 (they are rigid against a mismatch smaller than the
gap), and the condensation energy is the 2SC coefficient of [2]:

    P_2SC = P_g + (1/3) [P_q(mu_u) + P_q(mu_d)] + (4/3) P_q(mu_ud) + P_s
            + (3 mu_ud^4/(4 pi^2)) gamma_1^2SC (Delta/mu_ud)^2 ,
    gamma_1^2SC = 4/3 + 9.17 alpha_s                                       (12)

at T = 0 (P_g = 0) with Delta = Delta(mu_q) of (11). It is NaN -- the
phase does not exist -- once |mu_u - mu_d|/2 > Delta/sqrt 2, where 2SC turns
gapless. The colour potential mu_8 that
restores colour neutrality shifts P only at O(Delta^4) [10] and is not
carried; nor are the Meissner masses of five gluons.

B.4 CFL. All nine quarks pair and lock to ONE common potential,
mu_q = (mu_u + mu_d + mu_s)/3 = (mu_B + mu_S)/3, which does not contain mu_C:
colour neutrality then forces n_u = n_d = n_s, so n_C = 0 and n_S = n_B
identically -- the enforced electric neutrality of the locked phase [11]. From
Eq. (8) of [2] at mu_e = mu_3 = 0 and mu_8 = -m_s^2/(2 mu_q),

    P_CFL = P_unpaired(mu_q, mu_q, mu_q, T)
            + (3 mu_q^4/(4 pi^2)) [ gamma_1 Delta_bar^2 - m_bar^4/3 ] ,
    gamma_1 = 4 - (4/3) m_bar^2 + 40.9 alpha_s                             (13)

at T = 0, with m_bar = m_s/mu_q and Delta_bar = Delta/mu_q. Against the
unpaired gas
under neutron-star conditions this is Eq. (10) of [2], and at LO the textbook
Omega_CFL - Omega_unpaired = (3 m_s^4 - 48 Delta^2 mu^2)/(16 pi^2) [10]. It
is NaN once Delta < m_s^2/(2 mu_q), where CFL turns gapless [12]. The
locked phase is taken rigid in mu_C: kaon or pion condensation, and the onset
of charged excitations at |mu_C| of order Delta, are not carried.

B.5 Everything else by differentiation. `thermo_from_mu` returns

    n_a = dP/dmu_a  (a = B, C, S),    s = dP/dT,
    eps = -P + T s + mu_B n_B + mu_C n_C + mu_S n_S                        (14)

with the derivatives taken as central differences of the ONE function P, so
the Euler relation holds by construction and the scale's chain rule is
included automatically.

THE SCALE, AND WHY THE RESULT IS A BAND
---------------------------------------
A summed series would not depend on Lambda_bar, so the spread over
X in [1/2, 2] IS the reported size of the missing orders: `band()` sweeps X
and returns the envelope of (2). The same X enters (10). This is the same
convention, written in different units, as the older X = 3 Lambda_bar/mu_B in
[1, 4].

WHERE IT MAY BE EVALUATED
-------------------------
`MU_B_MIN` is the scale below which the papers above stop quoting the result:
at mu_B = 2.6 GeV the X = 1/2 edge already sits at alpha_s = 0.64. `band()`
refuses below it rather than returning numbers that look like a prediction;
`pressure` and `pressure_from_mu` do not, so a caller who wants to watch the
series break down can. Below Lambda_bar = Lambda_MSbar the coupling has no real
value at all and `alpha_s` raises. At `order=2`, `pressure_from_mu` also
refuses T/m_E > X_HTL_MAX, where the expansion of p_HTL (B.1b) stops.

REFERENCES
----------
[1] T. Gorda, A. Kurkela, R. Paatelainen, S. Saeppi and A. Vuorinen,
    "Soft Interactions in Cold Quark Matter", PRL 127, 162003 (2021).
[2] A. Geissel, T. Gorda and J. Braun, "Color Superconductivity under
    Neutron-Star Conditions at Next-to-Leading Order", arXiv:2504.03834;
    "Pressure and speed of sound in two-flavor color-superconducting quark
    matter at next-to-leading order", PRD 110, 014034 (2024).
[3] S.-P. Tang, Y.-J. Huang and Y.-Z. Fan, "Neutron Star Observations
    Challenge a Large Colour-Superconducting Gap in Dense Quark Matter",
    arXiv:2606.03707. Eqs. (11)-(13) there are (2)-(3) above.
[4] B. A. Freedman and L. D. McLerran, PRD 16, 1169 (1977).
[5] A. Kurkela and A. Vuorinen, "Cool quark matter", PRL 117, 042501 (2016),
    arXiv:1603.00750, Appendix B.
[6] E. S. Fraga and P. Romatschke, "The role of quark mass in cold and dense
    perturbative QCD", PRD 71, 105014 (2005), Eqs. (1), (4), (5).
[7] T. Gorda and S. Saeppi, "Cool quark matter with perturbative quark
    masses", PRD 105, 114005 (2022).
[8] I. Danhoni et al., "MUSES workflows for pQCD constraints on dense matter
    with finite quark masses", arXiv:2609.09530, Sec. II.
[9] A. Schmitt, Q. Wang and D. H. Rischke, PRD 66, 114010 (2002).
[10] M. Alford and K. Rajagopal, "Absence of two flavor color
     superconductivity in compact stars", JHEP 06, 031 (2002).
[11] K. Rajagopal and F. Wilczek, "Enforced electrical neutrality of the
     color flavor locked phase", PRL 86, 3492 (2001).
[12] M. Alford, C. Kouvaris and K. Rajagopal, "Gapless color-flavor-locked
     quark matter", PRL 92, 222001 (2004).
[13] H. Gholami, M. Hofmann, D. Mroczek and J. Noronha-Hostler, "A finite
     temperature framework for quark matter with color-superconducting
     phases", arXiv:2512.16720.
[14] A. Vuorinen, "The pressure of QCD at finite temperatures and chemical
     potentials", PRD 68, 054017 (2003), hep-ph/0305183.
[15] N. Haque, J. O. Andersen, M. G. Mustafa, M. Strickland and N. Su,
     PRD 89, 061701 (2014), arXiv:1309.3968.
"""
from typing import NamedTuple

import numpy as np

from eos.general.basis import quark_potentials
from eos.general.fermi_integrals import solve_fermi_jel, solve_fermi_t0
from eos.general.physics_constants import hc3

#: MeV. Lambda_MSbar at N_f = 3. Two-loop running from it gives
#: alpha_s(2 GeV) = 0.2994, the value [1]-[3] start their four-loop running
#: from, so the two agree to better than 1e-4 at the reference scale.
LAMBDA_MS = 378.0

#: The unknown four-loop constant of Eq. (2), at the posterior median of [3].
C0_DEFAULT = -21.2

#: The renormalization-scale sweep that makes the band, in the X of Eq. (4).
X_RANGE = (0.5, 2.0)

#: MeV. The lowest mu_B at which the series is quoted; see the module docstring.
MU_B_MIN = 2600.0


def alpha_s(mu_bar):
    """Two-loop MSbar running coupling at N_f = 3.

    `mu_bar` is the renormalization scale in MeV -- Lambda_bar of Eq. (4), not
    a chemical potential. Raises below Lambda_MSbar, where the two-loop form
    has no real value.
    """
    mu_bar = np.asarray(mu_bar, dtype=float)
    if np.any(mu_bar <= LAMBDA_MS):
        raise ValueError(
            f"alpha_s is not defined at or below Lambda_MSbar = {LAMBDA_MS} "
            f"MeV; asked for {np.min(mu_bar)} MeV")

    b0 = (33.0 - 2.0 * 3.0) / (12.0 * np.pi)
    b1 = (153.0 - 19.0 * 3.0) / (24.0 * np.pi ** 2)
    t = np.log(mu_bar ** 2 / LAMBDA_MS ** 2)
    return (1.0 / (b0 * t)) * (1.0 - (b1 / b0 ** 2) * np.log(t) / t)


def free_pressure(mu_B):
    """Eq. (1): the free massless three-flavour gas at mu_u = mu_d = mu_s.

    `mu_B` in MeV, out in MeV/fm^3.
    """
    mu_B = np.asarray(mu_B, dtype=float)
    return mu_B ** 4 / (108.0 * np.pi ** 2) / hc3


def pressure(mu_B, X=1.0, Delta=0.0, c0=C0_DEFAULT, order=3):
    """Eqs. (2)-(3): the N3LO pressure, plus the NLO gap term if `Delta` > 0.

    Parameters
    ----------
    mu_B : float or array
        Baryon chemical potential in MeV.
    X : float
        Renormalization scale in units of the natural one, Eq. (4). X = 1 is
        Lambda_bar = 2 mu_B/3; `X_RANGE` is the sweep that makes the band.
    Delta : float
        The CFL gap in MeV, GIVEN rather than solved. Zero is unpaired.
    c0 : float
        The unknown four-loop constant; see the module docstring before
        changing it.
    order : {2, 3}
        3 is N3LO, Eq. (2). 2 stops at alpha_s^2 (N2LO), without c0.

    Returns
    -------
    float or array, MeV/fm^3.
    """
    if order not in (2, 3):
        raise ValueError(f"order must be 2 (N2LO) or 3 (N3LO), not {order!r}")
    mu_B = np.asarray(mu_B, dtype=float)
    coupling = alpha_s(2.0 * X * mu_B / 3.0)
    a = coupling / np.pi
    L = np.log(3.0 * a)
    lnX = np.log(X)
    p_free = free_pressure(mu_B)

    series = 1.0 - 2.0 * a - 3.0 * a ** 2 * (L + 3.0 * lnX + 5.0021)
    if order == 3:
        series = series + 9.0 * a ** 3 * (
            11.0 / 12.0 * L ** 2 + (-6.5968 - 3.0 * lnX) * L
            + (5.1342 + 2.0 / 3.0 * c0 - 18.284 * lnX - 4.5 * lnX ** 2))
    unpaired = p_free * series

    if Delta == 0.0:
        return unpaired

    gamma_1 = 4.0 + 40.9 * coupling
    return unpaired + p_free * gamma_1 * (3.0 * Delta / mu_B) ** 2


def band(mu_B, Delta=0.0, c0=C0_DEFAULT, x_range=X_RANGE, n_x=25, order=3):
    """The envelope of `pressure` over the scale sweep: (lower, upper).

    Two arrays shaped like `mu_B`, in MeV/fm^3. The width is the reported size
    of the missing orders, not a statistical uncertainty.

    Raises below `MU_B_MIN`, where the series is not quoted: a band drawn there
    is a picture of the expansion failing, and returning it silently would let
    it be read as a prediction. A caller who wants exactly that picture asks
    `pressure` for it, one X at a time.
    """
    mu_B = np.asarray(mu_B, dtype=float)
    if np.any(mu_B < MU_B_MIN):
        raise ValueError(
            f"the pQCD series is not quoted below mu_B = {MU_B_MIN} MeV "
            f"(at X = {x_range[0]} that is already alpha_s = "
            f"{float(alpha_s(2.0 * x_range[0] * MU_B_MIN / 3.0)):.2f}); "
            f"asked for {np.min(mu_B)} MeV")

    scanned = np.array([pressure(mu_B, X, Delta, c0, order)
                        for X in np.linspace(x_range[0], x_range[1], n_x)])
    return scanned.min(axis=0), scanned.max(axis=0)


# =============================================================================
# B. NLO AT ANY FLAVOUR POTENTIALS AND TEMPERATURE
# =============================================================================
#: MeV. The MSbar strange-quark mass at 2 GeV that fixes the invariant mass of
#: Eq. (9); the value [2] run from.
M_S_2GEV = 93.8

#: The phases `pressure_from_mu` evaluates.
PHASES = ("unpaired", "2SC", "CFL")

#: MeV. The reference potential of the gap power law, Eq. (11).
MU_B_GAP_REF = 2600.0

#: MeV. The central-difference step of `thermo_from_mu`. P is smooth on the
#: scale of mu itself, so the truncation error is (h/mu)^2 ~ 1e-11 and the
#: round-off error in the density ~ 1e-16 mu/h ~ 1e-11 as well.
FD_STEP = 0.01

N_COLOURS = 3
N_GLUONS = N_COLOURS ** 2 - 1
N_FLAVOURS = 3
C_F = N_GLUONS / (2.0 * N_COLOURS)
T_F = N_FLAVOURS / 2.0

#: zeta'(-1)/zeta(-1), zeta'(-3)/zeta(-3) and zeta'(2)/zeta(2) of B.1b.
ZETA_RATIO_M1 = 1.9850537244054111506
ZETA_RATIO_M3 = 0.64542916293291613733
ZETA_RATIO_2 = -0.5699609930945328064

#: The constant delta of the soft expansion f(x), [5] Eq. (11).
HTL_DELTA = -0.8563832

#: T/m_E above which `pressure_from_mu(order=2)` refuses: f(x) is carried to
#: O(x^2) and the next term is O(x^(8/3)) (B.1b).
X_HTL_MAX = 0.25

#: MeV. The temperature at which `order=2` evaluates T = 0: the ln T of p_3
#: and p_HTL cancel, and the O(T^2 ln T) remainder is ~1e-8 of P (B.1b).
T_FLOOR = 0.1

#: B_2k, k = 1..8, for the asymptotic series of `_hurwitz_zeta_derivative`.
_BERNOULLI_2K = (1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6,
                 -3617 / 510)
_FACTORIAL_2K = (2, 24, 720, 40320, 3628800, 479001600, 87178291200,
                 20922789888000)


class PQCDThermo(NamedTuple):
    """Eq. (14): the thermodynamics of one phase at given potentials.

    P and eps in MeV/fm^3, s and the densities in fm^-3. NaN everywhere when
    the phase does not exist at the requested point.
    """
    P: float
    eps: float
    s: float
    n_B: float
    n_C: float
    n_S: float


def renormalization_scale(mu_q, T=0.0, X=1.0):
    """Eq. (10): Lambda_bar = X sqrt((2 mu_q)^2 + (0.723 x 4 pi T)^2), MeV.

    `mu_q` is the mean quark potential (mu_u + mu_d + mu_s)/3. Equal to part
    A's 2 X mu_B/3 at T = 0 and mu_q = mu_B/3, so one X means one scale in
    both.
    """
    return X * np.sqrt((2.0 * mu_q) ** 2 + (0.723 * 4.0 * np.pi * T) ** 2)


def running_m_s(Lambda_bar, m_s_2GeV=M_S_2GEV):
    """Eq. (9): the MSbar strange mass at the scale Lambda_bar, in MeV.

    The invariant mass is fixed so that the running mass equals `m_s_2GeV` at
    Lambda_bar = 2 GeV; `m_s_2GeV = 0` gives massless strange quarks.
    """
    def shape(scale):
        a = alpha_s(scale) / np.pi
        return a ** (4.0 / 9.0) * (1.0 + 0.895062 * a)

    m_hat = m_s_2GeV / shape(2000.0)
    return m_hat * shape(Lambda_bar)


def gap(mu_q, Delta_star, sigma=0.0):
    """Eq. (11): the zero-temperature gap in MeV at mean quark potential mu_q.

    Delta_star is the gap at 3 mu_q = 2600 MeV and sigma its exponent.
    """
    return Delta_star * (3.0 * mu_q / MU_B_GAP_REF) ** sigma


# --- one flavour and the gluons, natural units (MeV^4) -----------------------
def _gluon_pressure_nat(T, a_s):
    """Eq. (5)."""
    return (8.0 * np.pi ** 2 / 45.0) * T ** 4 * (
        1.0 - 15.0 * a_s / (4.0 * np.pi))


def _massless_flavour_pressure_nat(mu, T, a_s):
    """Eq. (6): one massless flavour, three colours, with antiquarks."""
    thermal = (7.0 / 60.0) * np.pi ** 2 * T ** 4 * (
        1.0 - 50.0 * a_s / (21.0 * np.pi))
    degenerate = (mu ** 2 * T ** 2 / 2.0 + mu ** 4 / (4.0 * np.pi ** 2)) * (
        1.0 - 2.0 * a_s / np.pi)
    return thermal + degenerate


def _massive_exchange_omega_nat(mu, m, a_s, Lambda_bar):
    """Eq. (8): the T = 0 exchange term Omega_1 of one massive flavour."""
    mu = abs(mu)
    if mu <= m:
        return 0.0
    k = np.sqrt(mu ** 2 - m ** 2)
    l = np.log((mu + k) / m)
    bracket = (3.0 * (m ** 2 * l - mu * k) ** 2 - 2.0 * k ** 4
               + m ** 2 * (6.0 * np.log(Lambda_bar / m) + 4.0)
               * (mu * k - m ** 2 * l))
    return a_s * N_GLUONS / (16.0 * np.pi ** 3) * bracket


def _massive_flavour_pressure_nat(mu, T, m, a_s, Lambda_bar):
    """Eq. (7): one massive flavour, three colours, with antiquarks."""
    if m <= 0.0:
        return _massless_flavour_pressure_nat(mu, T, a_s)
    if T > 0.0:
        free_fm = solve_fermi_jel(mu, T, m, 2.0 * N_COLOURS)[1]
    else:
        free_fm = solve_fermi_t0(mu, m, 2.0 * N_COLOURS)[1]
    # ponytail: the thermal exchange term is the massless one; its
    # O(alpha_s m^2 T^2) mass dependence is dropped. Upgrade: Gorda and
    # Saeppi [7], if T/mu ~ 0.1 and m_s/mu ~ 0.1 ever stop being small.
    thermal_exchange = -a_s * (5.0 * np.pi * T ** 4 / 18.0
                               + mu ** 2 * T ** 2 / np.pi)
    return (free_fm * hc3
            - _massive_exchange_omega_nat(mu, m, a_s, Lambda_bar)
            + thermal_exchange)


# --- beyond NLO, B.1b, natural units (MeV^4) ---------------------------------
def _hurwitz_zeta_derivative(n, a, shift=12, n_terms=8):
    """d/ds zeta(s, a) at s = -n, for complex `a` (scalar or array).

    The recurrence zeta(s, a) = sum_{k<N} (a+k)^-s + zeta(s, a+N) moves the
    argument to |a+N| >= N, where the asymptotic (Euler-Maclaurin) series
    with n_terms Bernoulli numbers converges; differentiated term by term in
    s. 1e-10 against mpmath over the arguments B.1b uses.
    """
    a = np.asarray(a, dtype=complex)
    s = -float(n)
    total = np.zeros_like(a)
    for k in range(shift):
        total -= (a + k) ** -s * np.log(a + k)
    b = a + shift
    log_b = np.log(b)
    total += -b ** (1 - s) * log_b / (s - 1) - b ** (1 - s) / (s - 1) ** 2
    total += -0.5 * b ** -s * log_b
    for k in range(1, n_terms + 1):
        factors = [s + j for j in range(2 * k - 1)]
        rising = np.prod(factors)
        d_rising = sum(np.prod(factors[:j] + factors[j + 1:])
                       for j in range(len(factors)))
        total += (_BERNOULLI_2K[k - 1] / _FACTORIAL_2K[k - 1]
                  * b ** (-s - 2 * k + 1) * (d_rising - rising * log_b))
    return total


def _aleph(n, z):
    """aleph(n, z) = zeta'(-n, z) + (-1)^(n+1) zeta'(-n, z*) of [14]."""
    return (_hurwitz_zeta_derivative(n, z)
            + (-1) ** (n + 1) * _hurwitz_zeta_derivative(n, np.conj(z)))


def _three_loop_nat(mu, T, Lambda_bar):
    """p_3 of (10a): [5] Eq. (B4) for massless flavours at potentials `mu`
    (one per flavour) and T > 0, its 1/eps pole dropped. Times g^4 it is the
    O(g^4) term of the unresummed pressure."""
    m = np.asarray(mu, dtype=float) / (2.0 * np.pi * T)
    z = 0.5 - 1j * m
    L = np.log(Lambda_bar / (4.0 * np.pi * T))
    a0, a1, a2, a3 = (_aleph(n, z) for n in range(4))
    gamma = np.euler_gamma
    C_A = N_COLOURS
    per_flavour = (
        C_A ** 2 * (194 / 3 * L + 116 / 5 + 4 * gamma - 38 / 3 * ZETA_RATIO_M3
                    + 220 / 3 * ZETA_RATIO_M1)
        + C_A * T_F * (
            (169 / 3 + 600 * m ** 2 - 528 * m ** 4) * L + 1121 / 60 + 8 * gamma
            + 2 * (127 + 48 * gamma) * m ** 2 - 644 * m ** 4
            + 268 / 15 * ZETA_RATIO_M3 + 4 / 3 * (11 + 156 * m ** 2) * ZETA_RATIO_M1
            + 24 * (52 * a3 + 144j * m * a2 + (17 - 92 * m ** 2) * a1
                    + 4j * m * a0))
        + C_F * T_F * (
            3 / 4 * (1 + 4 * m ** 2) * (35 + 332 * m ** 2)
            - 24 * (1 - 12 * m ** 2) * ZETA_RATIO_M1
            - 144 * (12j * m * a2 - 2 * (1 + 8 * m ** 2) * a1
                     - 1j * m * (1 + 4 * m ** 2) * a0))
        + T_F ** 2 * (
            4 / 3 * (1 + 12 * m ** 2) * (5 + 12 * m ** 2) * L + 1 / 3 + 4 * gamma
            + 8 * (7 + 12 * gamma) * m ** 2 + 112 * m ** 4
            - 64 / 15 * ZETA_RATIO_M3 - 32 / 3 * (1 + 12 * m ** 2) * ZETA_RATIO_M1
            - 96 * (8 * a3 + 12j * m * a2 - 2 * (1 + 2 * m ** 2) * a1
                    - 1j * m * a0)))
    m_f, m_g = m[:, None], m[None, :]
    z_f, z_g = z[:, None] + 0 * z[None, :], z[None, :]
    z_pp, z_pm = z_f + z_g, z_f + np.conj(z_g)
    cross = (2 * (1 + gamma) * m_f ** 2 * m_g ** 2
             - (_aleph(3, z_pp) + _aleph(3, z_pm)
                + 4j * m_f * (_aleph(2, z_pp) + _aleph(2, z_pm))
                - 4 * m_g ** 2 * _aleph(1, z_f)
                - (m_f + m_g) ** 2 * _aleph(1, z_pp)
                - (m_f - m_g) ** 2 * _aleph(1, z_pm)
                - 4j * m_f * m_g ** 2 * _aleph(0, z_f)))
    bracket = (np.sum(per_flavour) / N_FLAVOURS
               + 288 * T_F ** 2 / N_FLAVOURS ** 2 * np.sum(cross))
    return float(np.real(N_GLUONS * T ** 4 / (144 * (4 * np.pi) ** 2)
                         * bracket))


def _higher_order_nat(mu, T, a_s, m_s, Lambda_bar):
    """g^4 p_3 + p_DR + p_HTL + Delta p_DR(m_s) of (10a), at the flavour
    potentials `mu`. T below T_FLOOR is evaluated at T_FLOOR (B.1b)."""
    T = max(T, T_FLOOR)
    g2 = 4.0 * np.pi * a_s
    C_A = N_COLOURS
    m_E2 = g2 / 3.0 * ((N_COLOURS + N_FLAVOURS / 2.0) * T ** 2
                       + 3.0 / (2.0 * np.pi ** 2) * np.sum(np.square(mu)))
    m_E = np.sqrt(m_E2)
    x = T / m_E
    if x > X_HTL_MAX:
        raise ValueError(f"T/m_E = {x:.2f} exceeds X_HTL_MAX = {X_HTL_MAX}: the "
                         f"soft term of order=2 is expanded to O((T/m_E)^2) "
                         f"(B.1b); use order=1")
    gamma = np.euler_gamma
    p_DR = T * (N_GLUONS * m_E ** 3 / (12 * np.pi)
                + N_GLUONS * C_A * g2 * T * m_E2 / (4 * np.pi) ** 2
                * (-0.75 - np.log(Lambda_bar / (2 * m_E)))
                + N_GLUONS * C_A ** 2 * (g2 * T) ** 2 * m_E / (4 * np.pi) ** 3
                * (-89 / 24 - np.pi ** 2 / 6 + 11 / 6 * np.log(2)))
    f_soft = (4 * np.log(x) + 11 - 4 * gamma - 2 * np.pi ** 2 / 3
              + 14 / 3 * np.log(2) + 16 / 3 * np.log(2) ** 2
              + 4 * np.log(np.pi) - HTL_DELTA - 64 * np.pi / 3 * x
              - 32 * np.pi ** 2 / 9 * x ** 2
              * (np.log(x) - np.log(4 / np.pi) - gamma + ZETA_RATIO_2))
    p_HTL = N_GLUONS * m_E2 ** 2 / (256 * np.pi ** 2) * f_soft
    # ponytail: the strange mass enters the static sector only through this
    # O(g^3 m^2) term; its O(g^4 m^2) terms are beyond the order [7].
    mass_DR = -T * N_GLUONS * m_E * g2 * m_s ** 2 / (32 * np.pi ** 3)
    return (g2 ** 2 * _three_loop_nat(mu, T, Lambda_bar) + p_DR + p_HTL
            + mass_DR)


# --- the three phases, natural units (MeV^4) ---------------------------------
def _unpaired_pressure_nat(mu_u, mu_d, mu_s, T, a_s, m_s, Lambda_bar):
    """Eq. (4)."""
    return (_gluon_pressure_nat(T, a_s)
            + _massless_flavour_pressure_nat(mu_u, T, a_s)
            + _massless_flavour_pressure_nat(mu_d, T, a_s)
            + _massive_flavour_pressure_nat(mu_s, T, m_s, a_s, Lambda_bar))


def _two_flavour_sc_pressure_nat(mu_u, mu_d, mu_s, a_s, m_s, Lambda_bar,
                                 Delta):
    """Eq. (12) at T = 0. NaN where 2SC does not exist (gapless)."""
    mu_ud = 0.5 * (mu_u + mu_d)
    mismatch = 0.5 * abs(mu_u - mu_d)
    if Delta <= 0.0 or mismatch > Delta / np.sqrt(2.0):
        return np.nan
    gamma_1 = 4.0 / 3.0 + 9.17 * a_s
    condensation = (3.0 * mu_ud ** 4 / (4.0 * np.pi ** 2)) * gamma_1 * (
        Delta / mu_ud) ** 2
    one_colour_u = _massless_flavour_pressure_nat(mu_u, 0.0, a_s) / N_COLOURS
    one_colour_d = _massless_flavour_pressure_nat(mu_d, 0.0, a_s) / N_COLOURS
    one_colour_paired = (_massless_flavour_pressure_nat(mu_ud, 0.0, a_s)
                         / N_COLOURS)
    return (one_colour_u + one_colour_d            # blue u and d
            + 4.0 * one_colour_paired              # ur, ug, dr, dg
            + _massive_flavour_pressure_nat(mu_s, 0.0, m_s, a_s, Lambda_bar)
            + condensation)


def _cfl_pressure_nat(mu_q, a_s, m_s, Lambda_bar, Delta):
    """Eq. (13) at T = 0. NaN where CFL does not exist (gapless)."""
    if Delta <= m_s ** 2 / (2.0 * mu_q):
        return np.nan
    m_bar = m_s / mu_q
    Delta_bar = Delta / mu_q
    gamma_1 = 4.0 - 4.0 * m_bar ** 2 / 3.0 + 40.9 * a_s
    p_free = 3.0 * mu_q ** 4 / (4.0 * np.pi ** 2)
    # ponytail: rigid in mu_C (no meson condensation, no charged onset at
    # |mu_C| ~ Delta).
    return (_unpaired_pressure_nat(mu_q, mu_q, mu_q, 0.0, a_s, m_s, Lambda_bar)
            + p_free * gamma_1 * Delta_bar ** 2
            - p_free * m_bar ** 4 / 3.0)


# --- public ------------------------------------------------------------------
def pressure_from_mu(mu_B, mu_C=0.0, mu_S=0.0, T=0.0, phase="unpaired", X=1.0,
                     Delta_star=0.0, sigma=0.0, m_s_2GeV=M_S_2GEV, order=2):
    """Eqs. (4)-(13), and (10a) at order=2: the pressure of one phase, in
    MeV/fm^3.

    Parameters
    ----------
    mu_B, mu_C, mu_S, T : float
        Conserved-charge potentials and temperature in MeV.
    phase : {"unpaired", "2SC", "CFL"}
    X : float
        Renormalization scale in units of the natural one, Eq. (10).
    Delta_star, sigma : float
        The zero-temperature gap at mu_B + mu_S = 2600 MeV (MeV) and its
        power-law exponent, Eq. (11). Ignored by "unpaired".
    m_s_2GeV : float
        The MSbar strange mass at 2 GeV that fixes Eq. (9), in MeV.
    order : {1, 2}
        1 is NLO, Eqs. (4)-(13). 2 adds the higher orders of B.1b: the
        complete O(g^5) pressure [5] with the strange mass of [7].

    Returns NaN -- a return value, not an exception -- where a paired phase
    does not exist (gapless). Raises ValueError for 2SC or CFL at T > 0,
    where no pQCD result exists (module docstring, B.2), and at order=2 for
    T/m_E > X_HTL_MAX.
    """
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}; expected one of {PHASES}")
    if order not in (1, 2):
        raise ValueError(f"order must be 1 (NLO) or 2 (O(g^5)), not {order!r}")
    if phase != "unpaired" and T > 0.0:
        raise ValueError(f"no pQCD pressure for {phase} at T > 0: the NLO "
                         f"pairing term is known at T = 0 only (see B.2)")
    mu_u, mu_d, mu_s = quark_potentials(mu_B, mu_C, mu_S)
    mu_q = (mu_u + mu_d + mu_s) / 3.0
    Lambda_bar = renormalization_scale(mu_q, T, X)
    a_s = float(alpha_s(Lambda_bar))
    m_s = float(running_m_s(Lambda_bar, m_s_2GeV))

    if phase == "unpaired":
        P_nat = _unpaired_pressure_nat(mu_u, mu_d, mu_s, T, a_s, m_s,
                                       Lambda_bar)
    elif phase == "2SC":
        P_nat = _two_flavour_sc_pressure_nat(mu_u, mu_d, mu_s, a_s, m_s,
                                             Lambda_bar,
                                             gap(mu_q, Delta_star, sigma))
    else:
        P_nat = _cfl_pressure_nat(mu_q, a_s, m_s, Lambda_bar,
                                  gap(mu_q, Delta_star, sigma))
    if order == 2 and np.isfinite(P_nat):
        # the locked phase sees one potential; the others their own
        mu = (mu_q,) * 3 if phase == "CFL" else (mu_u, mu_d, mu_s)
        P_nat += _higher_order_nat(mu, T, a_s, m_s, Lambda_bar)
    return P_nat / hc3


def thermo_from_mu(mu_B, mu_C=0.0, mu_S=0.0, T=0.0, phase="unpaired", X=1.0,
                   Delta_star=0.0, sigma=0.0, m_s_2GeV=M_S_2GEV, order=2):
    """Eq. (14): P, eps, s and the charge densities of one phase.

    Same arguments as `pressure_from_mu`. The densities and s are central
    differences of that one pressure, with step `FD_STEP` (s = 0 at T = 0:
    the terms of P odd in T cancel at small T [5]); eps is the Euler
    relation. Returns a `PQCDThermo`, NaN throughout where the phase does
    not exist.
    """
    def P(dB=0.0, dC=0.0, dS=0.0, dT=0.0):
        return pressure_from_mu(mu_B + dB, mu_C + dC, mu_S + dS, T + dT,
                                phase, X, Delta_star, sigma, m_s_2GeV, order)

    h = FD_STEP
    P0 = P()
    n_B = (P(dB=h) - P(dB=-h)) / (2.0 * h)
    n_C = (P(dC=h) - P(dC=-h)) / (2.0 * h)
    n_S = (P(dS=h) - P(dS=-h)) / (2.0 * h)
    if T > 0.0:
        h_T = min(h, 0.1 * T)
        s = (P(dT=h_T) - P(dT=-h_T)) / (2.0 * h_T)
    else:
        s = 0.0 if np.isfinite(P0) else np.nan
    eps = -P0 + T * s + mu_B * n_B + mu_C * n_C + mu_S * n_S
    return PQCDThermo(P0, eps, s, n_B, n_C, n_S)
