"""
couplings.py
====================
DD2 density-dependent coupling functionals (Typel et al., PRC 81, 015803 (2010)).

Isoscalar mesons (sigma, omega), rational Typel–Wolter form:
    Gamma_i(n) = Gamma_i(n_sat) * f_i(x),   x = n/n_sat,
    f_i(x) = a_i * (1 + b_i (x+d_i)^2) / (1 + c_i (x+d_i)^2)

Isovector rho, exponential form with two optional shape terms:
    Gamma_rho(n) = Gamma_rho(n_sat) * f_rho(x)
    f_rho(x) = f_inf + (1 - f_inf) exp[-a_rho (x-1) - b_rho (x-1)^2]
f_inf = b_rho = 0 is the published DD2 exponential. f_inf is the high-density
limit of the coupling (b_rho = 0 is the "y" form, y = 1 - f_inf, of Sanson,
Malik & Providencia, arXiv:2606.21617, Eq. 5); b_rho > 0 makes it fall faster
than exponential. Either frees f''_rho(1), and with it K_sym, from the
exponential's f'' = f'^2.

Internal constraints (used to derive dependent coefficients):
    f_i(1) = 1     =>  a_i = (1 + c_i (1+d_i)^2) / (1 + b_i (1+d_i)^2)
    f_i''(0) = 0   =>  d_i = 1 / sqrt(3 c_i)
"""
import numpy as np


def rational_f(x, a, b, c, d):
    """f_i(x) for the isoscalar sigma/omega couplings."""
    u = (x + d) ** 2
    return a * (1.0 + b * u) / (1.0 + c * u)


def rational_df(x, a, b, c, d):
    """df_i/dx (exact closed form)."""
    return 2.0 * a * (b - c) * (x + d) / (1.0 + c * (x + d) ** 2) ** 2


def rational_d2f(x, a, b, c, d):
    """d2f_i/dx2 (exact closed form)."""
    u = (x + d) ** 2
    return 2.0 * a * (b - c) * (1.0 - 3.0 * c * u) / (1.0 + c * u) ** 3


def rational_d3f(x, a, b, c, d):
    """d3f_i/dx3 (exact closed form)."""
    u = (x + d) ** 2
    return (-24.0 * a * c * (b - c) * (x + d) * (1.0 - c * u)
            / (1.0 + c * u) ** 4)


def rational_d4f(x, a, b, c, d):
    """d4f_i/dx4 (exact closed form).

    f = ab/c - (a(b-c)/c) / (1 + w), w = c(x+d)^2, so every derivative is the
    Lorentzian's times -a(b-c)/c; its fourth is 24 c^2 (1 - 10w + 5w^2)/(1+w)^5.
    """
    w = c * (x + d) ** 2
    return (-24.0 * a * c * (b - c) * (1.0 - 10.0 * w + 5.0 * w * w)
            / (1.0 + w) ** 5)


def rho_f(x, a_rho, b_rho=0.0, f_inf=0.0):
    """f_rho(x) = f_inf + (1 - f_inf) exp[-a_rho (x-1) - b_rho (x-1)^2]."""
    u = x - 1.0
    return f_inf + (1.0 - f_inf) * np.exp(-a_rho * u - b_rho * u * u)


def rho_df(x, a_rho, b_rho=0.0, f_inf=0.0):
    """df_rho/dx."""
    u = x - 1.0
    g = np.exp(-a_rho * u - b_rho * u * u)
    return -(1.0 - f_inf) * (a_rho + 2.0 * b_rho * u) * g


def rho_d2f(x, a_rho, b_rho=0.0, f_inf=0.0):
    """d2f_rho/dx2."""
    u = x - 1.0
    g = np.exp(-a_rho * u - b_rho * u * u)
    slope = a_rho + 2.0 * b_rho * u
    return (1.0 - f_inf) * (slope * slope - 2.0 * b_rho) * g


def derived_d(c):
    """Dependent coefficient d_i from the f_i''(0)=0 constraint."""
    return 1.0 / np.sqrt(3.0 * c)


def derived_a(b, c, d):
    """Dependent coefficient a_i from the f_i(1)=1 constraint."""
    u = (1.0 + d) ** 2
    return (1.0 + c * u) / (1.0 + b * u)


# =============================================================================
# HYPERON COUPLINGS
# =============================================================================
_SQRT2 = 1.4142135623730951

#: SU(6) isoscalar-vector and isovector ratios x_iY = Gamma_iY / Gamma_iN,
#: and the hidden-strange ratio x_phiY = g_phiY / g_omegaN (; φ has
#: no nucleon coupling, so it is normalised to g_omegaN). In DD2Y φ inherits the
#: ω density dependence f_omega, so x_phiY multiplies Gamma_omegaN(n_B):
#: Gamma_phiY(n_B) = x_phiY * Gamma_omegaN(n_B). These vector ratios ARE the
#: Fortin et al. 2017 Table 1 R_omega, R_rho, R_phi columns (printed rounded:
#: 0.33 = 1/3, -0.47 = -sqrt2/3, -0.94 = -2 sqrt2/3).
SU6_HYPERON = {
    #             x_omega  x_rho   x_phi = g_phi/g_omegaN
    "Lambda": dict(x_omega=2.0 / 3.0, x_rho=0.0, phi_over_omegaN=-_SQRT2 / 3.0),
    "Sigma+": dict(x_omega=2.0 / 3.0, x_rho=2.0, phi_over_omegaN=-_SQRT2 / 3.0),
    "Sigma0": dict(x_omega=2.0 / 3.0, x_rho=2.0, phi_over_omegaN=-_SQRT2 / 3.0),
    "Sigma-": dict(x_omega=2.0 / 3.0, x_rho=2.0, phi_over_omegaN=-_SQRT2 / 3.0),
    "Xi0": dict(x_omega=1.0 / 3.0, x_rho=1.0, phi_over_omegaN=-2.0 * _SQRT2 / 3.0),
    "Xi-": dict(x_omega=1.0 / 3.0, x_rho=1.0, phi_over_omegaN=-2.0 * _SQRT2 / 3.0),
}

#: DD2Y primary-source per-hyperon data (Fortin, Oertel & Providência 2017,
#: Table 1; Marques et al., PRC 96, 045806 (2017)): the fitted scalar ratio
#: R_sigma = g_sigmaY/g_sigmaN and the DD2Y hyperon masses [MeV]. The vector
#: ratios come from SU6_HYPERON (the same table's R_omega,R_rho,R_phi). Hardcoded
#: for bit-exact DD2Y; the U_Y-potential inversion below regenerates R_sigma
#: (with U_Xi = -18 MeV) and is the route for non-DD2Y potentials.
DD2Y_HYPERON = {
    "Lambda": dict(mass=1115.683, R_sigma=0.62),
    "Sigma+": dict(mass=1190.0, R_sigma=0.48),
    "Sigma0": dict(mass=1190.0, R_sigma=0.48),
    "Sigma-": dict(mass=1190.0, R_sigma=0.48),
    "Xi0": dict(mass=1314.83, R_sigma=0.32),
    "Xi-": dict(mass=1321.68, R_sigma=0.32),
}

#: Which SU(6) multiplet each hyperon belongs to, and hence which of the nine
#: breaking factors y_M_H scales its vector couplings.
MULTIPLET = {
    "Lambda": "Lambda", "Sigma+": "Sigma", "Sigma0": "Sigma",
    "Sigma-": "Sigma", "Xi0": "Xi", "Xi-": "Xi",
}


def vector_ratios(name, y_omega, y_rho, y_phi):
    """(x_omega, x_rho, x_phi) of hyperon `name`: SU(6) times a free factor.

        x_omegaY = y_omega * SU6_HYPERON[name]["x_omega"]
        x_rhoY   = y_rho   * SU6_HYPERON[name]["x_rho"]
        x_phiY   = y_phi   * SU6_HYPERON[name]["phi_over_omegaN"]

    SU(6) spin-flavour symmetry with ideal omega-phi mixing is a quark-model
    ASSUMPTION, not a measurement, so each vertex carries a factor that a
    sampler may vary; y = 1 is SU(6) exactly. Fortin, Oertel & Providencia,
    PASA 35 (2018) e044 section 2.2 break it multiplet by multiplet in exactly
    this form -- "g_MLambda = 1.5 g_MLambda(SU(6)), g_MSigma = 1.5
    g_MSigma(SU(6)), g_MXi = 1.875 g_MXi(SU(6))" for M = omega and phi -- which
    is the SFHoY set; DD2Y leaves every factor at 1.

    **y_phi multiplies a NEGATIVE ratio** (-sqrt(2)/3 for Lambda and Sigma,
    -2 sqrt(2)/3 for Xi), so y_phi > 1 makes g_phiY MORE negative, not more
    repulsive-looking; the phi repulsion in matter goes as g_phiY^2 and grows
    either way. `y_phi = 0` in every multiplet is how a hyperonic set is built
    with no hidden-strange sector at all.
    """
    su6 = SU6_HYPERON[name]
    return (su6["x_omega"] * y_omega,
            su6["x_rho"] * y_rho,
            su6["phi_over_omegaN"] * y_phi)


#: Hidden-strange SCALAR couplings by s-quark counting: sigma* is the s-sbar
#: member of the scalar nonet, so it couples to a hyperon in proportion to the
#: number of strange quarks it carries -- one in Lambda and Sigma, two in Xi --
#: and not to the nucleon (OZI). The same counting gives the phi its SU(6)
#: column 1 : 1 : 2 (Schaffner et al., Ann. Phys. 235, 35 (1994)).
#: x_sigma*Y = SIGMA_STAR_COUNT[multiplet] * x_sigma*Lambda.
SIGMA_STAR_COUNT = {"Lambda": 1.0, "Sigma": 1.0, "Xi": 2.0}


# =============================================================================
# FLAVOUR SU(3) FOR THE VECTOR COUPLINGS
# =============================================================================
_SQRT3 = 1.7320508075688772
_SQRT6 = 2.449489742783178

#: The member of each multiplet whose SU(6) column the breaking factors are
#: read against; every member of a multiplet shares it.
_REPRESENTATIVE = {"Lambda": "Lambda", "Sigma": "Sigma0", "Xi": "Xi0"}


def su3_vector_ratios(z, alpha_V=1.0):
    """The vector couplings flavour SU(3) assigns, at ideal omega-phi mixing.

    The baryon octet couples to the vector-meson octet through two invariant
    structures, F (commutator) and D (anticommutator), weighted by
    alpha_V = F/(F+D), with octet coupling g8; the singlet couples with g1.
    Ideal mixing, tan(theta_V) = 1/sqrt(2), turns (omega_8, omega_1) into the
    physical omega and phi. With g_omegaN fixed by nuclear matter, what is left
    is z = g8/g1 and alpha_V:

        den      = sqrt6 + z (4 alpha_V - 1)
        x_omegaL = (sqrt6 - 2 z (1 - alpha_V)) / den
        x_omegaS = (sqrt6 + 2 z (1 - alpha_V)) / den
        x_omegaX = (sqrt6 - z (1 + 2 alpha_V)) / den
        x_phiL   = (-sqrt3 - 2 sqrt2 z (1 - alpha_V)) / den
        x_phiS   = (-sqrt3 + 2 sqrt2 z (1 - alpha_V)) / den
        x_phiX   = (-sqrt3 - sqrt2 z (1 + 2 alpha_V)) / den
        x_phiN   = (-sqrt3 + sqrt2 z (4 alpha_V - 1)) / den

    every ratio taken against the nucleon's omega coupling (Weissenborn,
    Chatterjee & Schaffner-Bielich, PRC 85, 065802 (2012), Eqs. 10-11;
    Athira et al., arXiv:2608.20989, Eqs. 26-32). The rho is the octet's
    isovector member, so it moves with alpha_V too: x_rhoS/x_rhoS(SU6) =
    alpha_V and x_rhoX/x_rhoX(SU6) = 2 alpha_V - 1 (same references, Eqs.
    33-35), and x_rhoL = 0 by isospin whatever alpha_V is.

    SU(6) is alpha_V = 1 AND z = 1/sqrt(6), and it is the one point where
    x_phiN = 0. alpha_V = 1 is what the time-like coupling to the conserved
    SU(3) currents gives -- those currents are pure F -- and it is also what
    makes Lambda and Sigma, which share their uds content, couple equally to
    the omega. z is the remaining freedom, and it is not innocent: away from
    1/sqrt(6) the phi couples to the nucleon, which is OZI violation.
    Estimates of the vector phiNN coupling put |x_phiN| at a few percent
    (Palomar & Oset, nucl-th/0208013), i.e. z within ~0.37-0.45, and
    |x_phiN| <= 0.2 already confines z to ~[0.26, 0.61] of the [0, 2/sqrt6]
    that keeps every omega coupling repulsive. So x_phiN is returned, so that
    a prior can be put on it directly.

    Returns {"N": (1, x_phiN), "Lambda": (x_omega, x_phi), "Sigma": ...,
    "Xi": ..., "rho": (y_rho_Sigma, y_rho_Xi)}.
    """
    den = _SQRT6 + z * (4.0 * alpha_V - 1.0)
    a1 = 1.0 - alpha_V
    a2 = 1.0 + 2.0 * alpha_V
    return {
        "N": (1.0, (-_SQRT3 + _SQRT2 * z * (4.0 * alpha_V - 1.0)) / den),
        "Lambda": ((_SQRT6 - 2.0 * z * a1) / den,
                   (-_SQRT3 - 2.0 * _SQRT2 * z * a1) / den),
        "Sigma": ((_SQRT6 + 2.0 * z * a1) / den,
                  (-_SQRT3 + 2.0 * _SQRT2 * z * a1) / den),
        "Xi": ((_SQRT6 - z * a2) / den, (-_SQRT3 - _SQRT2 * z * a2) / den),
        "rho": (alpha_V, 2.0 * alpha_V - 1.0),
    }


def su3_breaking_factors(z, alpha_V, m_omega, m_phi):
    """The SU(6)-breaking factors that put `su3_vector_ratios` into dd2.

    dd2 couples the nucleon to the omega only. For z != 1/sqrt(6) SU(3) gives
    it a phi coupling x_phiN too, and in uniform mean-field matter that is
    EXACTLY a rotation of the (omega, phi) pair, not new physics to wire in.
    Both fields are algebraic and share the density dependence f_omega, so
    every baryon's vector self-energy, the field energy and the
    rearrangement term depend on the couplings only through

        M_BC = x_omegaB x_omegaC / m_omega^2 + x_phiB x_phiC / m_phi^2,

    and M is unchanged by a rotation of the 2-vectors (x_omegaB/m_omega,
    x_phiB/m_phi). The rotation that takes the nucleon's phi component to zero
    is, with r = (m_omega/m_phi)^2 and kappa^2 = 1 + x_phiN^2 r,

        Gamma_omegaN  ->  kappa Gamma_omegaN
        x_omegaB      ->  (x_omegaB + x_phiN r x_phiB) / kappa^2
        x_phiB        ->  (x_phiB - x_phiN x_omegaB) / kappa^2

    The first line needs nothing: kappa Gamma_omegaN is the coupling nucleonic
    matter sees, which is what `nmp.invert_nmp` returns from the NMPs
    (Weissenborn et al., Eq. 14). The other two are what this returns, as
    factors on the SU(6) column. The fields a solve reports, omega0 and phi0,
    are then the rotated pair. Every BARYON quantity is unchanged. The thermal
    kaon's omega shift, which reads x_omegaL, is not: it is an
    additive-quark estimate in any case, and the difference is O(x_phiN).

    The Deltas are not rotated, and that is a statement about them: with
    x_phiDelta = 0 in the rotated frame, the Delta couples to the same
    omega-phi combination as the nucleon, x_Delta_omega times it -- in
    physical couplings (x_omega, x_phi) = x_Delta_omega (1, x_phiN). That is
    the quark-model reading for a non-strange baryon (it shares the nucleon's
    light-quark content), so whatever OZI violation z puts in the nucleon, the
    Delta carries in the same proportion.
    """
    su3 = su3_vector_ratios(z, alpha_V)
    r = (m_omega / m_phi) ** 2
    a = su3["N"][1]
    kappa2 = 1.0 + a * a * r
    out = {}
    for multiplet, member in _REPRESENTATIVE.items():
        x_omega, x_phi = su3[multiplet]
        su6 = SU6_HYPERON[member]
        out[f"y_omega_{multiplet}"] = ((x_omega + a * r * x_phi) / kappa2
                                       / su6["x_omega"])
        out[f"y_phi_{multiplet}"] = ((x_phi - a * x_omega) / kappa2
                                     / su6["phi_over_omegaN"])
    out["y_rho_Sigma"], out["y_rho_Xi"] = su3["rho"]
    return out


#: Which measured potential each hyperon's scalar coupling is fitted to.
_POTENTIAL_KEY = {
    "Lambda": "U_Lambda", "Sigma+": "U_Sigma", "Sigma0": "U_Sigma",
    "Sigma-": "U_Sigma", "Xi0": "U_Xi", "Xi-": "U_Xi",
}


def scalar_ratio_from_potential(U_Y, x_omega, Gs_N_sat, Gw_N_sat,
                                sigma_sat, omega0_sat, SigmaR_sat):
    """
    x_sigmaY = Gamma_sigmaY / Gamma_sigmaN(n_sat) from the hyperon potential in
    SNM at saturation:

        U_Y = -Gamma_sigmaY sigma + Gamma_omegaY omega0 + Sigma^R   (all at n_sat)

    Gamma_omegaY = x_omega Gamma_omegaN(n_sat). One linear equation per hyperon.
    """
    Gamma_sigmaY = (x_omega * Gw_N_sat * omega0_sat + SigmaR_sat - U_Y) / sigma_sat
    return Gamma_sigmaY / Gs_N_sat


def potential_from_scalar_ratio(x_sigma, x_omega, Gs_N_sat, Gw_N_sat,
                                sigma_sat, omega0_sat, SigmaR_sat):
    """
    The single-particle potential in SNM at saturation of a baryon whose
    coupling ratios are (x_sigma, x_omega). The same equation as
    `scalar_ratio_from_potential`, read the other way:

        U_Y = -x_sigma Gamma_sigmaN sigma + x_omega Gamma_omegaN omega0 + Sigma^R

    A ratio can be chosen directly instead of inverted from a depth, and then
    this is what says which depth was chosen with it. The two directions are
    exact inverses of one another, which is what `verify/` checks.
    """
    return (-x_sigma * Gs_N_sat * sigma_sat
            + x_omega * Gw_N_sat * omega0_sat + SigmaR_sat)

