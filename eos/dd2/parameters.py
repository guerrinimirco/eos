"""
parametrization.py
====================
DD2 parametrization container and construction routes.

Routes implemented:
    default()             — published DD2 table (Typel et al. 2010,
                            Tables II–III)
    from_microscopic(...) — user-supplied coefficients; dependent a_i, d_i derived
                            from the internal constraints when omitted

The inverse maps that build a Parameters from physical observables live one
layer up, where they can solve saturated matter: `nmp.from_nmp` for the
nuclear-matter parameters.

Every construction is validated in __post_init__ (the M0 ingest gate):
positivity, f_i(1)=1 and d_i=1/sqrt(3 c_i) to INGEST_TOL.

Units: n_sat in fm^-3, masses in MeV, couplings dimensionless.
"""
import math
from dataclasses import dataclass

from eos.general.physics_constants import hc3
from eos.dd2.couplings import (
    rational_f, rational_df, rho_f, rho_df, derived_a, derived_d, SU6_HYPERON,
    DD2Y_HYPERON, MULTIPLET, SIGMA_STAR_COUNT, vector_ratios,
)

#: Ingest-identity tolerance: the published table obeys the internal
#: constraints to 6 significant digits.
INGEST_TOL = 2.0e-6


@dataclass(frozen=True)
class Parameters:
    n_sat: float                 # fm^-3 (also the coupling reference density)
    m_n: float                   # MeV
    m_p: float                   # MeV
    m_sigma: float               # MeV
    m_omega: float               # MeV
    m_rho: float                 # MeV
    gamma_sigma: float           # Gamma_sigma(n_sat)
    a_sigma: float
    b_sigma: float
    c_sigma: float
    d_sigma: float
    gamma_omega: float           # Gamma_omega(n_sat)
    a_omega: float
    b_omega: float
    c_omega: float
    d_omega: float
    gamma_rho: float             # Gamma_rho(n_sat)
    a_rho: float                 # exponential slope
    #: The two optional rho shape terms of `couplings.rho_f`, both zero in
    #: DD2: b_rho >= 0 steepens the fall above saturation, 0 <= f_rho_inf < 1
    #: is the coupling's high-density limit. They are what lets the inverse
    #: map impose K_sym; the exponential alone fixes it once L_sym is set.
    b_rho: float = 0.0
    f_rho_inf: float = 0.0
    m_phi: float = 1019.45       # MeV, hidden-strange vector (inert w/o hyperons)
    #: The hidden-strange SCALAR sigma* (the f0(980), at the 975 MeV of
    #: Schaffner & Mishustin, PRC 53, 1416 (1996)) and its Lambda coupling
    #: x_sigma*L = g_sigma*L/g_sigmaN, inheriting f_sigma:
    #: Gamma_sigma*Y(n_B) = x_sigma*Y Gamma_sigmaN(n_B). Sigma and Xi follow by
    #: s-quark counting (`couplings.SIGMA_STAR_COUNT`); the nucleon does not
    #: couple. Zero IS the statement that there is no sigma* sector -- the
    #: coupling carries it, as for the phi, so there is no flag. Fit it to the
    #: Lambda-Lambda interaction with `nmp.from_lambda_lambda_potential`.
    m_sigma_star: float = 975.0
    x_sigma_star_Lambda: float = 0.0
    #: Hyperon single-particle potentials in SNM at saturation [MeV] (report
    #: §2.4b); the scalar hyperon couplings are inverted from these.
    U_Lambda: float = -30.0
    U_Sigma: float = 30.0
    U_Xi: float = -18.0          # DD2Y (Marques 2017); -14 is SFHoY
    #: Per-hyperon SCALAR coupling data, hashable tuple of rows
    #: (name, mass [MeV], x_sigma); empty for nucleon-only params. x_sigma =
    #: g_sigmaY/g_sigmaN is the one hyperon ratio fitted to a measurement --
    #: the single-particle potential U_Y above -- and so the one that is
    #: stored. The VECTOR ratios are not stored: they are SU(6) times the nine
    #: factors below, read through `hyperon_coupling_map`.
    hyperon_couplings: tuple = ()
    #: SU(6)-breaking factors for the hyperon VECTOR couplings, one per
    #: (meson, multiplet) pair: x_MY = y_M_Y * SU(6). y = 1 everywhere IS
    #: SU(6), which is DD2Y. Nine, not three, because a published set may
    #: break omega and phi differently from rho -- SFHoY leaves rho at SU(6)
    #: while scaling omega and phi (Fortin, Oertel & Providencia 2018 §2.2).
    #: `y_phi_*` multiplies a NEGATIVE ratio, so a factor above one makes
    #: g_phiY more negative; `y_phi_* = 0` is a set with no phi sector at all.
    #: See `couplings.vector_ratios`.
    y_omega_Lambda: float = 1.0
    y_omega_Sigma: float = 1.0
    y_omega_Xi: float = 1.0
    y_rho_Lambda: float = 1.0
    y_rho_Sigma: float = 1.0
    y_rho_Xi: float = 1.0
    y_phi_Lambda: float = 1.0
    y_phi_Sigma: float = 1.0
    y_phi_Xi: float = 1.0
    #: Δ-isobar coupling ratios x_iΔ = Γ_iΔ/Γ_iN (; free params,
    #: literature x_Δσ~1.0–1.3, x_Δω~1.0). Δ has S=0, so no φ coupling.
    #: Inert unless SpeciesFlags.deltas is on. Defaults: Δ couples like the
    #: nucleon to σ/ω/ρ (within the literature range; override per model).
    x_Delta_sigma: float = 1.0
    x_Delta_omega: float = 1.0
    x_Delta_rho: float = 1.0
    #: Nucleon-mass convention of the uniform-matter kernel:
    #: "average"  — both nucleons carry (m_n+m_p)/2. Convention of
    #:              the published-table convention, and the one the
    #:              regression gates are stated against.
    #: "physical" — per-species m_n, m_p (HS(DD2)/CompOSE convention;
    #:              needed for <0.1% isovector agreement with the tables).
    nucleon_mass_mode: str = "average"

    def kernel_masses(self):
        """(m_kernel_n, m_kernel_p) per the nucleon_mass_mode convention."""
        if self.nucleon_mass_mode == "average":
            m = self.m_nucleon
            return m, m
        return self.m_n, self.m_p

    def __post_init__(self):
        if self.nucleon_mass_mode not in ("average", "physical"):
            raise ValueError(
                f"nucleon_mass_mode must be 'average' or 'physical', "
                f"got {self.nucleon_mass_mode!r}")
        for name in ("n_sat", "m_n", "m_p", "m_sigma", "m_omega", "m_rho",
                     "m_sigma_star",
                     "gamma_sigma", "gamma_omega", "gamma_rho",
                     "c_sigma", "c_omega"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"Parameters: {name} must be > 0, "
                                 f"got {getattr(self, name)}")
        if self.y_rho_Lambda != 1.0:
            raise ValueError(
                f"Parameters: y_rho_Lambda = {self.y_rho_Lambda} scales "
                f"x_rhoLambda = 0 -- the Lambda is an isosinglet and has no rho "
                f"coupling to break, so this factor can only ever be 1")
        if self.b_rho < 0.0:
            raise ValueError(f"Parameters: b_rho must be >= 0, got {self.b_rho} "
                             f"(a negative Gaussian term makes Gamma_rho grow "
                             f"without bound at high density)")
        if not (0.0 <= self.f_rho_inf < 1.0):
            raise ValueError(f"Parameters: f_rho_inf must be in [0, 1), got "
                             f"{self.f_rho_inf}")
        for meson in ("sigma", "omega"):
            a = getattr(self, f"a_{meson}")
            b = getattr(self, f"b_{meson}")
            c = getattr(self, f"c_{meson}")
            d = getattr(self, f"d_{meson}")
            err_f1 = abs(rational_f(1.0, a, b, c, d) - 1.0)
            if err_f1 > INGEST_TOL:
                raise ValueError(
                    f"Parameters: f_{meson}(1) = 1 violated by {err_f1:.2e} "
                    f"(constraint: a_{meson} is dependent on b, c, d)")
            err_d = abs(d - derived_d(c))
            if err_d > INGEST_TOL:
                raise ValueError(
                    f"Parameters: d_{meson} = 1/sqrt(3 c_{meson}) violated "
                    f"by {err_d:.2e} (constraint: f_{meson}''(0) = 0)")

    # ------------------------------------------------------------- properties
    @property
    def m_nucleon(self):
        """Average nucleon mass used by the uniform-matter kernel (MeV)."""
        return 0.5 * (self.m_n + self.m_p)

    @property
    def su6_breaking(self):
        """{multiplet: (y_omega, y_rho, y_phi)} — the nine factors as a table."""
        return {
            "Lambda": (self.y_omega_Lambda, self.y_rho_Lambda, self.y_phi_Lambda),
            "Sigma": (self.y_omega_Sigma, self.y_rho_Sigma, self.y_phi_Sigma),
            "Xi": (self.y_omega_Xi, self.y_rho_Xi, self.y_phi_Xi),
        }

    @property
    def hyperon_coupling_map(self):
        """{name: (mass, x_sigma, x_omega, x_rho, x_phi)}.

        x_sigma comes from the stored row; the three vector ratios are
        derived, SU(6) times the breaking factor of that (meson, multiplet)
        pair, so changing a factor moves the coupling with no second place to
        update. x_phi = g_phiY/g_omegaN inherits f_omega, so
        Gamma_phiY(n_B) = x_phi * Gamma_omegaN(n_B) (DD2Y: density-dependent φ).

        Changing a `y_omega_*` at fixed x_sigma MOVES the potential depth U_Y,
        because U_Y = -Gamma_sigmaY σ + Gamma_omegaY ω0 + Σ^R holds both
        couplings. Re-run `nmp.from_hyperon_potentials` on the rescaled par to
        hold the depths instead; which of the two is held is the caller's
        physics, and is that function's `hold` argument.
        """
        y = self.su6_breaking
        out = {}
        for name, mass, x_sigma in self.hyperon_couplings:
            y_omega, y_rho, y_phi = y[MULTIPLET[name]]
            x_omega, x_rho, x_phi = vector_ratios(name, y_omega, y_rho, y_phi)
            out[name] = (mass, x_sigma, x_omega, x_rho, x_phi)
        return out

    def sigma_star_ratio(self, name):
        """x_sigma*Y = g_sigma*Y/g_sigmaN of hyperon `name`, by s-quark count."""
        return SIGMA_STAR_COUNT[MULTIPLET[name]] * self.x_sigma_star_Lambda

    @property
    def has_sigma_star_coupling(self):
        """True when the hyperons couple to the sigma*: the sector is on
        exactly when x_sigma*L is nonzero and there is an octet to carry it."""
        return bool(self.hyperon_couplings) and self.x_sigma_star_Lambda != 0.0

    @property
    def has_phi_coupling(self):
        """
        True when some hyperon carries a nonzero hidden-strange ratio
        x_phi = g_phiY/g_omegaN. This is what turns the phi field on: the
        sector is carried by its coupling, not by a separate boolean, so
        `y_phi_Lambda = y_phi_Sigma = y_phi_Xi = 0` IS the statement that
        there is no phi sector, since x_phiY = y_phi * SU(6) and the SU(6)
        column has no zero in it. Nucleons do not couple to the phi, so a par
        with no hyperon rows has none.
        """
        return any(row[4] != 0.0
                   for row in self.hyperon_coupling_map.values())

    # ------------------------------------------------------------- couplings
    def couplings_at(self, n_B):
        """
        All couplings and their density derivatives at total baryon density
        n_B [fm^-3].

        Returns:
            (G_sigma, G_omega, G_rho, dG_sigma, dG_omega, dG_rho)
            with G_i dimensionless and dG_i = dGamma_i/dn_B in MeV^-3
            (derivative w.r.t. the natural-unit density n_B * hc^3).
        """
        x = n_B / self.n_sat
        nsat_nat = self.n_sat * hc3
        Gs = self.gamma_sigma * rational_f(x, self.a_sigma, self.b_sigma,
                                           self.c_sigma, self.d_sigma)
        Gw = self.gamma_omega * rational_f(x, self.a_omega, self.b_omega,
                                           self.c_omega, self.d_omega)
        Gr = self.gamma_rho * rho_f(x, self.a_rho, self.b_rho, self.f_rho_inf)
        dGs = self.gamma_sigma * rational_df(x, self.a_sigma, self.b_sigma,
                                             self.c_sigma, self.d_sigma) / nsat_nat
        dGw = self.gamma_omega * rational_df(x, self.a_omega, self.b_omega,
                                             self.c_omega, self.d_omega) / nsat_nat
        dGr = self.gamma_rho * rho_df(x, self.a_rho, self.b_rho,
                                      self.f_rho_inf) / nsat_nat
        return Gs, Gw, Gr, dGs, dGw, dGr

    # ----------------------------------------------------------- constructors
    @classmethod
    def default(cls):
        """Published DD2 table, transcribed verbatim.

        A NEW set is `dataclasses.replace(Parameters.default(), gamma_rho=...)`.
        Eighteen of the fields carry no default, so bare
        field-by-field construction means supplying all eighteen: that is
        deliberate for a DD-RMF, where a coupling is meaningless without the
        four shape coefficients that go with it and a partially specified set
        is a silently wrong one rather than a convenient one. Where the shape
        coefficients follow from the internal constraints, `from_microscopic`
        is the field-by-field route -- it derives the omitted a_i and d_i and
        validates any that are supplied. FROM nuclear-matter parameters:
        `nmp.from_nmp` / `nmp.invert_nmp`.
        """
        return cls(
            n_sat=0.149065,
            m_n=939.56536, m_p=938.27203,
            m_sigma=546.212459, m_omega=783.0, m_rho=763.0,
            gamma_sigma=10.686681, a_sigma=1.357630, b_sigma=0.634442,
            c_sigma=1.005358, d_sigma=0.575810,
            gamma_omega=13.342362, a_omega=1.369718, b_omega=0.496475,
            c_omega=0.817753, d_omega=0.638452,
            gamma_rho=3.626940, a_rho=0.518903,
        )

    @classmethod
    def from_microscopic(cls, *, n_sat, gamma_sigma, b_sigma, c_sigma,
                         gamma_omega, b_omega, c_omega, gamma_rho, a_rho,
                         b_rho=0.0, f_rho_inf=0.0,
                         a_sigma=None, d_sigma=None, a_omega=None, d_omega=None,
                         m_n=939.56536, m_p=938.27203,
                         m_sigma=546.212459, m_omega=783.0, m_rho=763.0):
        """
        User-supplied microscopic coefficients. Omitted a_i/d_i are derived
        from the internal constraints; supplied ones are validated against them.
        Masses default to the DD2 values.
        """
        if c_sigma <= 0.0 or c_omega <= 0.0:
            raise ValueError("Parameters: c_sigma and c_omega must be > 0 "
                             f"(got {c_sigma}, {c_omega})")
        if d_sigma is None:
            d_sigma = float(derived_d(c_sigma))
        if a_sigma is None:
            a_sigma = float(derived_a(b_sigma, c_sigma, d_sigma))
        if d_omega is None:
            d_omega = float(derived_d(c_omega))
        if a_omega is None:
            a_omega = float(derived_a(b_omega, c_omega, d_omega))
        return cls(
            n_sat=n_sat, m_n=m_n, m_p=m_p,
            m_sigma=m_sigma, m_omega=m_omega, m_rho=m_rho,
            gamma_sigma=gamma_sigma, a_sigma=a_sigma, b_sigma=b_sigma,
            c_sigma=c_sigma, d_sigma=d_sigma,
            gamma_omega=gamma_omega, a_omega=a_omega, b_omega=b_omega,
            c_omega=c_omega, d_omega=d_omega,
            gamma_rho=gamma_rho, a_rho=a_rho, b_rho=b_rho, f_rho_inf=f_rho_inf,
        )

    @classmethod
    def named(cls, name):
        """A published set by name.

        'DD2' is the nucleon table `default()` returns; 'DD2Y' adds the
        hyperon octet. They are different parameterisations, not one set read
        through different species flags, so both are listed here.
        """
        known = {"DD2": cls.default, "DD2Y": cls._dd2y}
        if name not in known:
            raise KeyError(f"unknown DD2 parameter set {name!r}; "
                           f"available: {sorted(known)}")
        return known[name]()

    @classmethod
    def _dd2y(cls):
        """
        DD2Y (Marques et al. 2017; Fortin et al. 2017 Table 1): DD2 nucleon
        sector + hyperon octet with the published R-couplings hardcoded (report
        §2.4). Scalar ratios R_sigma = {Λ:0.62, Σ:0.48, Ξ:0.32}; SU(6) vectors
        R_omega, R_rho, R_phi; DD2Y hyperon masses. The φ coupling is
        density-dependent, inheriting f_omega (B4): Γ_phiY(n_B) = x_phi ·
        Γ_omegaN(n_B). This is the bit-exact DD2Y validation setting.

        For non-DD2Y potentials, use `eos.dd2.nmp.from_hyperon_potentials`.
        """
        from dataclasses import replace
        rows = [(name, DD2Y_HYPERON[name]["mass"], DD2Y_HYPERON[name]["R_sigma"])
                for name in SU6_HYPERON]
        return replace(cls.default(), hyperon_couplings=tuple(rows))


def _check_dd2_defaults():
    """Standalone ingest check, mirrors the M0 gate."""
    p = Parameters.default()
    for meson in ("sigma", "omega"):
        a, b, c, d = (getattr(p, f"{k}_{meson}") for k in "abcd")
        print(f"{meson}: |f(1)-1| = {abs(rational_f(1.0, a, b, c, d) - 1.0):.2e}, "
              f"|d - 1/sqrt(3c)| = {abs(d - 1.0 / math.sqrt(3.0 * c)):.2e}")


if __name__ == "__main__":
    _check_dd2_defaults()
