"""Parameter container for the three-flavour NJL model with colour
superconductivity.

Three tiers, and the split is what makes the model usable in an inference run
(CLAUDE.md section 6: MODEL PARAMETERS ARE ARGUMENTS):

  tier 1  fixed by vacuum physics, never sampled -- the RKH set below. These
          are what m_pi, f_pi, m_K and m_eta' bought; re-sampling any one of
          them breaks the vacuum phenomenology the whole model is anchored to,
          and they move only if the entire vacuum fit is redone.
  tier 2  structural choices, declared per run rather than sampled: the
          regularization scheme, the vector-coupling FORM, the lepton content.
          They are fields here because they change the equations, not a number.
  tier 3  the Bayesian vector: eta_D, eta_V (or G_V0/G_S and M_g), eta_V8.

Everything else in the EoS -- mu_3, mu_8, mu_C, the gaps, the masses, the
condensates -- is an internal unknown solved at each (n_B, T), never a
parameter.

    Rehberg, Klevansky, Huefner, Phys. Rev. C 53, 410 (1996)
        [arXiv:hep-ph/9506436]                        -- the RKH set
    Kunkel, Rather et al. [arXiv:2607.11537]          -- the "kunkel" set
    Buballa, Phys. Rept. 407, 205 (2005)              -- the review

Units are MeV powers throughout: Lambda and the masses in MeV, G_S in MeV^-2,
K in MeV^-5. `njl.tex` writes out every equation these enter.
"""
from dataclasses import dataclass

#: The vector-coupling forms `eos.njl.couplings` implements. A structural
#: (tier-2) choice: which one is in use changes the asymptotic sound speed,
#: not merely a number in it.
VECTOR_FORMS = ("constant", "power_law", "gluon_exchange")

#: The fields each vector form reads; every other vector field is inert under
#: it. `gluon_exchange` at M_g = inf is the `constant` form at
#: eta_V = G_V0_over_GS, exactly (`eos.njl.couplings.vector_coupling`).
ACTIVE_VECTOR_FIELDS = {
    "constant": ("eta_V", "eta_V8"),
    "power_law": ("eta_V", "alpha", "n_ref"),
    "gluon_exchange": ("G_V0_over_GS", "M_g"),
}


@dataclass(frozen=True)
class Parameters:
    """One parameter point of the NJL model.

    Frozen, so it is hashable and safely shared between processes; every
    solver takes it as its first argument and none of them reaches for a
    default on the caller's behalf.
    """
    # --- tier 1: the RKH vacuum fit -------------------------------------
    Lambda: float = 602.3            # three-momentum cutoff [MeV]
    GS_Lambda2: float = 1.835        # G_S Lambda^2, dimensionless
    K_Lambda5: float = 12.36         # K Lambda^5, dimensionless
    m_u: float = 5.5                 # current masses [MeV]
    m_d: float = 5.5
    m_s: float = 140.7

    # --- tier 3: the sampled couplings, as ratios to G_S ----------------
    #: eta_D = G_D/G_S. The Fierz value is 0.75. NOTE that eta_D = 1 does NOT
    #: mean "equally strong channels": the condensation costs are
    #: sum_f (M_f - m_f)^2/(8 G_S) in the scalar channel against
    #: sum_eta Delta_eta^2/(4 G_D) in the diquark one, and the factor 2
    #: between them is channel and Fierz counting. eta_D also has to absorb
    #: the 't Hooft--diquark cross-term, which this model omits (section 2.1
    #: of docs/njl_csc_implementation.md); a paper using it should say so.
    #:
    #: THE FIERZ VALUE IS THE WEAKEST OF THE PUBLISHED CHOICES, not the
    #: consensus one. Song, Baym, Hatsuda and Kojo, Phys. Rev. D 100, 034018
    #: (2019) [arXiv:1905.01005] Appendix C read the diquark strength off the
    #: N-Delta mass splitting through the NJL Faddeev calculation of Ishii,
    #: Bentz and Yazaki, Nucl. Phys. A 587, 617 (1995), and get eta_D >~ 1.4;
    #: the QHC19 equation of state uses 1.35-1.65 and Kunkel et al. 1.45. So
    #: the range this model should be sampled over is roughly 0.75 to 1.65,
    #: with the upper half the better motivated. What bounds it from above is
    #: the coupling at which the VACUUM itself would pair, and that bound has
    #: not been computed for this model -- see docs/DEFERRED.md.
    eta_D: float = 0.75
    #: eta_V = G_V/G_S, the constant-vector-coupling variant.
    eta_V: float = 0.0
    #: eta_V8 = G_V8/G_S, the flavour-OCTET vector coupling,
    #: -G_V8 sum_{a=1..8} [(qbar gamma^mu lambda_a q)^2 + (axial)^2].
    #:
    #: The singlet G_V(qbar gamma^mu q)^2 shifts every flavour by the same
    #: Sigma_V, so at fixed n_B it cancels from beta equilibrium, neutrality
    #: and the gap equations: it stiffens the equation of state and moves no
    #: composition, no mass and no gap. The octet is the other chirally
    #: symmetric vector invariant. Its mean fields couple to n_u - n_d and
    #: n_u + n_d - 2 n_s, so it charges matter for unequal flavour
    #: populations and brings the s quark in earlier. It vanishes identically
    #: in gapped CFL, where n_u = n_d = n_s.
    #:
    #: Reference values, all with this normalisation:
    #:   0                   the singlet-only model of Kunkel et al. and MUSES
    #:   1.5 eta_V           nonet symmetry (OZI rule): singlet and octet of one
    #:                       U(3) coupling, which ideal omega-phi mixing and
    #:                       m_rho ~ m_omega support in vacuum
    #:   1/2 with eta_V=1/3  the Fierz rearrangement of the colour-current
    #:                       interaction -g(qbar gamma^mu lambda^c q)^2,
    #:                       Buballa, Phys. Rept. 407, 205 (2005), Eq. (A.16)
    #: Ferreira, Pereira and Providencia [arXiv:2105.06239] call the same
    #: coupling G_rho and vary it in 0-0.8 G_S.
    #: CONSTANT only: a density-dependent octet is not implemented, and a
    #: non-zero eta_V8 with any other `vector_form` raises.
    eta_V8: float = 0.0

    # --- tier 2: structural choices -------------------------------------
    #: Which G_V(n_q) form `eos.njl.couplings` evaluates. "constant" is
    #: eta_V G_S; the other two are functions of the state and carry a
    #: rearrangement self-energy (see `couplings.py`).
    vector_form: str = "constant"
    #: Power-law variant G_V = G_V0 (n_ref/n_q)^alpha. alpha = 2/3 is the
    #: conformal point: there, and only there, the vector term's own pressure
    #: is exactly one third of its own energy density at EVERY density, so
    #: c_s^2 -> 1/3 rather than running away to 1.
    alpha: float = 2.0 / 3.0
    #: The reference quark density of the power-law form [fm^-3]; three times
    #: nuclear saturation density, so G_V0 is the coupling at n_B = n_sat.
    n_ref: float = 0.48
    #: Gluon-exchange variant G_V = G_V0 / [1 + 8 k_F^2/(9 M_g^2)], with
    #: G_V0 = G_V0_over_GS * G_S and a non-perturbative gluon mass M_g. Its
    #: effective exponent reaches 2/3 by itself, with no tuning.
    G_V0_over_GS: float = 0.5
    M_g: float = 500.0               # [MeV]
    #: lambda = Lambda_UV/Lambda, THE REGULARIZATION SWITCH. The Dirac sea is
    #: cut at Lambda whatever lambda is; the medium runs to Lambda_UV, with the
    #: counterterm of `thermodynamics.counterterm` cancelling the logarithmic
    #: divergence a paired medium then carries. lambda = 1 makes that
    #: counterterm identically zero and recovers conventional sharp-cutoff
    #: regularization exactly, which is why the scheme needs no second field
    #: beside this one (CLAUDE.md section 4).
    #:
    #: The default is RG-CONSISTENT. A sharp cutoff at Lambda = 602.3 MeV is
    #: quantitatively safe only for mu << Lambda/2, which is below the
    #: deconfinement onset -- the 2SC gap peaks and then collapses to zero at
    #: mu* = 1.13 Lambda -- so lambda = 1 is for reproducing published
    #: sharp-cutoff results, not for production. Results are lambda-independent
    #: for lambda >~ 5; 10 is what Gholami et al. and Kunkel et al. use.
    lambda_UV: float = 10.0

    def __post_init__(self):
        """Refuse a parameter point no equation here is defined at.

        Checked when the set is BUILT -- by the constructor, `named` or
        `dataclasses.replace` -- so a malformed point never reaches a solve
        and a sampler learns of it at the call that made it. Only values are
        policed, not which fields a vector form reads: a field the declared
        form does not read (see `ACTIVE_VECTOR_FIELDS`) is inert, and a caller
        may carry any value in it.

        `eta_V8` is the one exception, because it is not an alternative way of
        writing the singlet coupling -- it is a second channel. Under a
        density-dependent singlet form a non-zero octet would have to be either
        silently dropped or run at a constant strength beside a running
        singlet, and neither is a model anyone has written down, so it raises.
        """
        if self.vector_form not in VECTOR_FORMS:
            raise ValueError(f"unknown vector_form {self.vector_form!r}; "
                             f"eos.njl implements {list(VECTOR_FORMS)}")
        if self.lambda_UV < 1.0:
            raise ValueError(
                f"eos.njl needs lambda = Lambda_UV/Lambda >= 1; got "
                f"{self.lambda_UV}. The medium is integrated to Lambda_UV and "
                f"the Dirac sea to Lambda, so lambda < 1 would cut the medium "
                f"BELOW the vacuum -- not a regularization anyone has defined. "
                f"lambda = 1 is conventional sharp-cutoff regularization")
        positive = {"Lambda": self.Lambda, "GS_Lambda2": self.GS_Lambda2,
                    "n_ref": self.n_ref, "M_g": self.M_g}
        for name, value in positive.items():
            if not value > 0.0:
                raise ValueError(f"eos.njl Parameters.{name} must be > 0; "
                                 f"got {value}")
        non_negative = {"K_Lambda5": self.K_Lambda5, "m_u": self.m_u,
                        "m_d": self.m_d, "m_s": self.m_s, "eta_D": self.eta_D,
                        "eta_V": self.eta_V, "eta_V8": self.eta_V8,
                        "alpha": self.alpha,
                        "G_V0_over_GS": self.G_V0_over_GS}
        for name, value in non_negative.items():
            if not value >= 0.0:
                raise ValueError(f"eos.njl Parameters.{name} must be >= 0; "
                                 f"got {value}")
        if self.eta_V8 != 0.0 and self.vector_form != "constant":
            raise NotImplementedError(
                f"eos.njl: the octet vector coupling eta_V8 = {self.eta_V8} "
                f"is implemented with vector_form='constant' only, got "
                f"{self.vector_form!r}. A density-dependent octet is not "
                f"implemented (docs/DEFERRED.md); set eta_V8 = 0 or use the "
                f"constant singlet form")

    # ------------------------------------------------------------ derived
    @property
    def G_S(self):
        """Scalar coupling [MeV^-2]."""
        return self.GS_Lambda2 / self.Lambda ** 2

    @property
    def K(self):
        """'t Hooft determinant coupling [MeV^-5]."""
        return self.K_Lambda5 / self.Lambda ** 5

    @property
    def G_D(self):
        """Diquark coupling [MeV^-2]."""
        return self.eta_D * self.G_S

    @property
    def G_V8(self):
        """Flavour-octet vector coupling [MeV^-2]."""
        return self.eta_V8 * self.G_S

    @property
    def current_masses(self):
        """(m_u, m_d, m_s) [MeV], in the flavour order of `eos.general.pairing`."""
        return (self.m_u, self.m_d, self.m_s)

    @property
    def Lambda_medium(self):
        """The cutoff on the MEDIUM integrals [MeV], lambda times Lambda.

        The Dirac sea keeps the vacuum cutoff whatever lambda is; only the
        medium integral is taken to the larger scale, which is the whole
        content of RG consistency.
        """
        return self.lambda_UV * self.Lambda

    # ------------------------------------------------- published sets
    @classmethod
    def default(cls):
        """The shipped set: RKH, Fierz eta_D = 0.75, no vector coupling.

        RG-consistent regularization at lambda = 10. The scheme and the
        couplings are separate choices and this changes only the scheme:
        Kunkel's couplings arrive by name, through `named("rg_njl1")`.

        `replace(Parameters.default(), lambda_UV=1.0)` is the sharp-cutoff
        model every verified number in docs/njl_csc_implementation.md section 7
        was produced at.
        """
        return cls()

    @classmethod
    def named(cls, name):
        """One of the published sets; see `PUBLISHED_SETS` for what each is."""
        if name not in PUBLISHED_SETS:
            raise KeyError(f"unknown NJL parameter set {name!r}; published: "
                           f"{sorted(PUBLISHED_SETS)}")
        return cls(**PUBLISHED_SETS[name])


#: The published parameter points.
#:
#:   rkh              the shipped default (see `Parameters.default`): the RKH
#:                    vacuum fit, Fierz eta_D = 0.75, no vector coupling.
#:   rg_njl1          Gholami et al.'s "parameter set 1", eta_D = 1.45 and
#:                    eta_V = 0.7 -- the SOFT one of the three RG-NJL sets, and
#:                    the set Kunkel, Rather et al. [arXiv:2607.11537] use for
#:                    their proto-neutron-star study. With the default
#:                    lambda = 10 this reproduces that model rather than merely
#:                    borrowing its couplings, which is what the sharp-cutoff
#:                    version of this entry could only do.
#:   kunkel           an alias of `rg_njl1`, kept because that is what the set
#:                    was called before the regularization caught up with it.
#:   gluon_exchange   the recommended vector variant: the gluon-exchange form
#:                    of Song et al. [arXiv:1905.01005] Eq. (23), whose
#:                    effective exponent reaches the conformal 2/3 without
#:                    tuning. It gives a sound-speed peak near
#:                    n_B ~ 0.65 fm^-3 followed by an approach to 1/3 from
#:                    above, which is the shape a compact-star EoS wants.
_RG_NJL1 = dict(eta_D=1.45, eta_V=0.7)

PUBLISHED_SETS = {
    "rkh": {},
    "rg_njl1": _RG_NJL1,
    "kunkel": _RG_NJL1,
    "gluon_exchange": dict(vector_form="gluon_exchange",
                           G_V0_over_GS=0.5, M_g=500.0),
}
