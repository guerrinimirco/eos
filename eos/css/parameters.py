"""The CSS parameters: three numbers that fix a constant-speed-of-sound phase.

    P(mu_B) = B [ (mu_B/mu0)^(1 + 1/cs2) - 1 ],      B = eps_star cs2/(1 + cs2)

is the one pressure whose sound speed is the same number at every density,
written so that each parameter is a physical statement on its own:

    mu0       mu_B at P = 0. For matter that is self-bound there, it is the
              energy per baryon of a lump at rest, E/A|_{P=0} = mu0, so the
              Bodmer-Witten window is a cut on this one number.
    eps_star  the energy density at P = 0: the surface density of a bare star,
              and the scale every stellar quantity follows (M, R ~ eps_star^-1/2).
    cs2       c_s^2 = dP/deps, constant, in (0, 1].

The baryon density at P = 0 is n0 = eps_star/mu0, and above it the matter
obeys P = cs2 (eps - eps_star). The three are independent: binding (mu0) and
stiffness (cs2) are separate dials here, which is exactly what a bag-like
quark model does not give.

Parameters are ALWAYS arguments -- a `Parameters` instance passed to every
call -- never module-level constants, and the dataclass is frozen.

References: J. L. Zdunik, Astron. Astrophys. 359, 311 (2000) for the linear
self-bound form; M. G. Alford, S. Han and M. Prakash, Phys. Rev. D 88, 083013
(2013) for the constant-sound-speed parametrization of quark matter. See
`css.md`.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Parameters:
    """One CSS parameter set.

    Attributes:
        name: label carried into table headers and figure legends
        mu0: baryon chemical potential at P = 0 (MeV)
        eps_star: energy density at P = 0 (MeV/fm^3)
        cs2: the squared sound speed, constant (dimensionless, 0 < cs2 <= 1)
    """
    name: str = "css_default"
    mu0: float = 900.0
    eps_star: float = 300.0
    cs2: float = 0.5

    def __post_init__(self):
        for field_name in ("mu0", "eps_star"):
            value = getattr(self, field_name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"Parameters: {field_name} must be a positive "
                                 f"finite number, got {value}")
        if not 0.0 < self.cs2 <= 1.0:
            raise ValueError(f"Parameters: cs2 must lie in (0, 1] -- causal and "
                             f"mechanically stable -- got {self.cs2}")

    @property
    def B(self) -> float:
        """The vacuum pressure -P(mu_B -> 0) [MeV/fm^3]: eps_star cs2/(1+cs2).

        For cs2 = 1/3 it is the bag constant and eps_star = 4B, the MIT
        surface; the name is kept because that is the limit it generalises.
        """
        return self.eps_star * self.cs2 / (1.0 + self.cs2)

    @property
    def n0(self) -> float:
        """The baryon density at P = 0 [fm^-3], eps_star/mu0."""
        return self.eps_star / self.mu0

    @classmethod
    def default(cls) -> "Parameters":
        """mu0 = 900 MeV, eps_star = 300 MeV/fm^3, cs2 = 0.5.

        No published set: CSS is a parametrization, and which point is right
        is what an inference decides. This is the repository's frozen working
        point -- absolutely stable (mu0 below the 930.4 MeV of iron), with
        n0 = 1/3 fm^-3, about twice saturation.
        """
        return cls()

    @classmethod
    def named(cls, name: str) -> "Parameters":
        """A parameter set by name. CSS ships one, the working point."""
        known = {"css_default": cls.default}
        if name not in known:
            raise KeyError(f"unknown CSS parameter set {name!r}; "
                           f"available: {sorted(known)}")
        return known[name]()
