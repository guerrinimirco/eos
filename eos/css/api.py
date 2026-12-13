"""The uniform model API for CSS: eos_point, eos_table, eos_response.

CSS has one mode, `beta_eq_neutrinoless`, read as what the parametrization is
of: cold, neutral, beta-equilibrated matter whose pressure is P(mu_B). It has
no composition, so the other modes -- each of which holds a fraction -- have
nothing to hold, and each raises naming itself. T = 0 is the only temperature.

Nothing iterates: the state at a density is a closed form, so non-convergence
cannot happen and every point is returned converged. A malformed CALL still
raises before any work, as in every model.

Units at this boundary are fm-based: n_B in fm^-3, potentials in MeV, eps and
P in MeV/fm^3.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from eos.css.parameters import Parameters
from eos.css.species import SpeciesFlags
from eos.css.thermodynamics import mu_from_nB, thermo_from_mu
from eos.general.modes import resolve_leptons
from eos.general.physics_constants import E_per_A_iron
from eos.general.state import PointResult
from eos.general.zero_pressure import ZeroPressurePoint

#: The one mode, and the fractions it holds: none.
MODE_FRACTIONS = {"beta_eq_neutrinoless": ()}


@dataclass(frozen=True)
class CSSPoint:
    """One state. No fractions are carried: CSS has no composition to count."""
    n_B: float
    T: float
    mu_B: float
    P: float
    eps: float
    s: float = 0.0
    mu_C: float = 0.0
    mu_S: float = 0.0
    mu_e: float = 0.0
    cs2: float = float("nan")
    converged: bool = True
    error: float = 0.0


def _check_call(mode, species, T, SnB, conditions):
    """Raise unless the request is one this model can be asked at all."""
    if mode not in MODE_FRACTIONS:
        raise ValueError(
            f"eos.css has no mode {mode!r}: it parametrizes P(mu_B) of cold "
            f"neutral matter, which is 'beta_eq_neutrinoless', and has no "
            f"composition for any other mode to hold")
    if conditions:
        raise ValueError(f"mode {mode!r} takes no fractions; got "
                         f"{sorted(conditions)}")
    if SnB is not None:
        if T is not None and T != 0.0:
            raise ValueError("give exactly one of T / SnB")
        if SnB != 0.0:
            raise NotImplementedError(
                f"eos.css is defined at T = 0, where the only entropy per "
                f"baryon is zero; got SnB = {SnB}")
        T = 0.0
    T = 0.0 if T is None else float(T)
    if T != 0.0:
        raise NotImplementedError(
            f"eos.css is defined at T = 0 only; got T = {T} MeV")
    SpeciesFlags() if species is None else species       # validates on init
    return T


def solve(par, n_B):
    """The state at n_B, in closed form."""
    th = thermo_from_mu(mu_from_nB(n_B, par), par)
    return CSSPoint(n_B=th.n_B, T=0.0, mu_B=th.mu_B, P=th.P, eps=th.eps,
                    cs2=th.cs2)


def eos_point(par, mode, species=None, n_B=None, T=0.0, SnB=None,
              **conditions):
    """One state at n_B [fm^-3]. Test `.ok` before using `.point`."""
    _check_call(mode, species, T, SnB, conditions)
    if n_B is None:
        raise ValueError("n_B is required")
    if not n_B > 0.0:
        raise ValueError(f"n_B must be positive, got {n_B}")
    return PointResult(True, "closed form", solve(par, float(n_B)))


@dataclass
class TableResult:
    """A solved CSS grid: one line, T = 0, the shape every model returns."""
    par: Parameters = field(default_factory=Parameters.default)
    mode: str = "beta_eq_neutrinoless"
    nB: np.ndarray = field(default_factory=lambda: np.empty(0))
    lines: list = field(default_factory=list)
    points: list = field(default_factory=list)


def css_row(point):
    """One state as a flat table row, keyed the way the other quark models key
    theirs. Y_C and Y_S are absent: CSS has no composition to count."""
    return dict(n_B=point.n_B, T=point.T, chi=1.0, phase="Q",
                P=point.P, eps=point.eps, s=point.s, S_per_B=0.0,
                mu_B=point.mu_B, mu_C=point.mu_C, mu_S=point.mu_S,
                mu_e=point.mu_e)


def eos_table(par, mode, species=None, axes=None, fixed=None, leptons=None,
              skip_errors=True, rows=False, progress=None, verbose=False):
    """axes = {'nB': grid, 'T': [0.0]} -> a `TableResult` with one line, or
    with rows=True a list of one flat dict per density.

    `fixed`, `leptons` and `skip_errors` are there so that one call serves
    every model: no fraction can be fixed, the leptons are already inside the
    parametrized P(mu_B) so leptons=False raises, and a closed form has no
    failed point to skip."""
    resolve_leptons(mode, leptons, default=False)
    axes = dict(axes or {})
    nB = np.atleast_1d(np.asarray(axes.pop("nB"), dtype=float))
    temps = np.atleast_1d(np.asarray(axes.pop("T", [0.0]), dtype=float))
    if axes:
        raise ValueError(f"mode {mode!r} has no further axes; got {sorted(axes)}")
    if len(temps) != 1:
        raise NotImplementedError(f"eos.css has one temperature, T = 0; got "
                                  f"{len(temps)} values")
    T = _check_call(mode, species, float(temps[0]), None, dict(fixed or {}))
    started = time.time()
    points = [solve(par, float(n)) for n in nB]
    if progress is None and verbose:
        from eos.general.tabulate import print_progress
        progress = print_progress
    if progress is not None:
        progress({"mode": mode, "line": 1, "n_lines": 1, "temp_key": "T",
                  "temp": T, "fracs": {}, "n_solved": len(points),
                  "n_requested": len(nB), "elapsed_s": time.time() - started})
    if rows:
        return [css_row(p) for p in points]
    return TableResult(par=par, mode=mode, nB=nB, lines=[{"T": T}],
                       points=[points])


RESPONSE_FREEZES = ("equilibrium",)


def eos_response(par, mode, species=None, frozen="equilibrium", n_B=None,
                 T=0.0, **conditions):
    """{'cs2_isothermal': cs2, 'converged': True, 'reason': ...}.

    There is no composition to hold, so 'equilibrium' is the only freeze; at
    T = 0 the isothermal and adiabatic sound speeds coincide. Heat capacities
    and susceptibilities are not defined here and are not returned.
    """
    if frozen != "equilibrium":
        raise NotImplementedError(f"frozen={frozen!r}: CSS has no composition "
                                  f"to hold; implemented: {RESPONSE_FREEZES}")
    _check_call(mode, species, T, None, conditions)
    if n_B is None:
        raise ValueError("n_B is required")
    return {"cs2_isothermal": par.cs2, "converged": True,
            "reason": "closed form"}


def zero_pressure_point(par, species=None):
    """The P = 0 surface, in closed form: n_B = n0, E/A = mu_B = mu0.

    At P = 0 the Euler relation gives eps/n_B = mu_B, so the energy per baryon
    of self-bound CSS matter is mu0 exactly. Y_S is nan, not zero: CSS carries
    no flavour content, so it cannot say whether the surface is strange, and
    the two-flavour half of Bodmer-Witten cannot be asked of it.
    """
    SpeciesFlags() if species is None else species
    return ZeroPressurePoint(
        ok=True, message="closed form", n_B=par.n0, E_per_A=par.mu0,
        mu_B=par.mu0, Y_S=math.nan, mu_S=0.0, identity_error=0.0, P=0.0,
        two_flavour=False, below_iron=par.mu0 < E_per_A_iron)
