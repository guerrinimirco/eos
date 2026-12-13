"""The uniform model API for NJL: eos_point, eos_table, eos_response.

Every model in this repository exposes these three entry points with the same
shape, so one caller -- a table pipeline, a sampler, a downstream package --
drives any of them the same way:

    eos_point(par, mode, species, n_B=..., T=..., ...)   one state
    eos_table(par, mode, species, axes)                  a solved grid
    eos_response(par, mode, species, frozen=..., ...)    second derivatives

Modes are the repository's named equilibria, and NJL closes all four at any
temperature: 'beta_eq_neutrinoless', 'beta_eq_neutrino_trapped', 'fixed_YC',
'fixed_YC_YS'. Conditions are named exactly n_B, T (or SnB), Y_C, Y_S, Y_Le.
Units at this boundary are fm-based: n_B in fm^-3, T and potentials in MeV,
eps and P in MeV/fm^3.

What is NOT a condition is the pairing pattern. Which diquark condensates
survive is an outcome, decided by free energy among the enumerated candidates,
and every returned point carries the winner along with the three gaps, the two
colour potentials and whether the state is gapless. A caller who wants one
particular pattern -- to draw a branch that is not the ground state, say --
passes `patterns=('2SC',)`, which is a restriction on the enumeration rather
than a fifth mode.

NON-CONVERGENCE IS A RETURN VALUE here, not an exception: a sampler walks into
unphysical corners constantly and must be able to score the point and move on.
A malformed CALL still raises -- an unknown mode, a missing fraction, both or
neither of T and SnB, a sector NJL does not implement -- because that is a
programming error a sampler would otherwise re-make a million times.
"""
from dataclasses import dataclass
import math

import numpy as np

from eos.general.basis import quark_charges
from eos.general.physics_constants import hc3
from eos.general.state import PointResult
from eos.general.tabulate import unconverged_response
from eos.general.zero_pressure import (
    N_HI_DEFAULT, N_LO_DEFAULT, N_SCAN_DEFAULT, locate_zero_pressure,
)
from eos.njl.responses import derivatives_from_mu
from eos.njl.solver import MODE_FRACTIONS, solve
from eos.njl.species import (ALL_PATTERNS, SpeciesFlags, pattern_mask,
                             realised_pattern)
from eos.njl.table import TableSpec, build_table, temperature_at_snb
from eos.njl.thermodynamics import (internal_solve, internal_unknowns,
                                    stable_in_gaps, vacuum_solution)


def _check(mode, conditions):
    """Validate the call, and return the fractions the mode consumes.

    The condition names are fixed at n_B, T, Y_C, Y_S, Y_Le, Y_Lmu (CLAUDE.md
    section 5); `leptons` is a flag rather than a condition and reaches the
    entry points as a named argument, so finding it here means a caller still
    routing it through the bag.
    """
    if mode not in MODE_FRACTIONS:
        raise ValueError(f"unknown mode {mode!r}; expected one of "
                         f"{list(MODE_FRACTIONS)}")
    if "Y_Lmu" in conditions:
        raise NotImplementedError(
            "eos.njl does not track the muon lepton family as a conserved "
            "charge; beta_eq_neutrino_trapped takes (n_B, Y_Le, T). The muon "
            "SPECIES is available through SpeciesFlags(muons=True) "
            "(see docs/DEFERRED.md)")
    missing = [k for k in MODE_FRACTIONS[mode] if k not in conditions]
    if missing:
        raise ValueError(f"mode {mode!r} needs {missing}")
    if "leptons" in conditions:
        raise TypeError("leptons is a flag, not a condition; pass it as the "
                        "named argument leptons=")
    extra = [k for k in conditions if k not in MODE_FRACTIONS[mode]]
    if extra:
        raise ValueError(f"mode {mode!r} does not take {extra}")
    return conditions


def eos_point(par, mode, species=None, n_B=None,
              T=None, SnB=None, leptons=None, x0=None, patterns=None,
              backend="reference", pair_nodes_per_panel=None, **conditions):
    """One solved state in a named mode; non-convergence is a return value.

    Parameters
    ----------
    par : Parameters
        The model parameters -- always an argument, never module state.
    mode : str
        One of `MODE_FRACTIONS`.
    species : SpeciesFlags
        The active degrees of freedom. The default is `SpeciesFlags()`,
        which is every flag False (CLAUDE.md section 4): unpaired, no muons,
        no photons, no thermal neutrinos.
    n_B : float
        Baryon density [fm^-3].
    T, SnB : float
        Exactly one of temperature [MeV] or entropy per baryon. SnB is an
        outer one-dimensional solve for T, since the entropy of this model is
        not a variable its residual carries.
    patterns : tuple of str
        Restrict the pairing enumeration to these candidates. The default
        (`DEFAULT_PATTERNS`) enumerates unpaired, 2SC and CFL when the `csc`
        flag is on, and only the unpaired one when it is off; 'uSC', 'dSC'
        and the asymmetric 'free' seed are asked for by name.

        A RESTRICTION IS NOT A GUARANTEE. A pattern declares which gaps are
        free, and a free gap may come out zero, so `patterns=('CFL',)` can
        return a 2SC state -- read `point.pattern_realised`, which names the
        state, rather than `point.pattern`, which names the layout.
    leptons : bool
        For the fixed-fraction modes: whether neutralizing leptons are added,
        so the total system is electrically neutral. With leptons=False the
        result is charged matter, which is what a mixed-phase construction
        needs per pure phase before imposing global neutrality. It is a flag,
        not a condition (CLAUDE.md section 3), so it is a named argument
        rather than a member of `conditions`.
    backend : str
        Which flavour of the nine medium integrals to evaluate, 'reference'
        (default) or 'fast' (CLAUDE.md section 9). The reference path is plain
        NumPy and is what correctness is judged against; 'fast' is the jitted
        kernel of `eos.njl.backends`, checked against it by `verify/` at
        1e-12. The two sum the modes in different orders, so they agree to
        round-off rather than bit for bit -- which is why the default is the
        reference one and `test/baseline` is frozen against it. An unknown
        value raises; 'fast' without numba raises rather than silently
        falling back.

        WHAT IT IS WORTH, measured on a colour-superconducting solve at
        n_B = 1.2 fm^-3 (CPython 3.14.2, numpy 2.3.5): 8.5x at T = 0 and 7.1x
        at T = 30 MeV. Three quarters of an unaccelerated CSC solve is the
        quasiparticle diagonalisation at each quadrature node -- the six 4x4
        blocks and the one 12x12 the 36-state Dirac-basis spectrum decomposes
        into -- which is what the compiled pass replaces.
    pair_nodes_per_panel : int
        Gauss-Legendre nodes per panel of the IN-MEDIUM pairing pass; None
        (the default) keeps the shipped rule of 24. The two vacuum passes of
        the RG split do not take it: they are evaluated at mu* = 0 and T = 0
        whatever the state's temperature, and run on
        `thermodynamics.VACUUM_NODES_PER_PANEL` (12). It is the third speed
        lever after `backend` and `patterns`, and the only one that MOVES
        NUMBERS: the diagonalisation count is linear in it.

        How far it can be lowered depends on T. At T = 0 every kink of the
        integrand sits on a panel edge, and 12 is at the quadrature floor:
        on 200-point beta_eq_neutrinoless tables of `rg_njl1` over n_B = 0.5
        to 1.55 fm^-3 it delivers the default's realised state at every
        density, with P within 5e-9 (2SC and CFL held, both backends; the
        default enumeration, backend='fast'), and builds the default table
        1.31x faster. At T > 0 the panels around each Fermi momentum are
        +-25 T thermal collars, hundreds of MeV wide at T = 20-30 MeV, and
        12 leaves P at up to 1.7e-7 and s at up to 1.4e-6 relative (16: P
        at 2e-9, s at 3e-8). So lowering it is a deliberate act by a caller
        who knows its temperature and has decided what accuracy the answer
        needs.
    conditions :
        The fractions the mode fixes (Y_C, Y_S, Y_Le).
    """
    species = species if species is not None else SpeciesFlags()
    conditions = dict(_check(mode, dict(conditions)))
    if (T is None) == (SnB is None):
        raise ValueError("exactly one of T / SnB must be given")

    if SnB is not None:
        try:
            T = temperature_at_snb(par, mode, n_B, SnB, species, x0,
                                   leptons=leptons, backend=backend,
                                   patterns=patterns,
                                   pair_nodes_per_panel=pair_nodes_per_panel,
                                   **conditions)
        except (RuntimeError, ValueError) as err:
            # An entropy target the model cannot reach is a state that does
            # not exist, not a caller error: CLAUDE.md section 6 wants it
            # scored and stepped over, never raised.
            return PointResult(False, str(err))

    point = solve(par, mode, n_B, T, species, x0, patterns=patterns,
                  leptons=leptons, backend=backend,
                  pair_nodes_per_panel=pair_nodes_per_panel, **conditions)
    if point.converged:
        # The layout solved and the state reached are two different facts, and
        # they differ whenever a pattern's free gap comes out zero. Say both
        # when they disagree, so a caller who restricted the enumeration is
        # told that the restriction was not what it got.
        if point.pattern_realised != point.pattern:
            return PointResult(
                True, f"converged in pattern {point.pattern!r}, which "
                      f"realised {point.pattern_realised!r}", point)
        return PointResult(True, f"converged in pattern {point.pattern!r}",
                           point)
    return PointResult(False,
                       f"residual {point.error:.3e} above the gate at "
                       f"n_B={n_B:g} fm^-3", point)


def eos_table(par, mode, species=None, axes=None,
              fixed=None, leptons=None, skip_errors=True, rows=False,
              progress=None, verbose=False, backend="reference",
              patterns=None, pair_nodes_per_panel=None, solve_nodes=None):
    """A solved grid over {n_B} x {T or SnB} [x fraction axes].

    A thin wrapper over `eos.njl.table.build_table`: axes and fixed follow
    `TableSpec`, the density axis is warm-started with bisected continuation
    through the strange-quark and pairing onsets, and the result feeds
    `eos.astro.tov` and the plotting code directly. skip_errors=True drops
    non-converged points from their line rather than aborting the table.

    progress : callable, invoked once per completed line with
        {mode, line, n_lines, temp_key, temp, fracs, n_solved, n_requested,
        elapsed_s} -- the same dictionary in every model -- plus `pattern`,
        the phase the line ended in.
    verbose : True installs the shared one-line printer as that callback.
    solve_nodes : solve this many densities per BRANCH and interpolate the
        rest, the fast table mode (`eos.njl.table.build_fast_table`). None,
        the default, solves every requested density. `beta_eq_neutrinoless` on
        a temperature axis only; the other modes raise, because the branch
        interpolation needs dP/dmu_B = n_B along the sweep and only beta
        equilibrium gives it (`eos.njl.table.FAST_MODES`). Measured on a 200-point
        csc table over n_B = 0.5 to 1.55 fm^-3: 18 ms/point at eight nodes
        against 6638 fully solved over the enumeration with 'free' in it, eps
        agreeing with the fully solved table to 2.1e-3 at worst and 2.2e-6 in
        the median. `TableSpec`
        carries the rest of the measurement and says where the error sits.
    """
    species = species if species is not None else SpeciesFlags()
    spec = TableSpec(par=par, mode=mode, axes=dict(axes or {}),
                     include=species, fixed=dict(fixed or {}),
                     leptons=leptons, backend=backend, patterns=patterns,
                     pair_nodes_per_panel=pair_nodes_per_panel,
                     solve_nodes=solve_nodes)
    return build_table(spec, skip_errors=skip_errors, rows=rows,
                       progress=progress, verbose=verbose)


#: The freezes `eos_response` implements. Each answers "what is held fixed
#: while the derivative is taken", which is what encodes which reactions are
#: faster than the perturbation. The composition freezes (held Y_i, held Y_C,
#: held Delta) and the susceptibility matrix chi_ab are recorded in
#: docs/DEFERRED.md.
RESPONSE_FREEZES = ("equilibrium",)


def eos_response(par, mode, species=None,
                 frozen="equilibrium", n_B=None, T=0.0, leptons=None,
                 rel_dn=1e-3, dT=0.05, patterns=None, backend="reference",
                 **conditions):
    """Second-derivative quantities at one state.

    frozen='equilibrium' -- nothing is held: the composition re-equilibrates
    under the perturbation, and so does the pairing pattern. Returns

        cs2_isothermal   (dP/dn_B)_T / (deps/dn_B)_T along the mode's own
                         sequence; at T = 0 this is the sound speed
        cs2_adiabatic    the same at fixed entropy per baryon, larger by
                         C_P/C_V; equal to the isothermal one at T = 0
        C_V, C_P         heat capacities per baryon (T > 0 only)
        Gamma_th         thermal index (T > 0 only)

    Both sound speeds are named for the thermal variable they hold, never as a
    bare `cs2` whose meaning would depend on the arguments (CLAUDE.md section
    5). Pass `patterns=('2SC',)` to differentiate within one pattern instead
    of across the enumeration.

    `leptons` is the same flag `eos_point` takes: a named argument rather
    than a member of `conditions` (CLAUDE.md section 5), and it holds through
    every point of the stencil.

    Every result also carries `converged` and `reason`. A stencil point the
    solver cannot reach is NOT an exception: the same dict comes back with
    converged=False and nan in every quantity, so a sampler can score the
    point and move on (CLAUDE.md section 6).
    """
    from eos.njl import responses as _fd

    species = species if species is not None else SpeciesFlags()
    conditions = dict(_check(mode, dict(conditions)))
    if frozen not in RESPONSE_FREEZES:
        raise NotImplementedError(
            f"frozen={frozen!r} is not wired for eos.njl; implemented: "
            f"{RESPONSE_FREEZES}. Holding a composition needs the species "
            f"fractions carried through the solve as constraints, and holding "
            f"the gaps needs Delta fixed against its own equation "
            f"(see docs/DEFERRED.md)")

    # One memo per call: the six response functions share one 6-state
    # stencil and previously re-solved it 18 times between them. Identical
    # arguments re-solve to the identical point, so this changes no number.
    kwargs = dict(patterns=patterns, leptons=leptons, backend=backend,
                  _memo={}, **conditions)
    names = ("cs2_isothermal", "cs2_adiabatic")
    if T > 0.0:
        names += ("C_V", "C_P", "Gamma_th")
    try:
        out = {"cs2_isothermal": _fd.sound_speed_isothermal(
            par, species, mode, n_B, T=T, rel_dn=rel_dn, dT=dT, **kwargs)}
        if T > 0.0:
            out["cs2_adiabatic"] = _fd.sound_speed_adiabatic(
                par, species, mode, n_B, T=T, dT=dT, rel_dn=rel_dn, **kwargs)
            out["C_V"] = _fd.heat_capacity_V(par, species, mode, n_B, T, dT=dT,
                                             rel_dn=rel_dn, **kwargs)
            out["C_P"] = _fd.heat_capacity_P(par, species, mode, n_B, T, dT=dT,
                                             rel_dn=rel_dn, **kwargs)
            out["Gamma_th"] = _fd.thermal_index(par, species, mode, n_B, T,
                                                **kwargs)
        else:
            out["cs2_adiabatic"] = out["cs2_isothermal"]
    except RuntimeError as err:
        return unconverged_response(str(err), names)

    out["converged"] = True
    out["reason"] = "converged"
    return out


def zero_pressure_point(par, species=None, n_lo=N_LO_DEFAULT,
                        n_hi=N_HI_DEFAULT, n_scan=N_SCAN_DEFAULT):
    """E/A at the self-bound surface: P = 0, T = 0, beta_eq_neutrinoless.

    A parametrization whose pressure crosses zero at finite density describes
    SELF-BOUND matter: the phase ends there with no crust below it, and

        E/A = eps/n_B

    at that density is the energy per baryon of a lump of it at rest. The pair
    of numbers this returns for the two flavour contents is the Bodmer-Witten
    window, and it is a two-sided gate on a parameter set:

        three-flavour E/A BELOW the 930.4 MeV of iron
            -- strange quark matter is absolutely stable;
        two-flavour E/A ABOVE it
            -- ordinary nuclei are not already decaying into quark matter.

    A set failing either is excluded, so both are wanted per sample. Which one
    this call returns is decided by `SpeciesFlags.two_flavour`:

        zero_pressure_point(par, SpeciesFlags())                    three
        zero_pressure_point(par, SpeciesFlags(two_flavour=True))    two

    THE CONTENT REQUESTED AND THE CONTENT FOUND CAN DIFFER, and the result
    carries both. A three-flavour request returns whatever strangeness the
    equilibrium actually populated at the surface, which is zero for a set
    whose surface sits below the s quark's threshold; read it off `Y_S`, not
    off `two_flavour`. Y_S is computed here through
    `eos.general.basis.quark_charges`, the shared conserved-charge map, from
    the solved flavour densities.

    The root find is `eos.general.zero_pressure.locate_zero_pressure` over
    this model's own `eos_point`: the locator takes the state as a callable,
    so it is one implementation for every model and imports none of them.
    Non-convergence, and a set with no self-bound surface at all, come back on
    the result (CLAUDE.md section 6); `below_iron` is reported, never
    asserted, because whether a set sits in the window is a property of the
    set rather than an invariant of the code.

    Returns a `ZeroPressurePoint`; test `.ok`.
    """
    flags = SpeciesFlags() if species is None else species

    def point_at(n_B):
        result = eos_point(par, "beta_eq_neutrinoless", flags, n_B=n_B, T=0.0)
        if not result.ok:
            return None
        p = result.point
        # n_B and n_S from the SOLVED flavour densities through the shared
        # conserved-charge map, not from the requested density and not from a
        # cached field: eps was computed at these densities, so this is the
        # n_B that makes eps/n_B the Gibbs energy per baryon the Euler
        # relation names.
        n_B_solved, _, n_S = quark_charges(p.n_u, p.n_d, p.n_s)
        return (p.P, p.eps / n_B_solved, p.mu_B,
                n_S / n_B_solved, p.mu_S)

    return locate_zero_pressure(point_at, two_flavour=flags.two_flavour,
                                n_lo=n_lo, n_hi=n_hi, n_scan=n_scan)


# =============================================================================
# AT FIXED POTENTIALS: EVERY CANDIDATE, AND THE GROUND STATE
# =============================================================================
#: Two candidates whose pressures agree to this fraction are a tie; the tie
#: goes to the one with fewer gaps open.
TIE_RTOL = 1.0e-9


@dataclass(frozen=True)
class MuPoint:
    """One pairing pattern solved at fixed (mu_B, mu_C, mu_S, T).

    STRONG SECTOR ONLY: no leptons, no photons, no thermal neutrinos -- the
    phase does not own them and a caller adds them downstream. Vacuum-
    subtracted (P = eps = 0 in the vacuum) and with no bag shift.

    status
        converged          bool; test it first. When False every other field
                           is the best iterate reached, not a state.
        error              the largest scaled row [dimensionless]; the gate
                           is `eos.general.solve.RESIDUAL_TOL`. nan where the
                           candidate was not solved.
        n_residual_calls   states evaluated by the solve
        n_jacobian_calls   analytic Jacobians taken (0 on the reference
                           backend); counts the one `stable_in_gaps` takes
    pattern
        pattern            the requested layout (which gaps were free)
        pattern_realised   the state the solved gaps ARE
                           (`eos.general.pairing.realised_pattern`); a free
                           gap may come out zero, so a 'CFL' request can
                           realise '2SC'
        gapless            a quasiparticle branch reached zero
        stable_in_gaps     the curvature of Omega in the directions of the
                           realised gaps, the other fields relaxed, is
                           positive definite: a local minimum of Omega in the
                           gaps (`eos.njl.thermodynamics.stable_in_gaps`).
                           False marks a barrier root. None where it is not
                           judged: the reference backend, an unpaired state,
                           a candidate that did not converge, and a state
                           with two gaps open below T = 1 MeV
                           (`thermodynamics.TOUCHING_BELOW_T`).
    inputs
        mu_B, mu_C, mu_S   [MeV], with mu_C = mu_p - mu_n and S = +1 per s
        T                  [MeV]
    thermodynamics
        P                  = -Omega [MeV/fm^3]
        eps                [MeV/fm^3]
        s                  [fm^-3]
        n_B, n_C, n_S      [fm^-3]; n_C is the quark charge (no leptons)
        n_u, n_d, n_s      flavour number densities [fm^-3]
        n_3, n_8           colour densities [fm^-3]; zero in a solved state
    fields
        M                  (M_u, M_d, M_s) [MeV]
        Delta              (Delta_1, Delta_2, Delta_3) [MeV]: d-s, u-s, u-d
        mu_3, mu_8         colour potentials [MeV], T_3 = diag(1,-1,0)/2 and
                           T_8 = diag(1,1,-2)/3 (Buballa's and the MUSES
                           module's lambda_8: mu_8^ours = sqrt(3) mu_8^theirs;
                           their lambda_3: mu_3^ours = 2 mu_3^theirs)
        Sigma_V            singlet vector self-energy [MeV]
        Sigma_V3, Sigma_V8 octet vector self-energies [MeV] on the flavour
                           lambda_3 and lambda_8 densities; zero unless
                           eta_V8 != 0
    audit
        euler_residual     (eps + P - T s - sum_j mu_j n_j)/eps
    warm start
        x                  the free-field vector (`internal_unknowns` order)
        _state             the internal `NJLState`, natural units
    derivatives            None, or the `eos.njl.responses.MuDerivatives` of
                           this state when requested
    """
    converged: bool
    error: float
    n_residual_calls: int
    n_jacobian_calls: int
    pattern: str
    pattern_realised: str
    gapless: bool
    stable_in_gaps: object
    mu_B: float
    mu_C: float
    mu_S: float
    T: float
    P: float
    eps: float
    s: float
    n_B: float
    n_C: float
    n_S: float
    n_u: float
    n_d: float
    n_s: float
    n_3: float
    n_8: float
    M: tuple
    Delta: tuple
    mu_3: float
    mu_8: float
    Sigma_V: float
    Sigma_V3: float
    Sigma_V8: float
    euler_residual: float
    x: np.ndarray
    _state: object = None
    derivatives: object = None


@dataclass(frozen=True)
class MuResult:
    """Every requested candidate at one (mu_B, mu_C, mu_S, T), and the winner.

    candidates    {pattern: MuPoint}, every requested pattern, converged or not
    winner        the MuPoint of largest P among the VALID candidates --
                  converged, and not a barrier root (`stable_in_gaps` False)
                  -- or None if there is none
    ground_state  the winner's realised pattern, or None
    complete      False if any requested candidate failed: the comparison is
                  then over fewer states than were asked for
    ties          the realised states other than the winner's whose P agrees
                  with the winner's to `TIE_RTOL`
    warm          {pattern: x}, the seeds for the next call: every candidate
                  that converged AND held its own layout. One that collapsed
                  onto a rival's root carries nothing, so it starts cold next
                  time and cannot be captured by that root
                  (`eos.njl.solver.warm_start` applies the same rule)
    """
    candidates: dict
    winner: object
    ground_state: object
    complete: bool
    ties: tuple
    warm: dict


def _scalar(name, value):
    """A potential or temperature [MeV], refused if it is an array or not finite."""
    if np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar [MeV]; got an array of "
                        f"shape {np.shape(value)} -- use `line_from_mu` for a "
                        f"line in mu_B")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value}")
    return value


def _checked_patterns(patterns, species):
    """The requested patterns as a tuple, validated against the species flags.

    A malformed request is a programming error and raises: an unknown or
    repeated name, a flag the phase cannot carry, or a pattern the flags
    forbid. `species=None` makes no statement: the phase is three-flavour and
    the names alone say which gaps are free.
    """
    if isinstance(patterns, str):
        patterns = (patterns,)
    patterns = tuple(patterns)
    if not patterns:
        raise ValueError("patterns is empty; name at least one of "
                         f"{ALL_PATTERNS}")
    unknown = [p for p in patterns if p not in ALL_PATTERNS]
    if unknown:
        raise ValueError(f"unknown patterns {unknown}; eos.njl names "
                         f"{ALL_PATTERNS}")
    if len(set(patterns)) != len(patterns):
        raise ValueError(f"a pattern is named twice in {patterns}")
    if species is not None:
        for flag in ("muons", "photons", "thermal_neutrinos"):
            if getattr(species, flag):
                raise ValueError(
                    f"SpeciesFlags({flag}=True): the phase at fixed potentials "
                    f"is the strong sector only and carries no {flag}; add "
                    f"them downstream")
        if not species.csc and any(p != "unpaired" for p in patterns):
            raise ValueError(
                f"patterns {patterns} pair, and SpeciesFlags(csc=False) says "
                f"the colour-superconducting sector is off")
        if species.two_flavour:
            strange = [p for p in patterns
                       if pattern_mask(p)[0] or pattern_mask(p)[1]]
            if strange:
                raise ValueError(
                    f"patterns {strange} condense a diquark containing an s "
                    f"quark, and SpeciesFlags(two_flavour=True) leaves no s "
                    f"quark to pair; the two-flavour patterns are 'unpaired' "
                    f"and '2SC'")
    return patterns


def _seeds(x0, patterns, par):
    """{pattern: vector} from a caller's x0, each checked against its layout."""
    if x0 is None:
        return {}
    if not isinstance(x0, dict):
        if len(patterns) != 1:
            raise ValueError("a bare x0 vector seeds ONE pattern; pass "
                             "{pattern: vector} (MuResult.warm) for several")
        x0 = {patterns[0]: x0}
    seeds = {}
    for pattern, x in x0.items():
        if pattern not in patterns or x is None:
            continue
        x = np.asarray(x, dtype=float)
        expected = len(internal_unknowns(par, pattern))
        if x.shape != (expected,):
            raise ValueError(
                f"x0[{pattern!r}] has shape {x.shape}; the {pattern!r} layout "
                f"of these parameters has {expected} unknowns "
                f"({internal_unknowns(par, pattern)})")
        seeds[pattern] = x
    return seeds


def _mu_point(pattern, inputs, sol=None, derivatives=None):
    """A `MuPoint` from an `InternalSolution`, or an unsolved one."""
    if sol is None:
        nan = float("nan")
        return MuPoint(converged=False, error=nan, n_residual_calls=0,
                       n_jacobian_calls=0, pattern=pattern,
                       pattern_realised=None, gapless=False,
                       stable_in_gaps=None, **inputs, P=nan, eps=nan, s=nan,
                       n_B=nan, n_C=nan, n_S=nan, n_u=nan, n_d=nan, n_s=nan,
                       n_3=nan, n_8=nan, M=(nan,) * 3, Delta=(nan,) * 3,
                       mu_3=nan, mu_8=nan, Sigma_V=nan, Sigma_V3=nan,
                       Sigma_V8=nan, euler_residual=nan,
                       x=np.zeros(0))
    st = sol.state
    n_u, n_d, n_s = (float(n) / hc3 for n in st.n_flavour)
    return MuPoint(
        converged=bool(sol.converged), error=float(sol.error),
        n_residual_calls=sol.n_residual, n_jacobian_calls=sol.n_jacobian,
        pattern=pattern, pattern_realised=realised_pattern(st.Delta),
        gapless=bool(st.gapless), stable_in_gaps=sol.stable_in_gaps, **inputs,
        P=float(st.P), eps=float(st.eps), s=float(st.s),
        n_B=float(st.n_B), n_C=float(st.n_C), n_S=float(st.n_S),
        n_u=n_u, n_d=n_d, n_s=n_s,
        n_3=float(st.n_3) / hc3, n_8=float(st.n_8) / hc3,
        M=tuple(float(m) for m in st.M),
        Delta=tuple(float(d) for d in st.Delta),
        mu_3=float(st.mu_3), mu_8=float(st.mu_8), Sigma_V=float(st.Sigma_V),
        Sigma_V3=float(st.Sigma_V3), Sigma_V8=float(st.Sigma_V8),
        euler_residual=float(st.euler_residual()),
        x=np.asarray(sol.x, dtype=float), _state=st, derivatives=derivatives)


def _candidate(par, pattern, inputs, x0, vac, backend, two_flavour,
               derivatives):
    """One pattern at the given potentials: solved, judged, differentiated."""
    try:
        sol = internal_solve(par, pattern, inputs["mu_B"], inputs["mu_C"],
                             inputs["mu_S"], inputs["T"], x0=x0, vac=vac,
                             backend=backend, two_flavour=two_flavour)
    except (ArithmeticError, ValueError, RuntimeError,
            np.linalg.LinAlgError):
        # a solve that blew up is a candidate that failed, not a malformed
        # call: the call was validated before anything was solved
        return _mu_point(pattern, inputs)
    record = None
    if derivatives and sol.converged:
        record = derivatives_from_mu(
            par, pattern, sol.x, inputs["mu_B"], inputs["mu_C"],
            inputs["mu_S"], inputs["T"], vac, backend=backend,
            two_flavour=two_flavour, state=sol.state)
    return _mu_point(pattern, inputs, sol, record)


def _free_gaps(realised):
    return sum(pattern_mask(realised))


def _ranked(candidates):
    """(winner, ties) among the candidates, as `point_from_mu` documents."""
    valid = [c for c in candidates.values()
             if c.converged and c.stable_in_gaps is not False]
    # One entry per realised STATE: several layouts may land on the same one,
    # and a state is not a better answer for having been found twice. The
    # candidate that asked for it represents it where there is one.
    states = {}
    for c in valid:
        state = c.pattern_realised
        held = states.get(state)
        if held is None or ((c.pattern == state, c.P)
                            > (held.pattern == state, held.P)):
            states[state] = c
    if not states:
        return None, ()
    P_max = max(c.P for c in states.values())
    tied = [c for c in states.values()
            if abs(c.P - P_max) <= TIE_RTOL * abs(P_max)]
    winner = min(tied, key=lambda c: (_free_gaps(c.pattern_realised),
                                      ALL_PATTERNS.index(c.pattern_realised)))
    ties = tuple(c.pattern_realised for c in tied if c is not winner)
    return winner, ties


def _point_from_mu(par, patterns, inputs, seeds, vac, backend, derivatives,
                   two_flavour, skip=()):
    candidates = {}
    for pattern in patterns:
        if pattern in skip:
            candidates[pattern] = _mu_point(pattern, inputs)
            continue
        candidates[pattern] = _candidate(par, pattern, inputs,
                                         seeds.get(pattern), vac, backend,
                                         two_flavour, derivatives)
    winner, ties = _ranked(candidates)
    warm = {p: c.x for p, c in candidates.items()
            if c.converged and c.pattern_realised == p}
    return MuResult(candidates=candidates, winner=winner,
                    ground_state=None if winner is None
                    else winner.pattern_realised,
                    complete=all(c.converged for c in candidates.values()),
                    ties=ties, warm=warm)


def point_from_mu(par, patterns, *, mu_B, mu_C=0.0, mu_S=0.0, T=0.0,
                  x0=None, vac=None, backend="fast", derivatives=False,
                  species=None):
    """Every requested pairing pattern at fixed (mu_B, mu_C, mu_S, T), and the
    ground state among them.

    At fixed potentials the thermodynamic potential is Omega(T, mu; fields),
    and the stable phase is the one of LOWEST Omega -- the LARGEST pressure
    P = -Omega -- among the solutions of the field equations (Buballa, Phys.
    Rept. 407, 205 (2005) [arXiv:hep-ph/0402234], section 5; Ruester et al.,
    PRD 72, 034004 (2005) [arXiv:hep-ph/0503184]). Which diquark condensates
    survive is therefore not something a caller declares: each pattern names
    which gaps are FREE, each is solved at the same potentials
    (`eos.njl.thermodynamics.internal_solve`, colour neutrality closed
    inside), and the pressures decide. This is the conjugate of the
    fixed-density comparison `eos.njl.solver.solve` makes by the free energy
    f = eps - T s; the two agree wherever one phase is stable, and only this
    one is defined inside a first-order transition, where no single phase is
    the ground state at fixed n_B.

    Three rules make the comparison honest:

      * a candidate whose free gaps went to zero has found a state of another
        pattern, and is compared UNDER ITS REALISED NAME; several candidates
        realising one state count once;
      * a barrier root -- a solution of the gap equations that is a maximum
        of Omega in the gaps, `stable_in_gaps` False -- is never the winner;
      * two states within `TIE_RTOL` in P are a tie, and it goes to the one
        with fewer gaps open.

    Parameters
    ----------
    par : Parameters
        Every model number (`eos.njl.parameters`); required.
    patterns : str or tuple of str
        One or several of `ALL_PATTERNS`; required, every one solved.
    mu_B, mu_C, mu_S, T : float [MeV]
        mu_C = mu_p - mu_n is the charge potential of the quarks alone, and
        S = +1 per s quark (CLAUDE.md section 2).
    x0 : None, {pattern: vector} (a previous `MuResult.warm`), or one vector
        when one pattern is named. None starts every pattern cold.
    vac : the `vacuum_solution(par)`, if the caller holds it.
    backend : 'fast' (default: the jitted kernels and the analytic Jacobian)
        or 'reference' (plain NumPy, differenced Jacobian; what correctness is
        judged against). The two agree to round-off on the same root.
    derivatives : attach `eos.njl.responses.MuDerivatives` to every
        converged candidate.
    species : None, or `SpeciesFlags` making a statement about the phase:
        `two_flavour` empties the strange Fermi sea; `csc=False` forbids a
        paired pattern; the lepton and photon flags raise, since the phase
        carries neither.

    Returns a `MuResult`. NON-CONVERGENCE IS A RETURN VALUE -- a candidate
    that fails is present with `converged=False` and makes the result
    `complete=False` -- and a malformed call raises: an unknown pattern,
    T < 0, an array where a scalar belongs, an x0 of the wrong layout.
    """
    patterns = _checked_patterns(patterns, species)
    inputs = dict(mu_B=_scalar("mu_B", mu_B), mu_C=_scalar("mu_C", mu_C),
                  mu_S=_scalar("mu_S", mu_S), T=_scalar("T", T))
    if inputs["T"] < 0.0:
        raise ValueError(f"T must be >= 0; got {inputs['T']}")
    if vac is None:
        vac = vacuum_solution(par)
    two_flavour = bool(species is not None and species.two_flavour)
    return _point_from_mu(par, patterns, inputs, _seeds(x0, patterns, par),
                          vac, backend, derivatives, two_flavour)


def line_from_mu(par, patterns, *, mu_B, mu_C=0.0, mu_S=0.0, T=0.0, x0=None,
                 vac=None, backend="fast", derivatives=False,
                 stop_at_failure=False, species=None):
    """`point_from_mu` along a line of mu_B, each pattern on its own branch.

    `mu_B` is a 1-D array solved IN THE ORDER GIVEN -- a paired branch exists
    at the top of a range and ends somewhere below it, so a line entered at
    its highest mu_B and swept down always seeds each point from a root one
    step away. Every pattern is seeded from ITS OWN last converged vector that
    held its layout (`MuResult.warm`); a candidate that collapsed onto another
    state hands nothing forward, so it cannot be captured by that state's
    root for the rest of the line. The first point starts from `x0`, or cold.

    `stop_at_failure=True` stops a pattern at its first failed solve: it is
    present, unsolved (`n_residual_calls` 0), at every later point, which
    therefore reports `complete=False`. The other arguments are
    `point_from_mu`'s. Returns one `MuResult` per mu_B.
    """
    patterns = _checked_patterns(patterns, species)
    mu_B = np.asarray(mu_B, dtype=float)
    if mu_B.ndim != 1:
        raise TypeError(f"line_from_mu takes a 1-D array of mu_B; got shape "
                        f"{mu_B.shape}")
    if not np.all(np.isfinite(mu_B)):
        raise ValueError("mu_B must be finite")
    fixed = dict(mu_C=_scalar("mu_C", mu_C), mu_S=_scalar("mu_S", mu_S),
                 T=_scalar("T", T))
    if fixed["T"] < 0.0:
        raise ValueError(f"T must be >= 0; got {fixed['T']}")
    if vac is None:
        vac = vacuum_solution(par)
    two_flavour = bool(species is not None and species.two_flavour)
    seeds = _seeds(x0, patterns, par)
    stopped = set()
    results = []
    for value in mu_B:
        inputs = dict(mu_B=float(value), **fixed)
        result = _point_from_mu(par, patterns, inputs, seeds, vac, backend,
                                derivatives, two_flavour, skip=stopped)
        results.append(result)
        for pattern, candidate in result.candidates.items():
            if pattern in stopped:
                continue
            if pattern in result.warm:
                seeds[pattern] = result.warm[pattern]
            if stop_at_failure and not candidate.converged:
                stopped.add(pattern)
    return results
