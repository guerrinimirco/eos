"""
tov_solver.py
=============
TOV (Tolman-Oppenheimer-Volkoff) equation solver with:
- Crust merging (attach/interpolate modes)
- Baryonic mass computation
- Tidal deformability (Love number k2 and Λ)

Units: Natural units (MeV, fm, M_sun, km).
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
from dataclasses import dataclass
from typing import Optional, Tuple, Union
import os

# Import physical constants
from eos.astro.tov.crust import add_crust
from eos.general.state import EOSTable_for_TOV
from eos.general.physics_constants import (
    M_sun_MeV, r_sun_fm, r_sun_km, rho_sol, m_nucleon_MeV
)

# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TOVResult:
    """Result from a single TOV integration."""
    e_c: float          # Central energy density [MeV/fm³]
    n_c: float          # Central baryon density [fm⁻³]
    P_c: float          # Central pressure [MeV/fm³]
    R: float            # Radius [km]
    M: float            # Gravitational mass [M_sun]
    M_b: Optional[float] = None  # Baryonic mass [M_sun]
    k2: Optional[float] = None   # Love number
    Lambda: Optional[float] = None  # Tidal deformability


# =============================================================================
# TOV SOLVER 
# =============================================================================


def _detect_maxwell_construction(eos: EOSTable_for_TOV, 
                                   P_tol: float = 1e-4) -> Optional[Tuple[float, float, float]]:
    """Detect Maxwell construction in EOS (constant-P region).

    The largest plateau only; the solvers treat every one, through
    `find_discontinuities`.
    
    For Maxwell construction, multiple n_B values share the same P.
    This function finds such regions and returns (P_trans, e_onset, e_offset).
    
    Args:
        eos: EOS table
        P_tol: Relative tolerance for detecting constant P
        
    Returns:
        None if no Maxwell construction detected, otherwise (P_trans, e_low, e_high)
        where e_low is the onset (lower density) and e_high is the offset (higher density)
    """
    # Sort by pressure
    idx_P = np.argsort(eos.P)
    P_sorted = eos.P[idx_P]
    eps_sorted = eos.epsilon[idx_P]
    
    # Find duplicate P values (constant P region)
    dP = np.diff(P_sorted)
    P_mean = 0.5 * (P_sorted[:-1] + P_sorted[1:])
    
    # Constant P where |dP/P| < tolerance
    is_constant = np.abs(dP) < P_tol * np.abs(P_mean)
    
    if not np.any(is_constant):
        return None
    
    # Find the largest constant-P region (the mixed phase plateau)
    # Group consecutive constant-P points
    constant_idx = np.where(is_constant)[0]
    if len(constant_idx) == 0:
        return None
    
    # Find contiguous groups
    groups = np.split(constant_idx, np.where(np.diff(constant_idx) != 1)[0] + 1)
    
    # Find the largest group (main phase transition)
    largest_group = max(groups, key=len)
    if len(largest_group) < 2:  # Need at least a few points to be a real Maxwell plateau
        return None
    
    # Get indices of the plateau region
    start_idx = largest_group[0]
    end_idx = largest_group[-1] + 1  # +1 because diff reduces length by 1
    
    P_trans = np.mean(P_sorted[start_idx:end_idx+1])
    # e_low/e_high = the density range spanned by the constant-P plateau. Take
    # min/max explicitly: argsort(P) does NOT order equal-P (plateau) points by
    # ε, so indexing the endpoints can return them swapped, which flips the sign
    # of Δε = e_high - e_low (zeroing the tidal jump) and corrupts the
    # post-transition hadron-branch mask.
    plateau_eps = eps_sorted[start_idx:end_idx+1]
    e_low = float(np.min(plateau_eps))   # onset  (lower ε, hadron side)
    e_high = float(np.max(plateau_eps))  # offset (higher ε, quark side)

    return (P_trans, e_low, e_high)


#: The criterion for a first-order density discontinuity in a tabulated EoS,
#: shared by both backends: consecutive points, sorted by P and then by ε,
#: whose pressures agree to DISC_P_TOL relative while ε rises across them by
#: more than DISC_REL_JUMP of its lower value. A Gibbs (η < 1) mixed phase has
#: P rising through its window and gives none. Any real rise counts: a flat
#: run read as a smooth stretch has no slope for the tidal term to integrate,
#: so a jump left below a threshold is not handled but lost (a 2SC onset with
#: Δε/ε of a few per cent was).
DISC_P_TOL = 1e-6
DISC_REL_JUMP = 1e-6

#: The floor on cs² = dP/dε in the tidal term. The term integrates each
#: cell's change in ε whatever the cell's width, so the floor only guards the
#: division; it is low enough not to cap the steep stretch of a transition
#: resolved by the table.
CS2_FLOOR = 1e-8


def find_discontinuities(P, epsilon, P_tol=DISC_P_TOL, rel_jump=DISC_REL_JUMP):
    """The density discontinuities of a table sorted lexically by (P, ε).

    Each is a run of points at one pressure (a Maxwell plateau) across which
    ε jumps; a table may hold several (H -> 2SC -> CFL has two). Returns
    [(lo, hi)], ascending in P: the indices of the first and the last point
    of each run. Its two sides are the smallest and the largest ε of the
    run, not necessarily ε[lo] and ε[hi]: a solved plateau's pressures wobble
    at round-off, and the sort by P then leaves ε unordered within it.
    """
    dP = np.diff(P)
    P_mid = 0.5 * (P[:-1] + P[1:])
    flat = np.flatnonzero(np.abs(dP) < P_tol * P_mid)
    out = []
    if flat.size:
        # consecutive flat pairs are one plateau
        for grp in np.split(flat, np.flatnonzero(np.diff(flat) != 1) + 1):
            lo, hi = int(grp[0]), int(grp[-1]) + 1
            e_lo, e_hi = np.min(epsilon[lo:hi + 1]), np.max(epsilon[lo:hi + 1])
            if e_hi - e_lo > rel_jump * e_lo:
                out.append((lo, hi))
    return out


def _step_grids(eos: EOSTable_for_TOV):
    """The (P, ε) grid the RHS interpolates when the table has density
    discontinuities, and the discontinuities [(P_d, ε_lo, ε_hi)].

    Each plateau is reduced to its two sides, ε_lo and ε_hi, both at P_d (a
    solved plateau's pressures wobble at round-off; they are set equal), so
    that linear interpolation in P gives the low branch below P_d and the
    dense branch above it: a step, with no point inside the plateau to smear
    ε over a grid cell, and no cell of zero width the tidal term's slope
    could be read from (`_tov_rhs_tidal` takes the cell below a pressure
    equal to a node). The integration stops at P_d, applies the jump in Y
    explicitly, and continues from just below it.
    """
    o = np.lexsort((eos.epsilon, eos.P))
    P, e = eos.P[o].astype(float), eos.epsilon[o].astype(float)
    discs = find_discontinuities(P, e)
    keep = np.ones(P.size, dtype=bool)
    jumps = []
    for lo, hi in discs:
        keep[lo + 1:hi] = False                 # the plateau's interior
        e[lo], e[hi] = np.min(e[lo:hi + 1]), np.max(e[lo:hi + 1])
        jumps.append((float(P[lo]), float(e[lo]), float(e[hi])))
        P[hi] = P[lo]                           # both sides at one pressure
    P, e = P[keep], e[keep]
    return np.ascontiguousarray(P), np.ascontiguousarray(e), jumps


def _create_interpolators(eos: EOSTable_for_TOV) -> Tuple[PchipInterpolator, PchipInterpolator, PchipInterpolator]:
    """Create interpolators for P(e), e(P), n(P).

    Handles Maxwell construction by using only the stable branches:
    - Below P_trans: use the low-density (hadron) branch
    - Above P_trans: use the high-density (quark) branch
    
    For e(P) and n(P), when P has duplicates (constant-P plateau),
    we keep only one point per unique P to ensure strictly increasing x-values.
    """
    # P(epsilon) - epsilon is always unique, just sort
    idx_e = np.argsort(eos.epsilon)
    eps_sorted = eos.epsilon[idx_e]
    P_for_e = eos.P[idx_e]
    # Remove duplicate epsilon values if any (shouldn't happen but be safe)
    _, unique_idx_e = np.unique(eps_sorted, return_index=True)
    eps_unique = eps_sorted[unique_idx_e]
    P_for_e_unique = P_for_e[unique_idx_e]
    P_of_e = PchipInterpolator(eps_unique, P_for_e_unique, extrapolate=True)

    # e(P) and n(P) - need to handle constant P regions
    idx_P = np.argsort(eos.P)
    P_sorted = eos.P[idx_P]
    eps_for_P = eos.epsilon[idx_P]
    nB_for_P = eos.nB[idx_P]
    
    # Remove duplicate P values - keep LAST occurrence (high-density/quark side)
    # This ensures that during TOV integration (from high to low P), 
    # we use the correct branch at the transition
    _, unique_idx_P = np.unique(P_sorted[::-1], return_index=True)
    unique_idx_P = len(P_sorted) - 1 - unique_idx_P  # Convert back to forward indices
    unique_idx_P = np.sort(unique_idx_P)
    
    P_unique = P_sorted[unique_idx_P]
    eps_for_P_unique = eps_for_P[unique_idx_P]
    nB_for_P_unique = nB_for_P[unique_idx_P]
    
    e_of_P = PchipInterpolator(P_unique, eps_for_P_unique, extrapolate=True)
    n_of_P = PchipInterpolator(P_unique, nB_for_P_unique, extrapolate=True)

    return P_of_e, e_of_P, n_of_P


class _CombinedSolution:
    """
    Combines two ODE solutions for phase transition handling.

    When a Maxwell construction phase transition occurs:
    - sol1: integration from center to transition radius (high-density phase)
    - sol2: integration from transition to surface (low-density phase)
    sol1 may itself be a _CombinedSolution, one level per transition.
    """

    def __init__(self, sol1, sol2, r_transition):
        self.sol1 = sol1
        self.sol2 = sol2
        self.r_transition = r_transition
        self.t = np.concatenate([sol1.t, sol2.t[1:]])
        self.y = np.concatenate([sol1.y, sol2.y[:, 1:]], axis=1)
        self.t_events = sol2.t_events

    def sol(self, r):
        """Interpolate solution at radius r."""
        r = np.atleast_1d(r)
        # (n_y, n_r) from either part: a nested part returns its own squeezed
        # values, an ODE solution (n_y, n_r)
        inner = np.reshape(self.sol1.sol(r), (-1, r.size))
        outer = np.reshape(self.sol2.sol(r), (-1, r.size))
        result = np.where(r <= self.r_transition, inner, outer)
        return result.squeeze()


def solve_tov_single(
    e_c: float,
    eos: EOSTable_for_TOV,
    P_of_e: PchipInterpolator,
    e_of_P: PchipInterpolator,
    n_of_P: PchipInterpolator,
    compute_baryonic: bool = True,
    compute_tidal: bool = True,
    r_min: float = 0.001,
    r_max: float = 15.0,
    p_surface: float = 1e-10,
    phase_transition=None,
) -> TOVResult:
    """Solve TOV equations for a single central energy density.

    Args:
        e_c: Central energy density [MeV/fm³]
        eos: EOS table
        P_of_e, e_of_P, n_of_P: Interpolators
        compute_baryonic: Whether to compute baryonic mass
        compute_tidal: Whether to compute tidal deformability
        r_min: Starting radius in r_sun units
        r_max: Maximum radius in r_sun units
        p_surface: Surface pressure threshold (dimensionless)
        phase_transition: The table's first-order density discontinuities,
            [(P_d, e_low, e_high)] as `_step_grids` returns them (a single
            tuple is accepted); None reads the table as given. With them the
            RHS interpolates the step grids of `_step_grids`, the integration
            stops at each P_d the star contains, and Y takes the jump of
            `_dY_discontinuity` there before it continues outward.

    Returns:
        TOVResult with computed quantities
    """
    # Central values
    p0 = float(P_of_e(e_c))
    n_c = float(n_of_P(p0))
    if p0 <= 0:
        raise ValueError(f"Central pressure <= 0 for e_c = {e_c}")

    if phase_transition is None:
        jumps = []
    elif np.ndim(phase_transition[0]) == 0:          # one (P_d, e_low, e_high)
        jumps = [tuple(phase_transition)]
    else:
        jumps = [tuple(j) for j in phase_transition]

    if jumps:
        p_grid, e_interp_p, _ = _step_grids(eos)
    else:
        # Prepare interpolation arrays (sorted by P)
        idx_p = np.argsort(eos.P)
        p_grid = np.ascontiguousarray(eos.P[idx_p])
        e_interp_p = np.ascontiguousarray(eos.epsilon[idx_p])

    # Initial conditions: m0 from the uniform-core expansion; p=1 (=P/p0);
    # Y(0)=2 is the regular l=2 tidal boundary value at the centre.
    m0 = e_c * 4.0 / 3.0 * np.pi * r_min**3 / M_sun_MeV
    y0 = np.array([m0, 1.0, 2.0]) if compute_tidal else np.array([m0, 1.0])

    # Surface detection event
    def surface_event(r, y):
        return y[1] - p_surface
    surface_event.terminal = True
    surface_event.direction = -1

    if compute_tidal:
        def rhs_tov(r, y):
            return _tov_rhs_tidal(r, y, p_grid, e_interp_p, p0, e_c, rho_sol)
    else:
        def rhs_tov(r, y):
            return _tov_rhs_scipy(r, y, p_grid, e_interp_p, p0, e_c, rho_sol)

    # Outward from the centre, one piece per discontinuity the star contains
    # (those below the central pressure, in descending P): each piece stops at
    # the next P_d, where Y takes the jump for Δε = e_high - e_low
    # (Takátsy & Kovács 2020, arXiv:2007.01139) and the next piece starts. A
    # centre sitting on a plateau has a core of zero size and no jump.
    pending = sorted((j for j in jumps if j[0] < p0 * (1.0 - 1e-10)), reverse=True)
    r_start, y_start, sol = r_min, y0, None
    while True:
        events = [surface_event]
        if pending:
            P_d = pending[0][0]

            def transition_event(r, y, P_d=P_d):
                return y[1] - P_d / p0
            transition_event.terminal = True
            transition_event.direction = -1
            events.append(transition_event)
        piece = solve_ivp(rhs_tov, [r_start, r_max], y_start, method='DOP853',
                          events=events, dense_output=True, rtol=1e-10, atol=1e-12)
        sol = piece if sol is None else _CombinedSolution(sol, piece, r_start)
        if not (pending and piece.t_events[1].size > 0):
            break
        P_d, e_low, e_high = pending.pop(0)
        r_start = piece.t_events[1][0]
        state = piece.sol(r_start)                     # [m, p] or [m, p, Y]
        # just below P_d: there ε(P) is the low branch (at P_d itself linear
        # interpolation returns the dense side)
        y_start = np.array([state[0], P_d / p0 * (1.0 - 1e-9)])
        if compute_tidal:
            y_start = np.append(y_start, state[2] + _dY_discontinuity(
                e_high - e_low, r_start, state[0], P_d))

    # Extract results
    r_surface = sol.t_events[0][0] if sol.t_events[0].size > 0 else sol.t[-1]
    surf_state = sol.sol(r_surface)
    M_msun = surf_state[0]
    R_km = r_surface * r_sun_km

    result = TOVResult(e_c=e_c, n_c=n_c, P_c=p0, R=R_km, M=M_msun)

    if compute_baryonic:
        result.M_b = _compute_baryonic_mass(sol, r_surface, p0, n_of_P, M_sun_MeV)

    if compute_tidal:
        # Y at the surface, plus the self-bound ΔY jump (ε_s→0 at P=0; ~0 for
        # ordinary crusts, important for bare quark stars).
        eps_s = _surface_eps_s(eos)
        y_R = float(surf_state[2]) + _dY_discontinuity(eps_s, r_surface, M_msun, 0.0)
        C = M_msun / (2.0 * r_surface)                    # GM/(Rc²), dimensionless
        result.k2, result.Lambda = _love_number(y_R, C)

    return result


def _tov_rhs_scipy(r: float, y: np.ndarray, 
                   p_grid: np.ndarray, e_interp_p: np.ndarray,
                   p0: float, e0: float, rho_s: float) -> np.ndarray:
    """TOV RHS for scipy solver."""
    m, p = y[0], y[1]
    
    if p <= 0.0 or r <= 0.0:
        return np.array([0.0, 0.0])
    
    # Get energy density from pressure
    P_physical = p * p0
    e = np.interp(P_physical, p_grid, e_interp_p)
    
    # dm/dr = 3 * (e / rho_s) * r^2
    dmdr = 3.0 * (e / rho_s) * r * r
    
    # dp/dr from TOV equation (negative sign for pressure decrease outward)
    if abs(r - m) < 1e-30 or r < 1e-30:
        dpdr = 0.0
    else:
        factor1 = 0.5 * (e / p0) * m
        factor2 = 1.0 + (p * p0) / e if e > 0 else 1.0
        factor3 = 1.0 + 3.0 * (p0 / rho_s) * (p * r**3) / m if m > 0 else 1.0
        dpdr = -factor1 * factor2 * factor3 / (r * (r - m))
    
    return np.array([dmdr, dpdr])



def _compute_baryonic_mass(sol, r_surface: float, p0: float,
                           n_of_P: CubicSpline, M_sun: float) -> float:
    """
    Compute baryonic mass.
    
    M_b = m_NB * ∫ 4π r² n_B / √(1 - 2Gm/r) dr
    
    In dimensionless units with r in r_sun and m in M_sun:
    2Gm/r = 2 * (G * M_sun / (r_sun * c²)) * (m/r) = m/r (since r_sun = 2GM_sun/c²)
    """
    # Sample solution
    r_grid = np.linspace(0.001, r_surface, 500)
    m_grid = sol.sol(r_grid)[0]
    p_grid = sol.sol(r_grid)[1]
    
    # Get n_B from pressure
    P_physical = p_grid * p0
    n_grid = np.array([float(n_of_P(P)) for P in P_physical])
    
    # Integrand: 4π r² n_B / √(1 - m/r) in dimensionless units
    # Need to convert r to fm: r_fm = r * r_sun_fm
    # Result should be in MeV, then divide by M_sun
    integrand = np.zeros_like(r_grid)
    for i, (r, m, n) in enumerate(zip(r_grid, m_grid, n_grid)):
        r_fm = r * r_sun_fm
        metric = 1.0 - m / r if r > m else 0.01  # Avoid singularity
        if metric > 0:
            integrand[i] = 4.0 * np.pi * r_fm**2 * n / np.sqrt(metric)
    
    # Integrate (dr in units of r_sun, convert to fm)
    dr_fm = (r_grid[1] - r_grid[0]) * r_sun_fm
    M_b_MeV = m_nucleon_MeV * np.trapezoid(integrand, dx=dr_fm)
    M_b_msun = M_b_MeV / M_sun
    
    return M_b_msun


def _tov_rhs_tidal(r: float, y: np.ndarray,
                   p_grid: np.ndarray, e_interp_p: np.ndarray,
                   p0: float, e0: float, rho_s: float) -> np.ndarray:
    """TOV + tidal RHS: state y = [m, p, Y], returns [dm/dr, dp/dr, dY/dr].

    The first two components are identical to ``_tov_rhs_scipy`` (mass and
    pressure). The third integrates the metric-perturbation variable
    Y(r) = r H'(r)/H(r) of the l=2 static tidal perturbation (Hinderer 2008;
    Damour & Nagar 2009; Postnikov, Prakash & Lattimer 2010):

        r dY/dr + Y² + Y F(r) + r² Q(r) = 0 ,   Y(0) = 2 ,

    F(r) = [1 - 4πr²(ε - P)] / (1 - 2m/r),
    r²Q(r) = 4πr²[5ε + 9P + (ε+P)/(dP/dε)] / (1 - 2m/r)
             - 6/(1 - 2m/r) - [(m + 4πr³P)/(r(1 - 2m/r))]² .

    Everything is written in the module's dimensionless variables (r in r_s,
    m in M_sun, p = P/p0), where 2Gm/rc² → m/r and 4πr²ε → 3(ε/ρ_s)r².

    dε/dP is the slope of the table cell holding P -- the derivative of the
    very ε(P) the mass and pressure equations interpolate, so that the term
    (ε + P) dε/dP integrates across a cell to exactly that cell's change in
    ε. A cs² differenced at the table points and interpolated between them
    does not: across the edge of a soft stretch (a Gibbs mixed phase, a
    steep segment) the integral of 1/cs² over a cell is then off by the log
    of the cs² ratio at its ends, and k2 by percents.
    """
    m, p, Y = y[0], y[1], y[2]

    if p <= 0.0 or r <= 0.0:
        return np.array([0.0, 0.0, 0.0])

    P_physical = p * p0
    e = np.interp(P_physical, p_grid, e_interp_p)          # ε(P) [MeV/fm³]
    # cs² = dP/dε of the cell holding P, causal (≤ 1). Where ε does not rise
    # with P -- outside the table, where np.interp holds it at its end value
    # -- dε/dP = 0 and the term is absent (cs² = ∞).
    i = min(max(int(np.searchsorted(p_grid, P_physical)), 1), p_grid.size - 1)
    dP_cell = p_grid[i] - p_grid[i - 1]
    de_cell = e_interp_p[i] - e_interp_p[i - 1]
    inside = p_grid[0] < P_physical < p_grid[-1]
    if inside and dP_cell > 0.0 and de_cell > 0.0:
        cs2 = min(max(dP_cell / de_cell, CS2_FLOOR), 1.0)
    else:
        cs2 = np.inf

    # --- mass & pressure (same as _tov_rhs_scipy) ---
    e_dl = e / rho_s                                       # ε in ρ_s units
    dmdr = 3.0 * e_dl * r * r
    if abs(r - m) < 1e-30 or r < 1e-30:
        dpdr = 0.0
    else:
        factor1 = 0.5 * (e / p0) * m
        factor2 = 1.0 + (p * p0) / e if e > 0 else 1.0
        factor3 = 1.0 + 3.0 * (p0 / rho_s) * (p * r**3) / m if m > 0 else 1.0
        dpdr = -factor1 * factor2 * factor3 / (r * (r - m))

    # --- tidal Y(r) ---
    denom = r - m
    if denom <= 1e-12 * r:
        denom = 1e-12 * r
    ratio_pe = (p * p0) / e if e > 0 else 0.0             # P/ε
    metric_fac = r / denom                                # 1/(1 - m/r)
    term_press = m + 3.0 * (p0 / rho_s) * r**3 * p        # (m + 4πr³P), scaled
    F = (1.0 - 1.5 * e_dl * r * r * (1.0 - ratio_pe)) * metric_fac
    Qbracket = 5.0 + 9.0 * ratio_pe + (1.0 + ratio_pe) / cs2
    r2Q = (1.5 * e_dl * r * r * metric_fac * Qbracket
           - 6.0 * metric_fac
           - (term_press * term_press) / (denom * denom))
    dYdr = -(Y * Y + Y * F + r2Q) / r

    return np.array([dmdr, dpdr, dYdr])


def _love_number(y_R: float, C: float) -> Tuple[float, float]:
    """(k2, Λ) from the surface value Y(R) and compactness C = GM/(Rc²).

    Standard quadrupole tidal Love number (Hinderer 2008, Eq. 23; Postnikov
    2010, Eq. 20) and dimensionless deformability Λ = (2/3) k2 C⁻⁵. Returns
    (0, 0) outside the physical compactness window where the closed form is
    ill-conditioned.
    """
    if not (0.005 < C < 0.5):
        return 0.0, 0.0
    v = 1.0 - 2.0 * C                                      # (1 - 2C)
    num = v * v * (2.0 - y_R + 2.0 * C * (y_R - 1.0))
    d1 = 2.0 * C * (6.0 - 3.0 * y_R + 3.0 * C * (5.0 * y_R - 8.0))
    d2 = 4.0 * C**3 * (13.0 - 11.0 * y_R + C * (3.0 * y_R - 2.0)
                       + 2.0 * C**2 * (1.0 + y_R))
    d3 = 3.0 * v * v * (2.0 - y_R + 2.0 * C * (y_R - 1.0)) * np.log(v)
    den = d1 + d2 + d3
    if abs(den) < 1e-30:
        return 0.0, 0.0
    k2 = (8.0 / 5.0) * C**5 * num / den
    Lam = (2.0 / 3.0) * k2 / C**5
    return float(k2), float(Lam)


def _dY_discontinuity(delta_eps: float, r_dl: float, m_dl: float,
                      P_jump: float) -> float:
    """ΔY across a density discontinuity, in the module's dimensionless units.

    At any first-order interface (the self-bound quark-star surface, or an
    internal Maxwell / phase-transition boundary) the energy density jumps by
    Δε = ε_inside − ε_outside while P is continuous, and the tidal variable Y
    jumps by

        ΔY = −4π r_d³ Δε / (m(r_d) + 4π r_d³ P(r_d))
           = −(3 Δε/ρ_s) r_d³ / (m + 3 (P/ρ_s) r_d³)   [dimensionless].

    The denominator is (m + 4π r³ P), NOT just m — this is the correction of
    Takátsy & Kovács 2020 (arXiv:2007.01139, PRD 102 028501), which reduces to
    the familiar −4πR³ε_s/M only at the surface where P = 0. Getting the
    denominator wrong biases Λ for self-bound stars and hybrid stars with a
    strong transition.
    """
    if m_dl <= 1e-12 or delta_eps <= 0.0:
        return 0.0
    denom = m_dl + 3.0 * (P_jump / rho_sol) * r_dl**3
    return -(3.0 * delta_eps / rho_sol) * r_dl**3 / denom


def _surface_eps_s(eos: EOSTable_for_TOV) -> float:
    """Energy density at the lowest tabulated pressure (self-bound ε_s; ~0 crust)."""
    pos = eos.epsilon > 0
    return float(np.min(eos.epsilon[pos])) if np.any(pos) else 0.0


# =============================================================================
# MAIN INTERFACE
# =============================================================================

def compute_tov_sequence(
    eos_input: Union[str, EOSTable_for_TOV],
    e_c_vec: np.ndarray,
    add_crust_table: str = 'No',
    add_crust_mode: str = 'attach',
    n_transition: Optional[float] = None,
    delta_n: float = 0.01,
    custom_crust_path: Optional[str] = None,
    crust_YL: Optional[float] = None,
    crust_S: Optional[float] = None,
    compute_baryonic_mass: bool = True,
    compute_tidal: bool = True,
    output_file: Optional[str] = None,
    eos_columns: Tuple[int, int, int] = (0, 1, 2),
    skip_header: int = 0,
    verbose: bool = True,
    backend: str = 'scipy',
    tov_parallel: bool = True,
) -> np.ndarray:
    """
    Compute TOV sequence for array of central energy densities.

    Args:
        eos_input: Path to EOS table file OR an EOSTable_for_TOV object
        e_c_vec: Array of central energy densities [MeV/fm³]
        add_crust_table: 'No', 'BPS', 'compose_sfho_nYCT', 'compose_sfho_nT0_beta',
                         'compose_sfho_nYLS_trap', or 'personalized'
        add_crust_mode: 'attach' or 'interpolate'
        n_transition: Transition density for crust [fm⁻³]
        delta_n: Interpolation width [fm⁻³]
        custom_crust_path: Path to custom crust file
        crust_YL: Lepton fraction for 'compose_sfho_nYLS_trap' crust
        crust_S: Entropy per baryon for 'compose_sfho_nYLS_trap' crust
        compute_baryonic_mass: Whether to compute M_b
        compute_tidal: Whether to compute k2 and Lambda
        output_file: Path for output file (optional)
        eos_columns: Column indices (P, epsilon, nB) - only used if eos_input is a file path
        skip_header: Header lines to skip - only used if eos_input is a file path
        verbose: Print progress
        backend: 'scipy' (default; trusted adaptive DOP853 reference, robust for
            strong phase transitions and edge cases) or 'fast' (numba
            Dormand-Prince RK45, ~a few hundred× faster, for mass-production /
            Bayesian / ML sweeps). Both return the SAME column layout; 'fast'
            always computes M_b and tidal internally and trims to the flags.
        tov_parallel: fast backend only. True (default) uses numba prange over
            the sequence. Set False when this call is itself already inside a
            parallel map (e.g. a joblib scan over EOS) to avoid oversubscribing
            cores; the per-star kernel stays compiled either way.

    Returns:
        Structured array with columns:
        - e_c, n_c, P_c, R, M, [M_b], [k2], [Lambda]
    """
    if backend not in ('scipy', 'fast'):
        raise ValueError(f"backend must be 'scipy' or 'fast', got '{backend}'")

    # Load EOS from file or use provided object
    if isinstance(eos_input, str):
        eos = EOSTable_for_TOV.from_file(eos_input, columns=eos_columns, skip_header=skip_header)
    else:
        eos = eos_input

    # Add crust (shared by both backends)
    eos = add_crust(
        eos,
        crust_name=add_crust_table,
        mode=add_crust_mode,
        n_transition=n_transition,
        delta_n=delta_n,
        custom_crust_path=custom_crust_path,
        crust_YL=crust_YL,
        crust_S=crust_S,
    )

    # --- fast backend: dispatch to the numba solver, trim to the flag layout ---
    if backend == 'fast':
        from eos.astro.tov.solver_fast import compute_tov_sequence_fast
        full = compute_tov_sequence_fast(eos, np.asarray(e_c_vec, float),
                                         parallel=tov_parallel)
        # full cols: 0=e_c 1=n_c 2=P_c 3=R 4=M 5=M_b 6=k2 7=Lambda
        cols = [0, 1, 2, 3, 4]
        if compute_baryonic_mass:
            cols.append(5)
        if compute_tidal:
            cols += [6, 7]
        output_data = full[:, cols]
        if output_file is not None:
            _save_tov_results(output_data, output_file,
                              compute_baryonic_mass, compute_tidal)
            if verbose:
                print(f"Saved results to: {output_file}")
        return output_data

    # Create interpolators
    P_of_e, e_of_P, n_of_P = _create_interpolators(eos)
    
    # Density discontinuities: every constant-P plateau across which ε jumps
    # (`find_discontinuities`, the criterion the fast backend uses too), each
    # one handled at its own pressure
    phase_transition = _step_grids(eos)[2] or None
    if phase_transition is not None and verbose:
        for P_trans, e_low, e_high in phase_transition:
            print(f"  Maxwell construction detected: P_trans={P_trans:.4f} MeV/fm³, "
                  f"e_low={e_low:.1f}, e_high={e_high:.1f} MeV/fm³")
    
    # Prepare output
    n_stars = len(e_c_vec)
    results = []
    
    if verbose:
        print(f"Computing TOV for {n_stars} central densities...")
    
    for i, e_c in enumerate(e_c_vec):
        try:
            result = solve_tov_single(
                e_c, eos, P_of_e, e_of_P, n_of_P,
                compute_baryonic=compute_baryonic_mass,
                compute_tidal=compute_tidal,
                phase_transition=phase_transition,
            )
            results.append(result)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"  [{i+1}/{n_stars}] e_c={e_c:.1f}, M={result.M:.3f} M_sun, R={result.R:.2f} km")
                
        except Exception as exc:
            if verbose:
                print(f"  [{i+1}/{n_stars}] e_c={e_c:.1f} FAILED: {exc}")
            continue
    
    # Convert to structured array
    output_data = _results_to_array(results, compute_baryonic_mass, compute_tidal)
    
    # Save if requested
    if output_file is not None:
        _save_tov_results(output_data, output_file, compute_baryonic_mass, compute_tidal)
        if verbose:
            print(f"Saved results to: {output_file}")
    
    return output_data



# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def generate_ec_logspace(e_min: float, e_max: float, n_points: int) -> np.ndarray:
    """Generate logarithmically spaced central energy densities."""
    return 10.0 ** np.linspace(np.log10(e_min), np.log10(e_max), n_points)


def find_mmax_precise(results: np.ndarray, precision: float = 0.001) -> Tuple[int, float, float]:
    """
    Find maximum mass with given precision using cubic interpolation.

    Parameters:
        results: TOV results array (columns: e_c, n_c, P_c, R, M, M_b, ...)
        precision: desired precision in M_sun (default 0.001)

    Returns:
        idx_max: index of last stable point (before or at M_max)
        e_c_max: central energy density at M_max [MeV/fm³]
        M_max: maximum mass value [M_sun]
    """
    e_c = results[:, 0]
    M = results[:, 4]

    # Guard against failed TOV points (non-finite M): high-e_c central states past
    # the EoS table's validity integrate to NaN mass, which would crash the
    # PchipInterpolator below ("`y` must contain only finite values"). Locate the
    # maximum on the finite subset only. e_c is monotone increasing, so mapping
    # the peak back to the original array via searchsorted (below) is unaffected.
    finite = np.isfinite(M) & np.isfinite(e_c)
    if not finite.any():
        raise ValueError("find_mmax_precise: no finite masses in TOV results")
    e_c_f = e_c[finite]
    M_f = M[finite]

    # Find approximate maximum (index within the finite subset)
    idx_approx = int(np.argmax(M_f))

    # Use a window of ±5 points around the approximate maximum
    i_lo = max(0, idx_approx - 5)
    i_hi = min(len(e_c_f), idx_approx + 6)

    e_c_window = e_c_f[i_lo:i_hi]
    M_window = M_f[i_lo:i_hi]

    # Cubic interpolation needs >= 2 strictly increasing nodes; if the finite
    # window degenerates to a single point, take that point as the maximum.
    if len(e_c_window) < 2:
        e_c_max = float(e_c_window[0])
        M_max = float(M_window[0])
    else:
        M_interp = PchipInterpolator(e_c_window, M_window)

        # Find maximum on fine grid
        e_c_fine = np.linspace(e_c_window[0], e_c_window[-1], 10000)
        M_fine = M_interp(e_c_fine)
        idx_fine_max = np.argmax(M_fine)

        e_c_max = e_c_fine[idx_fine_max]
        M_max = M_fine[idx_fine_max]

    # Find index in original array: last point with e_c <= e_c_max
    idx_max = np.searchsorted(e_c, e_c_max, side='right') - 1
    if idx_max < 0:
        idx_max = 0
    if idx_max >= len(e_c):
        idx_max = len(e_c) - 1

    return idx_max, float(e_c_max), float(M_max)


def truncate_to_stable_branch(
    results: np.ndarray,
    output_file: Optional[str] = None,
    header_info: str = "",
    precision: float = 0.001,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, float]:
    """
    Truncate TOV results to stable branch (before M_max) and optionally save.

    Parameters:
        results: TOV results array (columns: e_c, n_c, P_c, R, M, M_b, ...)
        output_file: path to save truncated results (optional)
        header_info: additional info for file header
        precision: precision for M_max search [M_sun]
        verbose: print summary

    Returns:
        stable: truncated results (columns: e_c, P_c, n_Bc, R, M, Mb)
        M_max: maximum mass [M_sun]
        e_c_max: central energy density at M_max [MeV/fm³]
    """
    idx_max, e_c_max, M_max = find_mmax_precise(results, precision)

    # Truncate to stable branch (including the point at/before M_max)
    truncated = results[:idx_max + 1]

    # Reorder columns: e_c, P_c, n_Bc, R, M, Mb
    # Original: 0=e_c, 1=n_c, 2=P_c, 3=R, 4=M, 5=M_b
    # New order: e_c, P_c, n_Bc, R, M, Mb
    reordered = truncated[:, [0, 2, 1, 3, 4, 5]]

    if verbose:
        print(f"  M_max = {M_max:.4f} M_sun at e_c = {e_c_max:.2f} MeV/fm³")
        print(f"  Stable branch: {len(reordered)} points")

    # Save if requested
    if output_file is not None:
        header = f"""# TOV sequence (stable branch only)
# {header_info}
# M_max = {M_max:.4f} M_sun at e_c = {e_c_max:.2f} MeV/fm^3
# Columns: e_c [MeV/fm^3], P_c [MeV/fm^3], n_Bc [fm^-3], R [km], M [M_sun], Mb [M_sun]
"""
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        np.savetxt(output_file, reordered, header=header,
                   fmt='%.6e', delimiter='\t', comments='')
        if verbose:
            print(f"  Saved to: {output_file}")

    return reordered, M_max, e_c_max


def _results_to_array(results: list, include_Mb: bool, include_tidal: bool) -> np.ndarray:
    """Convert list of TOVResult to numpy array."""
    n = len(results)
    n_cols = 5  # e_c, n_c, P_c, R, M
    if include_Mb:
        n_cols += 1
    if include_tidal:
        n_cols += 2
    
    data = np.zeros((n, n_cols))
    for i, r in enumerate(results):
        col = 0
        data[i, col] = r.e_c; col += 1
        data[i, col] = r.n_c; col += 1
        data[i, col] = r.P_c; col += 1
        data[i, col] = r.R; col += 1
        data[i, col] = r.M; col += 1
        if include_Mb:
            data[i, col] = r.M_b if r.M_b is not None else np.nan; col += 1
        if include_tidal:
            data[i, col] = r.k2 if r.k2 is not None else np.nan; col += 1
            data[i, col] = r.Lambda if r.Lambda is not None else np.nan
    
    return data


def _save_tov_results(data: np.ndarray, filepath: str, 
                      include_Mb: bool, include_tidal: bool) -> None:
    """Save TOV results to file."""
    cols = ['e_c[MeV/fm3]', 'n_c[fm-3]', 'P_c[MeV/fm3]', 'R[km]', 'M[Msun]']
    if include_Mb:
        cols.append('M_b[Msun]')
    if include_tidal:
        cols.extend(['k2', 'Lambda'])
    
    header = "TOV Sequence Results\n" + "  ".join(cols)
    np.savetxt(filepath, data, header=header, fmt='%.10e')


