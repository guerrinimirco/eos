"""
solver_fast.py
==============
Numba-compiled TOV solver for mass-production use (Bayesian inference, ML
training) where the same equations are solved 10^7-10^8 times.

Design (see solver.py for the trusted, readable reference implementation that
this one is validated against):

* **Adaptive embedded Dormand-Prince RK45** with PI step control -- proper
  local-error control, so it stays accurate across a wide EOS prior without
  per-EOS tuning, and returns NaN (never raises) on a pathological EOS.
* **Uniform log-P EOS grid + O(1) lookup** -- the EOS is resampled once onto a
  uniform grid in log10(P); interior interpolation is then an index cast plus a
  lerp, with no binary search.
* **Everything integrated in one sweep**: mass m, pressure P, the tidal
  metric-perturbation Y, and the baryonic mass M_b are the four ODE variables,
  so Love number and M_b cost no extra passes.
* **`prange` over the central-density sequence** -- stars are independent.

Dimensionless variables (identical scaling to solver.py):
  r in r_s = 2GM_sun/c^2  (so 2Gm/rc^2 -> m/r, and C = M/(2R)),
  m, M_b in M_sun,  P in MeV/fm^3,  energy density in units of rho_sol.

Physics of the tidal term: Y(r) = r H'(r)/H(r) for the l=2 static perturbation,
  r Y' + Y^2 + Y F + r^2 Q = 0,  Y(0) = 2,
with the standard F, Q (Hinderer 2008; Postnikov, Prakash & Lattimer 2010); the
surface Love number k2 and Lambda = (2/3) k2 C^-5 use the closed form, plus the
-4 pi R^3 eps_s / M jump for self-bound (quark-star) surfaces.
"""
import numpy as np
from numba import njit, prange

from eos.general.physics_constants import (
    r_sun_km, rho_sol, m_nucleon_MeV,
)
from eos.astro.tov.solver import (
    CS2_FLOOR, DISC_P_TOL, DISC_REL_JUMP, find_discontinuities,
)

# Scaling constants captured as plain floats for the njit kernels.
_RHO_SOL = float(rho_sol)          # MeV/fm^3  (energy-density scale)
_RSUN_KM = float(r_sun_km)         # km        (Schwarzschild radius scale)
_CB = 3.0 * float(m_nucleon_MeV) / float(rho_sol)   # baryon-mass ODE prefactor


# =============================================================================
# EOS preparation (once per EOS, plain Python)
# =============================================================================
def prepare_eos_uniform(P, epsilon, nB, n_grid: int = 2000,
                        disc_rel_jump: float = DISC_REL_JUMP,
                        disc_P_tol: float = DISC_P_TOL):
    """Resample an EOS onto a uniform log10(P) grid for O(1) lookup, and flag
    first-order density discontinuities (Maxwell / phase-transition jumps).

    A discontinuity is ε rising by more than ``disc_rel_jump`` **while P stands
    still** — consecutive input points whose pressures agree to ``disc_P_tol``
    relative. The cell holding it reads ε as a step at the jump's pressure,
    and its slope (from which the kernel takes cs²) excludes the jump, so the
    ODE does not build the tidal Y jump itself; the jump is instead applied
    explicitly at integration time (Takátsy & Kovács 2020) via the returned
    ``(P_disc, deps_disc)``. This avoids double-counting.

    The detection runs on the INPUT table, before the resampling and before
    duplicate pressures are collapsed, and it is the scipy reference's own
    criterion, ``solver.find_discontinuities``. Testing Δε per
    resampled cell instead cannot distinguish a genuine jump from a merely
    steep segment: cell width is ``(logP_max - logP_min) / n_grid``, so how
    steep a cell looks depends on the table's total pressure span. Attaching a
    crust widens that span from ~4 decades to ~12, which used to turn ordinary
    crust structure into dozens of spurious "transitions", each contributing a
    fictitious ΔY and a cs²=1 cell — quietly returning maximum masses of 1e200
    M_sun for some equations of state and raising ZeroDivisionError for others.

    Parameters
    ----------
    P, epsilon, nB : array_like
        Pressure and energy density [MeV/fm^3] and baryon density [fm^-3].
    n_grid : int
        Number of uniform log10(P) points (2000 gives <0.1% on M, R, Lambda).
    disc_rel_jump : float
        Relative ε jump across a constant-P group that flags a discontinuity.
    disc_P_tol : float
        Relative pressure spread below which consecutive points count as
        constant-P. A Gibbs (η=0) mixed phase has P rising smoothly through the
        window and correctly yields no discontinuity at all.

    Returns
    -------
    tuple
        ``(logP_min, dx_inv, logeps_grid, slope_grid, jump_grid, logn_grid,
           eps_s, P_disc, deps_disc, P_min, P_max)``. ``slope_grid`` and
        ``jump_grid`` are per cell (see the comment in the body); ``eps_s`` is
        ε at the lowest tabulated pressure (self-bound surface density);
        ``P_disc``/``deps_disc`` are the pressures and Δε of the internal
        discontinuities (ascending P).
    """
    P = np.asarray(P, float); epsilon = np.asarray(epsilon, float)
    nB = np.asarray(nB, float)
    m = (P > 0) & (epsilon > 0) & (nB > 0) & np.isfinite(P) & np.isfinite(epsilon)
    P, epsilon, nB = P[m], epsilon[m], nB[m]
    # Sort by P, then by eps within equal P. A Maxwell plateau's pressures agree
    # to ~1e-14 relative, and argsort(P) alone leaves those points in arbitrary
    # eps order — which makes the plateau's own Delta eps come out negative and
    # the jump go undetected. The scipy reference guards the same trap by taking
    # min/max over the plateau; sorting lexically fixes it at the source.
    o = np.lexsort((epsilon, P))
    P, epsilon, nB = P[o], epsilon[o], nB[o]

    # --- discontinuities, on the input table and before dedup ---------------
    # np.unique below removes exactly the repeated-P points that ARE a Maxwell
    # plateau, so the search has to happen first.
    P_disc_l, deps_disc_l, edges = [], [], []
    keep = np.ones(P.size, dtype=bool)
    for lo, hi in find_discontinuities(P, epsilon, disc_P_tol, disc_rel_jump):
        # its sides are its smallest and largest eps, kept at its two ends
        # (round-off in a solved plateau's P leaves eps unordered within it)
        for arr in (epsilon, nB):
            arr[lo], arr[hi] = np.min(arr[lo:hi + 1]), np.max(arr[lo:hi + 1])
        P_disc_l.append(0.5 * (P[lo] + P[hi]))
        deps_disc_l.append(float(epsilon[hi] - epsilon[lo]))
        edges.append(lo)
        # Only the two sides are kept. A plateau whose pressures wobble at
        # round-off (a solved Maxwell table, ~1e-10) would otherwise survive
        # the unique below point by point, and a cs² differenced along it is
        # ~0: the tidal jump built a second time, on top of the explicit one.
        keep[lo + 1:hi] = False

    # A plateau whose pressures are EXACTLY equal is collapsed by the unique
    # below to its high-density point alone; interpolating to it from the last
    # point before the plateau would then spread the jump in eps over that
    # whole cell -- extra energy below the transition pressure. Measured on a
    # Maxwell table at 0.01 fm^-3 spacing: M_max 0.007 Msun and R_1.4 0.03 km
    # below the scipy reference. The low-density edge is kept, a hair below.
    # (The neighbour below is not flat, so at least 1e-6 relative lower.)
    for lo in edges:
        P[lo] *= 1.0 - 1e-12
    P, epsilon, nB = P[keep], epsilon[keep], nB[keep]

    # unique P (strictly increasing x for interpolation); keep the LAST ε at a
    # repeated P (high-density side) so a literal Maxwell plateau reads as a
    # single upward ε step rather than being averaged away. P is sorted, so the
    # last occurrence of each unique value is one before its right insertion
    # point — `np.unique(return_index=True)` would give the FIRST.
    uP = np.unique(P)
    u = np.searchsorted(P, uP, side="right") - 1
    P, epsilon, nB = uP, epsilon[u], nB[u]

    logP = np.log10(P)
    logeps = np.log10(epsilon)
    logn = np.log10(nB)

    logP_u = np.linspace(logP[0], logP[-1], n_grid)
    logeps_g = np.interp(logP_u, logP, logeps)
    logn_g = np.interp(logP_u, logP, logn)
    dx = (logP[-1] - logP[0]) / (n_grid - 1)

    # Per cell: s = d log eps / d log P, the slope of the eps(P) the kernel
    # reads, from which it takes cs² = P/(eps s). A cs² differenced at the
    # table points and interpolated between them integrates (eps+P)/cs² wrongly
    # across the edge of any soft stretch -- by the log of the cs² ratio at a
    # cell's ends -- which put k2 off by up to ~15% for a Gibbs mixed phase
    # narrower than a cell. A cell holding a discontinuity keeps its jump at
    # the jump's own pressure (`jump_g`, log10 P_d; NaN elsewhere): its slope
    # is the cell's change in log eps less the jump's, read up to P_d from the
    # node below and beyond it from the node above, so the jump is neither
    # smeared over the cell nor built a second time by the tidal term.
    # ponytail: one discontinuity per cell (cells are ~1% in P); a second one
    # in the same cell is smeared, as every jump used to be.
    slope_g = np.diff(logeps_g) / dx
    jump_g = np.full(n_grid - 1, np.nan)
    for Pd, de in zip(P_disc_l, deps_disc_l):
        i = min(max(int((np.log10(Pd) - logP[0]) / dx), 0), n_grid - 2)
        if np.isnan(jump_g[i]):
            k = int(np.searchsorted(P, Pd))         # the dense side
            jump = logeps[k] - np.log10(epsilon[k] - de)
            jump_g[i] = np.log10(Pd)
            slope_g[i] = max(slope_g[i] - jump / dx, 0.0)

    P_disc = np.asarray(P_disc_l, float)
    deps_disc = np.asarray(deps_disc_l, float)
    if P_disc.size == 0:                                # numba needs non-empty
        P_disc = np.zeros(1); deps_disc = np.zeros(1)

    return (float(logP[0]), 1.0 / dx,
            np.ascontiguousarray(logeps_g), np.ascontiguousarray(slope_g),
            np.ascontiguousarray(jump_g), np.ascontiguousarray(logn_g),
            float(epsilon[0]),
            np.ascontiguousarray(P_disc), np.ascontiguousarray(deps_disc),
            float(P[0]), float(P[-1]))


# =============================================================================
# njit kernels
# =============================================================================
#: fastmath flags MINUS ``nnan``/``ninf``. Plain ``fastmath=True`` licenses the
#: compiler to assume no NaN or Inf ever appears, which lets it delete the
#: very guards that stop a diverged integration step from indexing out of
#: bounds. These kernels detect NaN deliberately, so they cannot promise its
#: absence; everything else fastmath offers (reassociation, reciprocals,
#: contraction) is kept.
_FASTMATH = {"nsz", "arcp", "contract", "afn", "reassoc"}


@njit(fastmath=_FASTMATH, cache=True, inline='always')
def _interp_uniform(logx, logP_min, dx_inv, grid):
    """O(1) linear interpolation of ``grid`` at log10-pressure ``logx``.

    The bounds test is written as ``not (t >= 0.0)`` rather than ``t < 0.0`` so
    that a NaN takes it too. This is not defensive programming: ``int(NaN)`` is
    an arbitrary integer, and in a nopython kernel — which has no bounds
    checking — indexing with it reads out of bounds. A single diverged
    integration step then returns whatever that memory held, which is how this
    produced maximum masses of ~1e200 M_sun that changed from run to run
    instead of an honest NaN.
    """
    t = (logx - logP_min) * dx_inv
    n = grid.shape[0]
    if not (t >= 0.0):
        return grid[0]
    if not (t < n - 1):
        return grid[n - 1]
    i = int(t)
    f = t - i
    return grid[i] * (1.0 - f) + grid[i + 1] * f


@njit(fastmath=_FASTMATH, cache=True, inline='always')
def _eps_cs2(logx, logP_min, dx_inv, logeps_g, slope_g, jump_g):
    """(eps [MeV/fm^3], cs²) at log10-pressure ``logx``: eps linear in log-log
    within a cell, read as a step at P_d in a cell holding a discontinuity,
    and cs² = P/(eps s) from the cell's slope s = d log eps/d log P -- the
    derivative of the eps(P) returned beside it, causal (<= 1). Out of range
    eps is held at the end value, and where it does not rise d eps/dP = 0:
    cs² = inf, the term absent. Same NaN-safe bounds test as
    `_interp_uniform`."""
    t = (logx - logP_min) * dx_inv
    n = logeps_g.shape[0]
    if not (t >= 0.0):
        return 10.0 ** logeps_g[0], np.inf
    if not (t < n - 1):
        return 10.0 ** logeps_g[n - 1], np.inf
    i = int(t)
    s = slope_g[i]
    xd = jump_g[i]
    if xd == xd:                                     # a discontinuity in the cell
        if logx < xd:
            le = logeps_g[i] + s * (t - i) / dx_inv
        else:
            le = logeps_g[i + 1] - s * (i + 1 - t) / dx_inv
    else:
        f = t - i
        le = logeps_g[i] * (1.0 - f) + logeps_g[i + 1] * f
    eps = 10.0 ** le
    cs2 = np.inf
    if s > 0.0:
        cs2 = 10.0 ** logx / (eps * s)
        if cs2 > 1.0:
            cs2 = 1.0
        if cs2 < CS2_FLOOR:
            cs2 = CS2_FLOOR
    return eps, cs2


@njit(fastmath=_FASTMATH, cache=True)
def _rhs(r, m, P, Y, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, out):
    """Fill ``out = [dm/dr, dP/dr, dY/dr, dM_b/dr]`` (dimensionless r).

    The entry test is negated (``not (P > 0)``) so a NaN state — which a step
    that diverged on a badly joined EOS can produce — stops here instead of
    reaching log10 and the interpolator.
    """
    if not (P > 0.0) or not (r > 0.0) or not (m == m) or not (Y == Y):
        out[0] = 0.0; out[1] = 0.0; out[2] = 0.0; out[3] = 0.0
        return
    logP = np.log10(P)
    eps, cs2 = _eps_cs2(logP, logP_min, dx_inv, logeps_g, slope_g, jump_g)
    n = 10.0 ** _interp_uniform(logP, logP_min, dx_inv, logn_g)       # fm^-3

    eps_t = eps / _RHO_SOL           # energy density in rho_sol units
    P_t = P / _RHO_SOL               # pressure    in rho_sol units
    r2 = r * r
    denom = r - m
    if denom <= 1e-12 * r:
        denom = 1e-12 * r
    metric = r / denom               # 1/(1 - m/r)

    # mass
    out[0] = 3.0 * eps_t * r2
    # pressure (TOV);  (m + 3 P_t r^3) is the scaled (m + 4 pi r^3 P)
    term_press = m + 3.0 * P_t * r * r2
    out[1] = -0.5 * eps * (1.0 + P_t / eps_t) * term_press / (r * denom)
    # tidal Y
    ratio = P_t / eps_t              # = P/eps
    F = (1.0 - 1.5 * eps_t * r2 * (1.0 - ratio)) * metric
    Qb = 5.0 + 9.0 * ratio + (1.0 + ratio) / cs2
    r2Q = (1.5 * eps_t * r2 * metric * Qb - 6.0 * metric
           - term_press * term_press / (denom * denom))
    out[2] = -(Y * Y + Y * F + r2Q) / r
    # baryonic mass:  dM_b/dr = (3 m_N/rho_sol) r^2 n / sqrt(1 - m/r)
    mm = 1.0 - m / r
    out[3] = _CB * r2 * n / np.sqrt(mm) if mm > 0.0 else 0.0


# Dormand-Prince RK45 Butcher tableau (nodes, a-matrix, 5th- and 4th-order b).
@njit(fastmath=_FASTMATH, cache=True)
def _solve_one(Pc, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, eps_s,
               P_disc, deps_disc, n_disc, P_surf, rtol, atol, r_max):
    """One star: returns (M [M_sun], R [km], M_b [M_sun], k2, Lambda). NaN on failure.

    ``P_disc[:n_disc]`` / ``deps_disc[:n_disc]`` are internal density
    discontinuities (Maxwell / phase transitions); the tidal Y jump
    ΔY = -4πr³Δε/(m+4πr³P) is applied when the integration crosses each."""
    # state s = [m, P, Y, M_b]
    r = 1e-6
    # central mass from the uniform-density core; eps(Pc):
    eps_c = _eps_cs2(np.log10(Pc), logP_min, dx_inv, logeps_g, slope_g, jump_g)[0]
    m = (eps_c / _RHO_SOL) * r * r * r          # = 4/3 pi r^3 eps /(4/3 pi r_s^3 rho..)->3*eps_t*r^3/3
    s0 = m; s1 = Pc; s2 = 2.0; s3 = 0.0
    h = 1e-4

    k1 = np.empty(4); k2 = np.empty(4); k3 = np.empty(4)
    k4 = np.empty(4); k5 = np.empty(4); k6 = np.empty(4); k7 = np.empty(4)

    _rhs(r, s0, s1, s2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k1)
    r_prev = r; m_prev = s0; P_prev = s1; Y_prev = s2; Mb_prev = s3

    n_step = 0
    n_cut = 0                       # successive cuts towards one discontinuity
    while r < r_max and s1 > P_surf:
        n_step += 1
        if n_step > 100000:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        # stages (FSAL: k1 carried from previous accepted step)
        y0 = s0 + h * (0.2 * k1[0])
        y1 = s1 + h * (0.2 * k1[1]); y2 = s2 + h * (0.2 * k1[2]); y3 = s3 + h * (0.2 * k1[3])
        _rhs(r + 0.2 * h, y0, y1, y2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k2)

        y0 = s0 + h * (0.075 * k1[0] + 0.225 * k2[0])
        y1 = s1 + h * (0.075 * k1[1] + 0.225 * k2[1])
        y2 = s2 + h * (0.075 * k1[2] + 0.225 * k2[2])
        y3 = s3 + h * (0.075 * k1[3] + 0.225 * k2[3])
        _rhs(r + 0.3 * h, y0, y1, y2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k3)

        y0 = s0 + h * (0.9777777777777777 * k1[0] - 3.7333333333333334 * k2[0] + 3.5555555555555554 * k3[0])
        y1 = s1 + h * (0.9777777777777777 * k1[1] - 3.7333333333333334 * k2[1] + 3.5555555555555554 * k3[1])
        y2 = s2 + h * (0.9777777777777777 * k1[2] - 3.7333333333333334 * k2[2] + 3.5555555555555554 * k3[2])
        y3 = s3 + h * (0.9777777777777777 * k1[3] - 3.7333333333333334 * k2[3] + 3.5555555555555554 * k3[3])
        _rhs(r + 0.8 * h, y0, y1, y2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k4)

        y0 = s0 + h * (2.9525986892242035 * k1[0] - 11.595793324188385 * k2[0] + 9.822892851699436 * k3[0] - 0.29080932784636487 * k4[0])
        y1 = s1 + h * (2.9525986892242035 * k1[1] - 11.595793324188385 * k2[1] + 9.822892851699436 * k3[1] - 0.29080932784636487 * k4[1])
        y2 = s2 + h * (2.9525986892242035 * k1[2] - 11.595793324188385 * k2[2] + 9.822892851699436 * k3[2] - 0.29080932784636487 * k4[2])
        y3 = s3 + h * (2.9525986892242035 * k1[3] - 11.595793324188385 * k2[3] + 9.822892851699436 * k3[3] - 0.29080932784636487 * k4[3])
        _rhs(r + 0.8888888888888888 * h, y0, y1, y2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k5)

        y0 = s0 + h * (2.8462752525252526 * k1[0] - 10.757575757575758 * k2[0] + 8.906422717743473 * k3[0] + 0.2784090909090909 * k4[0] - 0.2735313036020583 * k5[0])
        y1 = s1 + h * (2.8462752525252526 * k1[1] - 10.757575757575758 * k2[1] + 8.906422717743473 * k3[1] + 0.2784090909090909 * k4[1] - 0.2735313036020583 * k5[1])
        y2 = s2 + h * (2.8462752525252526 * k1[2] - 10.757575757575758 * k2[2] + 8.906422717743473 * k3[2] + 0.2784090909090909 * k4[2] - 0.2735313036020583 * k5[2])
        y3 = s3 + h * (2.8462752525252526 * k1[3] - 10.757575757575758 * k2[3] + 8.906422717743473 * k3[3] + 0.2784090909090909 * k4[3] - 0.2735313036020583 * k5[3])
        _rhs(r + h, y0, y1, y2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k6)

        # 5th-order solution (b coefficients; also the a7i -> FSAL)
        b1 = 0.09114583333333333; b3 = 0.44923629829290207; b4 = 0.6510416666666666
        b5 = -0.322376179245283; b6 = 0.13095238095238096
        n0 = s0 + h * (b1 * k1[0] + b3 * k3[0] + b4 * k4[0] + b5 * k5[0] + b6 * k6[0])
        n1 = s1 + h * (b1 * k1[1] + b3 * k3[1] + b4 * k4[1] + b5 * k5[1] + b6 * k6[1])
        n2 = s2 + h * (b1 * k1[2] + b3 * k3[2] + b4 * k4[2] + b5 * k5[2] + b6 * k6[2])
        n3 = s3 + h * (b1 * k1[3] + b3 * k3[3] + b4 * k4[3] + b5 * k5[3] + b6 * k6[3])
        _rhs(r + h, n0, n1, n2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k7)

        # 4th-order embedded solution for the error estimate
        e1 = 0.08991319444444445; e3 = 0.4534890685834082; e4 = 0.6140625
        e5 = -0.2715123820754717; e6 = 0.08904761904761904; e7 = 0.025
        d0 = h * ((b1 - e1) * k1[0] + (b3 - e3) * k3[0] + (b4 - e4) * k4[0] + (b5 - e5) * k5[0] + (b6 - e6) * k6[0] - e7 * k7[0])
        d1 = h * ((b1 - e1) * k1[1] + (b3 - e3) * k3[1] + (b4 - e4) * k4[1] + (b5 - e5) * k5[1] + (b6 - e6) * k6[1] - e7 * k7[1])
        d2 = h * ((b1 - e1) * k1[2] + (b3 - e3) * k3[2] + (b4 - e4) * k4[2] + (b5 - e5) * k5[2] + (b6 - e6) * k6[2] - e7 * k7[2])
        d3 = h * ((b1 - e1) * k1[3] + (b3 - e3) * k3[3] + (b4 - e4) * k4[3] + (b5 - e5) * k5[3] + (b6 - e6) * k6[3] - e7 * k7[3])

        sc0 = atol + rtol * max(abs(s0), abs(n0))
        sc1 = atol + rtol * max(abs(s1), abs(n1))
        sc2 = atol + rtol * max(abs(s2), abs(n2))
        sc3 = atol + rtol * max(abs(s3), abs(n3))
        err = np.sqrt(0.25 * ((d0 / sc0) ** 2 + (d1 / sc1) ** 2
                              + (d2 / sc2) ** 2 + (d3 / sc3) ** 2))

        if err <= 1.0 or h <= 1e-10:
            # A step that carries P past a density discontinuity by more than
            # 1e-6 relative is cut back to land on it (a secant in h, aimed a
            # hair past): the jump below is applied with the r and m of the
            # step's end, and from a step that overshot that is the wrong
            # place -- r^3 off by the overshoot, at steps up to 0.5 r_s.
            cut = 1.0
            for j in range(n_disc):
                Pd = P_disc[j]
                if n1 <= Pd < s1 and Pd - n1 > 1e-6 * Pd:
                    f = (s1 - Pd) / (s1 - n1)
                    if f < cut:
                        cut = f
            if cut < 1.0 and n_cut < 30 and h > 1e-10:
                h *= cut * (1.0 + 1e-7)
                n_cut += 1
                continue                    # same state, same k1: retry
            n_cut = 0
            # accept
            r_prev = r; m_prev = s0; P_prev = s1; Y_prev = s2; Mb_prev = s3
            r += h; s0 = n0; s1 = n1; s2 = n2; s3 = n3
            # apply the tidal Y jump for any density discontinuity just crossed
            # (P falls from P_prev to s1 outward): ΔY = -3Δε̃ r³/(m̃+3P̃_d r³).
            jumped = False
            for j in range(n_disc):
                Pd = P_disc[j]
                if s1 <= Pd < P_prev:
                    Pd_t = Pd / _RHO_SOL
                    deps_t = deps_disc[j] / _RHO_SOL
                    denom_j = s0 + 3.0 * Pd_t * r * r * r
                    if denom_j > 1e-12:
                        s2 -= 3.0 * deps_t * r * r * r / denom_j
                        jumped = True
            if jumped:                                       # Y changed -> refresh FSAL k1
                _rhs(r, s0, s1, s2, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, k1)
            else:
                k1[0] = k7[0]; k1[1] = k7[1]; k1[2] = k7[2]; k1[3] = k7[3]   # FSAL
        # PI-ish step update
        fac = 0.9 * err ** (-0.2) if err > 0.0 else 5.0
        if fac > 5.0:
            fac = 5.0
        if fac < 0.2:
            fac = 0.2
        h *= fac
        if h > 0.5:
            h = 0.5

    if not (s1 <= P_surf) and r >= r_max:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    # linear interpolation to P = P_surf for the surface radius/state.
    # frac is a position WITHIN the last step, so it belongs in [0, 1]: the loop
    # exits with s1 <= P_surf < P_prev. A denominator that is merely nonzero is
    # not enough to guarantee that — a last step which barely moved the pressure
    # sends frac to 1e30 and m_s = m_prev + frac*(s0 - m_prev) with it, which is
    # how this returned stars of 1e200 M_sun instead of failing. Clamp it.
    if abs(P_prev - s1) > 1e-30:
        frac = (P_prev - P_surf) / (P_prev - s1)
        frac = min(max(frac, 0.0), 1.0)
    else:
        frac = 1.0
    r_s = r_prev + frac * (r - r_prev)
    m_s = m_prev + frac * (s0 - m_prev)
    Y_s = Y_prev + frac * (s2 - Y_prev)
    Mb_s = Mb_prev + frac * (s3 - Mb_prev)

    # self-bound surface: eps jumps from eps_s to 0 -> Delta Y = -4 pi R^3 eps_s / M
    if eps_s > 1e-6 and m_s > 1e-12:
        Y_s -= (3.0 * eps_s / _RHO_SOL) * r_s * r_s * r_s / m_s

    C = m_s / (2.0 * r_s)
    if C <= 0.005 or C >= 0.5:
        return m_s, r_s * _RSUN_KM, Mb_s, np.nan, np.nan
    v = 1.0 - 2.0 * C
    num = v * v * (2.0 - Y_s + 2.0 * C * (Y_s - 1.0))
    dA = 2.0 * C * (6.0 - 3.0 * Y_s + 3.0 * C * (5.0 * Y_s - 8.0))
    dB = 4.0 * C ** 3 * (13.0 - 11.0 * Y_s + C * (3.0 * Y_s - 2.0) + 2.0 * C ** 2 * (1.0 + Y_s))
    dC = 3.0 * v * v * (2.0 - Y_s + 2.0 * C * (Y_s - 1.0)) * np.log(v)
    den = dA + dB + dC
    if abs(den) < 1e-30:
        return m_s, r_s * _RSUN_KM, Mb_s, np.nan, np.nan
    k2love = 1.6 * C ** 5 * num / den
    Lam = (2.0 / 3.0) * k2love / C ** 5
    return m_s, r_s * _RSUN_KM, Mb_s, k2love, Lam


@njit(parallel=True, fastmath=_FASTMATH, cache=True)
def solve_sequence(Pc_array, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, eps_s,
                   P_disc, deps_disc, n_disc, P_surf, rtol, atol, r_max):
    """Solve a whole central-pressure sequence in parallel (prange).

    Returns five arrays (M [M_sun], R [km], M_b [M_sun], k2, Lambda), NaN where
    a star failed to converge.
    """
    n = Pc_array.shape[0]
    M = np.empty(n); R = np.empty(n); Mb = np.empty(n)
    K2 = np.empty(n); Lam = np.empty(n)
    for i in prange(n):
        m_, r_, mb_, k_, l_ = _solve_one(
            Pc_array[i], logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, eps_s,
            P_disc, deps_disc, n_disc, P_surf, rtol, atol, r_max)
        M[i] = m_; R[i] = r_; Mb[i] = mb_; K2[i] = k_; Lam[i] = l_
    return M, R, Mb, K2, Lam


@njit(fastmath=_FASTMATH, cache=True)
def solve_sequence_serial(Pc_array, logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g,
                          eps_s, P_disc, deps_disc, n_disc, P_surf, rtol, atol,
                          r_max):
    """Serial (no-prange) twin of :func:`solve_sequence`.

    Use this when the CALLER already parallelises (e.g. the sigma_crit engine's
    joblib scan over grid cells): a prange region inside each joblib worker
    would oversubscribe cores (numba threads × worker processes). Same compiled
    per-star kernel, so still ~0.02 ms/star.
    """
    n = Pc_array.shape[0]
    M = np.empty(n); R = np.empty(n); Mb = np.empty(n)
    K2 = np.empty(n); Lam = np.empty(n)
    for i in range(n):
        m_, r_, mb_, k_, l_ = _solve_one(
            Pc_array[i], logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, eps_s,
            P_disc, deps_disc, n_disc, P_surf, rtol, atol, r_max)
        M[i] = m_; R[i] = r_; Mb[i] = mb_; K2[i] = k_; Lam[i] = l_
    return M, R, Mb, K2, Lam


# =============================================================================
# Python driver (drop-in analogue of compute_tov_sequence)
# =============================================================================
def compute_tov_sequence_fast(eos, e_c_vec, rtol: float = 1e-6, atol: float = 1e-8,
                              r_max: float = 20.0, n_grid: int = 2000,
                              P_surf_rel: float = 1e-10, parallel: bool = True):
    """Fast TOV sequence over central energy densities.

    Emits the SAME 8-column layout as ``solver.compute_tov_sequence`` with both
    flags on, so the two backends are interchangeable (the scipy driver's
    ``backend='fast'`` path trims these columns to honour its flags).

    Parameters
    ----------
    eos : EOSTable_for_TOV
        Object with ``.P``, ``.epsilon``, ``.nB`` [MeV/fm^3, MeV/fm^3, fm^-3].
        Merge the crust first with the existing ``add_crust`` if you need one.
    e_c_vec : array_like
        Central energy densities [MeV/fm^3].
    rtol, atol : float
        RK45 error-control tolerances (1e-6/1e-8 gives M, R, Lambda to ~4-5
        digits; loosen for more speed).
    r_max : float
        Max integration radius in r_s units (~20 -> ~60 km, ample).
    n_grid : int
        Uniform log10(P) EOS resolution.
    P_surf_rel : float
        Surface pressure as a fraction of the smallest tabulated P.

    Returns
    -------
    np.ndarray
        Columns ``[e_c, n_c, P_c, R[km], M[Msun], M_b[Msun], k2, Lambda]``.
    """
    from scipy.interpolate import PchipInterpolator
    prep = prepare_eos_uniform(eos.P, eos.epsilon, eos.nB, n_grid=n_grid)
    (logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g, eps_s,
     P_disc, deps_disc, P_min, P_max) = prep
    n_disc = int(np.count_nonzero(deps_disc))               # 0 if the pad-zero only

    # central pressure and central baryon density from the central e_c (both
    # P(eps) and n(P) are monotone, so a 1-D interpolation each).
    o = np.argsort(eos.epsilon)
    P_of_e = PchipInterpolator(eos.epsilon[o], eos.P[o], extrapolate=True)
    e_c_vec = np.asarray(e_c_vec, float)
    Pc = np.clip(P_of_e(e_c_vec), P_min, P_max)
    nc = 10.0 ** np.interp(np.log10(Pc),
                           np.linspace(logP_min, logP_min + (logn_g.size - 1) / dx_inv,
                                       logn_g.size), logn_g)

    P_surf = P_surf_rel * P_min
    seq = solve_sequence if parallel else solve_sequence_serial
    M, R, Mb, K2, Lam = seq(
        np.ascontiguousarray(Pc), logP_min, dx_inv, logeps_g, slope_g, jump_g, logn_g,
        eps_s, P_disc, deps_disc, n_disc, P_surf, rtol, atol, r_max)

    return np.column_stack([e_c_vec, nc, Pc, R, M, Mb, K2, Lam])
