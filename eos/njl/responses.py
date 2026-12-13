"""Second-derivative quantities, reference flavour: finite differences along
re-solved sequences.

Plain NumPy/SciPy, re-solving the equilibrium at every perturbed point. That is
the slow and obviously-correct way to take a second derivative, and it is what
any accelerated flavour would be judged against (CLAUDE.md section 9); NJL
ships no accelerated flavour.

Every quantity here holds the same thing fixed -- NOTHING. The composition
re-equilibrates under the perturbation, and so does the PAIRING PATTERN: each
neighbour of the stencil re-runs the enumeration, so a derivative taken across
a pattern boundary sees the change. That is the honest `equilibrium` freeze
for a model that pairs, and it is also why these derivatives are one-sided in
meaning at such a boundary -- a central difference straddling a first-order
change in pattern returns the chord, not the tangent. A caller wanting the
derivative WITHIN one pattern passes `patterns=(name,)`.

What differs between the two sound speeds is the THERMAL variable held: fixed
temperature, or fixed entropy per baryon. They differ at T > 0 by exactly the
heat-capacity ratio,

    (dP/dn_B)_S = (C_P/C_V) (dP/dn_B)_T,

which is why the names say which one is meant and why C_V and C_P are computed
here rather than as a separate errand.

The asymptotic behaviour these measure is the point of the vector sector: with
a constant G_V, c_s^2 runs to 1, and with the density-dependent forms of
`couplings.py` it settles on max(1 - alpha, 1/3). Pairing does not change it:
c_s^2 -> 1/3 + (2/9) Delta^2/mu^2, which is 2e-3 at mu = 500 MeV and dies as
1/mu^2.

References: Typel, Oertel, Klahn et al., CompOSE manual, arXiv:2203.03209
section 3.6.
"""
from dataclasses import dataclass

import numpy as np

from eos.general.solve import NEWTON_RCOND
from eos.njl.solver import solve
from eos.njl.species import pattern_mask, realised_pattern
from eos.njl.thermodynamics import (TOUCHING_BELOW_T, internal_solve,
                                    internal_unknowns)

# `backends/` is optional (CLAUDE.md section 5): without it chi at fixed
# potentials is differenced like everything else here.
try:
    from eos.njl.backends.jacobian import state_jacobian
except ImportError:                       # pragma: no cover - backends/ removed
    state_jacobian = None


def _solve(par, flags, mode, n_B, T, patterns, fractions,
           backend="reference", _memo=None):
    """One converged point of the stencil, or a raise saying where it failed.

    An internal layer may raise (CLAUDE.md section 6); a response function
    asked for at a state the model cannot reach is a caller error, not a
    sampler's bad draw, so this is not turned into a status.

    `_memo`, when a caller supplies a dict, caches converged points on
    (n_B, T): the six response functions of one `eos_response` call evaluate
    the SAME six stencil states eighteen times between them, and a re-solve of
    identical arguments returns the identical point, so handing back the
    cached one changes no number. The memo is valid only while (par, flags,
    mode, patterns, fractions, backend) are all held fixed, which is why it is
    created per `eos_response` call and never module state (CLAUDE.md
    section 6: no global mutable state).
    """
    if _memo is not None and (float(n_B), float(T)) in _memo:
        return _memo[(float(n_B), float(T))]
    point = solve(par, mode, n_B, T, flags, patterns=patterns,
                  backend=backend, **fractions)
    if not point.converged:
        raise RuntimeError(
            f"the response stencil needs a converged neighbour and the solve "
            f"at n_B={n_B:g} fm^-3, T={T:g} MeV did not converge "
            f"(residual {point.error:.3e})")
    if _memo is not None:
        _memo[(float(n_B), float(T))] = point
    return point


def sequence_derivs(par, flags, mode, n_B, T, rel_dn=1e-3, dT=0.05,
                    patterns=None, backend="reference", _memo=None,
                    **fractions):
    """The first derivatives every response below is built from.

    Central differences along the mode's own sequence, with a full re-solve at
    each neighbour:

        dP_dn, de_dn, dsig_dn    at fixed T
        dP_dT, dsig_dT           at fixed n_B (zero at T = 0, where there is
                                 no cold side to difference against)

    sigma = s/n_B is the entropy PER BARYON rather than the entropy density,
    because C_P is taken at fixed pressure, where the volume changes.
    """
    dn = rel_dn * n_B

    def at(n, temp):
        return _solve(par, flags, mode, n, temp, patterns, fractions,
                      backend=backend, _memo=_memo)

    hi, lo = at(n_B + dn, T), at(n_B - dn, T)
    sigma = (lambda p: p.s / p.n_B if p.n_B else 0.0)
    out = dict(dP_dn=(hi.P - lo.P) / (2.0 * dn),
               de_dn=(hi.eps - lo.eps) / (2.0 * dn),
               dsig_dn=(sigma(hi) - sigma(lo)) / (2.0 * dn),
               dP_dT=0.0, dsig_dT=0.0)
    if T > 0.0:
        hot, cold = at(n_B, T + dT), at(n_B, T - dT)
        out["dP_dT"] = (hot.P - cold.P) / (2.0 * dT)
        out["dsig_dT"] = (sigma(hot) - sigma(cold)) / (2.0 * dT)
    return out


def sound_speed_isothermal(par, flags, mode, n_B, T=0.0, rel_dn=1e-3,
                           dT=0.05, patterns=None, backend="reference",
                           _memo=None, **fractions):
    """c_s^2 = (dP/dn_B)_T / (deps/dn_B)_T along the sequence.

    At T = 0 this IS the sound speed; at T > 0 it is the isothermal one, which
    is smaller than the adiabatic one by C_V/C_P.
    """
    d = sequence_derivs(par, flags, mode, n_B, T, rel_dn=rel_dn, dT=dT,
                        patterns=patterns, backend=backend, _memo=_memo,
                        **fractions)
    return d["dP_dn"] / d["de_dn"]


def heat_capacity_V(par, flags, mode, n_B, T, dT=0.05, rel_dn=1e-3,
                    patterns=None, backend="reference", _memo=None,
                    **fractions):
    """C_V = T (d(s/n_B)/dT) at fixed n_B, per baryon [dimensionless].

    In a fully gapped phase this is exponentially small at low T -- the
    paired entropy is e^(-Delta/T) -- and that suppression is real physics,
    not a numerical failure: it is what makes a colour superconductor cool
    differently from unpaired quark matter.
    """
    return T * sequence_derivs(par, flags, mode, n_B, T, rel_dn=rel_dn,
                               dT=dT, patterns=patterns, backend=backend,
                               _memo=_memo, **fractions)["dsig_dT"]


def heat_capacity_P(par, flags, mode, n_B, T, dT=0.05, rel_dn=1e-3,
                    patterns=None, backend="reference", _memo=None,
                    **fractions):
    """C_P = T (d(s/n_B)/dT) at fixed PRESSURE, per baryon.

    The pressure is held by letting the density move with the temperature:

        (dsigma/dT)_P = (dsigma/dT)_n - (dP/dT)_n (dsigma/dn)_T / (dP/dn)_T,

    the usual Jacobian rotation, with every partial derivative taken along the
    same re-solved sequence.
    """
    d = sequence_derivs(par, flags, mode, n_B, T, rel_dn=rel_dn, dT=dT,
                        patterns=patterns, backend=backend, _memo=_memo,
                        **fractions)
    return T * (d["dsig_dT"] - d["dP_dT"] * d["dsig_dn"] / d["dP_dn"])


def sound_speed_adiabatic(par, flags, mode, n_B, T=0.0, dT=0.05, rel_dn=1e-3,
                          patterns=None, backend="reference", _memo=None,
                          **fractions):
    """c_s^2 at fixed entropy per baryon: the one a sound wave travels at.

        c_s,ad^2 = (C_P/C_V) c_s,iso^2

    At T = 0 the ratio is 1 by construction and the two coincide, so the cold
    limit needs no special case.
    """
    if T <= 0.0:
        return sound_speed_isothermal(par, flags, mode, n_B, T,
                                      rel_dn=rel_dn, dT=dT, patterns=patterns,
                                      backend=backend, _memo=_memo,
                                      **fractions)
    d = sequence_derivs(par, flags, mode, n_B, T, rel_dn=rel_dn, dT=dT,
                        patterns=patterns, backend=backend, _memo=_memo,
                        **fractions)
    C_V = T * d["dsig_dT"]
    C_P = T * (d["dsig_dT"] - d["dP_dT"] * d["dsig_dn"] / d["dP_dn"])
    return (C_P / C_V) * d["dP_dn"] / d["de_dn"]


def thermal_index(par, flags, mode, n_B, T, patterns=None,
                  backend="reference", _memo=None, **fractions):
    """Gamma_th = 1 + (P - P_cold)/(eps - eps_cold) at the same n_B.

    The cold reference is the same mode at T = 0, which is what a simulation's
    thermal-pressure prescription is calibrated against.
    """
    hot = _solve(par, flags, mode, n_B, T, patterns, fractions,
                 backend=backend, _memo=_memo)
    cold = _solve(par, flags, mode, n_B, 0.0, patterns, fractions,
                  backend=backend, _memo=_memo)
    d_eps = hot.eps - cold.eps
    if d_eps <= 0.0:
        return float("nan")
    return 1.0 + (hot.P - cold.P) / d_eps


# =============================================================================
# AT FIXED POTENTIALS: THE HESSIAN OF P
# =============================================================================
#: Step [MeV] of the re-solved central differences in a potential and in T.
#: Each derivative is Richardson-extrapolated from h and h/2, so its error is
#: O(h^4) over the scale the quantity varies on -- T, or a gap, or mu --
#: rather than O(h^2); a re-solved density is good to about 1e-12 relative,
#: which leaves the round-off in the difference below 1e-8.
MU_DERIVATIVE_STEP = 0.1


@dataclass(frozen=True)
class MuDerivatives:
    """The second derivatives of P at fixed (mu_B, mu_C, mu_S, T), with the
    fields -- masses, gaps, colour potentials, Sigma_V -- re-solved, in one
    pattern. All [fm^-3 MeV^-1], strong sector only.

    hessian     (4, 4) d(n_B, n_C, n_S, s)/d(mu_B, mu_C, mu_S, T), i.e.
                d^2 P / d(mu_B, mu_C, mu_S, T)^2. The Maxwell relations say it
                is symmetric; `maxwell_asymmetry` is how far it is from that.
    chi         (3, 3) chi_ij = dn_i/dmu_j, i, j in (B, C, S)
    dn_dT       (3,)   dn_i/dT at fixed potentials
    ds_dmu      (3,)   ds/dmu_j at fixed T -- equal to dn_j/dT by Maxwell,
                       and computed independently of it, which is what makes
                       the symmetry a check rather than a construction
    ds_dT       C_mu/T, the heat capacity at fixed potentials over T
    method      {block: how it was computed}
    converged   False where a re-solved neighbour did not converge; the
                entries are then nan
    """
    hessian: np.ndarray
    chi: np.ndarray
    dn_dT: np.ndarray
    ds_dmu: np.ndarray
    ds_dT: float
    method: dict
    converged: bool = True

    @property
    def maxwell_asymmetry(self):
        """max |H - H^T| / max |H|, dimensionless."""
        H = self.hessian
        return float(np.max(np.abs(H - H.T)) / max(np.max(np.abs(H)), 1e-300))


def _richardson(f, h, one_sided=False):
    """df/dt at t = 0 from f(t), Richardson-extrapolated from h and h/2.

    Central, (4 D(h/2) - D(h))/3 with D(h) = (f(h) - f(-h))/2h, error
    O(h^4); one-sided where f(-h) does not exist (T = 0), 2 F(h/2) - F(h)
    with F(h) = (f(h) - f(0))/h, error O(h^2). `f` returns an array.
    """
    if one_sided:
        f0 = f(0.0)
        F1 = (f(h) - f0) / h
        F2 = (f(0.5 * h) - f0) / (0.5 * h)
        return 2.0 * F2 - F1
    D1 = (f(h) - f(-h)) / (2.0 * h)
    D2 = (f(0.5 * h) - f(-0.5 * h)) / h
    return (4.0 * D2 - D1) / 3.0


def derivatives_from_mu(par, pattern, x, mu_B, mu_C, mu_S, T, vac,
                        backend="fast", two_flavour=False, state=None,
                        step=MU_DERIVATIVE_STEP, temperature=True,
                        check_maxwell=True):
    """The Hessian of P at fixed potentials, in one pattern, at the solved x.

    chi_ij = dn_i/dmu_j by the IMPLICIT-FUNCTION THEOREM on the analytic
    Jacobian of `eos.njl.backends.jacobian.state_jacobian`, where it exists
    (backend='fast' and `state` given): with R the rows of the free fields x
    and n = (n_B, n_C, n_S),

        dx/dmu = -(dR/dx)^-1 dR/dmu,    dn/dmu = dn/dmu|_x + dn/dx dx/dmu,

    exact to the quadrature and a single linear solve. The temperature
    column dn_i/dT, ds/dT and the row ds/dmu_j are CENTRAL DIFFERENCES OF
    RE-SOLVED POINTS (Richardson-extrapolated, `_richardson`), warm-started
    from x -- the analytic Jacobian carries no T column -- and one-sided at
    T = 0. On the reference backend chi is re-solved differences as well, and
    so it is for a state with two gaps open below `TOUCHING_BELOW_T`, where
    the analytic Jacobian does not resolve a quasiparticle branch touching
    zero. `method` says which block came from where.

    AT T = 0 the mixed entries are their T -> 0 limits, set exactly: at
    fixed potentials n(T) - n(0) = O(T^2) (Sommerfeld) and s = O(T), so
    dn_i/dT = ds/dmu_j = 0 there -- Maxwell-consistent by construction, where
    a one-sided difference of a density that is flat to second order would
    only measure round-off. ds/dT, which is finite (C_mu/T), is the one-sided
    re-solved difference.

    A neighbour that does not converge makes the whole record nan with
    `converged=False`: a derivative through a failed solve is not one.

    Two options trade the cross-checks for speed, for a caller that needs
    the Hessian many times (a Newton Jacobian, a table of response
    functions):

      temperature=False   chi only; the temperature row and column are nan.
                          With the implicit chi this costs one linear solve
                          and no re-solve at all.
      check_maxwell=False ds/dmu_j is TAKEN from dn_j/dT by the Maxwell
                          relation instead of being re-solved independently,
                          so where chi is implicit the re-solved chi block is
                          skipped: 4 re-solves at T > 0 instead of 16.
                          `maxwell_asymmetry` is then zero by construction
                          in that block and checks nothing.
    """
    potentials = np.array([mu_B, mu_C, mu_S], dtype=float)
    failed = []

    def solved(dmu, dT):
        mu = potentials + dmu
        sol = internal_solve(par, pattern, mu[0], mu[1], mu[2], T + dT, x0=x,
                             vac=vac, backend=backend,
                             two_flavour=two_flavour)
        if not sol.converged:
            failed.append((tuple(mu), T + dT))
        st = sol.state
        return np.array([st.n_B, st.n_C, st.n_S, st.s])

    method = {}
    cold = T < step
    # A state with two gaps open is left to the differences below
    # `TOUCHING_BELOW_T`, where the analytic Jacobian does not resolve the
    # quasiparticle branch that touches zero (see that constant).
    touching = (state is not None and T < TOUCHING_BELOW_T
                and sum(pattern_mask(realised_pattern(state.Delta))) == 2)
    implicit = (backend == "fast" and state is not None
                and state_jacobian is not None and not touching)
    ds_dmu = np.zeros(3)
    chi = np.zeros((3, 3))
    need_differences = not (cold and implicit)
    if implicit and (not temperature or not check_maxwell):
        need_differences = False
    if need_differences:
        # one set of re-solved neighbours serves both chi and ds/dmu
        for j in range(3):
            e = np.zeros(3)
            e[j] = 1.0
            column = _richardson(lambda t: solved(t * e, 0.0), step)
            ds_dmu[j] = column[3]
            chi[:, j] = column[:3]
        method["chi"] = "re-solved central differences"
    if implicit:
        chi = _chi_implicit(par, state, pattern)
        method["chi"] = "implicit-function theorem, analytic Jacobian"
    if not temperature:
        H = np.full((4, 4), np.nan)
        H[:3, :3] = chi
        if failed:
            H[:3, :3] = np.nan
        method["T row and column"] = "not computed (temperature=False)"
        return MuDerivatives(hessian=H, chi=H[:3, :3].copy(),
                             dn_dT=H[:3, 3].copy(), ds_dmu=H[3, :3].copy(),
                             ds_dT=float(H[3, 3]), method=method,
                             converged=not failed)

    t_column = _richardson(lambda t: solved(np.zeros(3), t), step,
                           one_sided=cold)
    if not cold and implicit and not check_maxwell:
        ds_dmu = t_column[:3].copy()
        method["ds_dmu"] = "dn/dT by the Maxwell relation"
    if cold:
        ds_dmu[:] = 0.0
        t_column[:3] = 0.0
        method["ds_dmu, dn_dT"] = "zero, their T -> 0 limit"
        method["ds_dT"] = "re-solved one-sided differences (T = 0)"
    else:
        method.setdefault("ds_dmu", "re-solved central differences")
        method["dn_dT, ds_dT"] = "re-solved central differences"

    H = np.zeros((4, 4))
    H[:3, :3] = chi
    H[:3, 3] = t_column[:3]
    H[3, :3] = ds_dmu
    H[3, 3] = t_column[3]
    if failed:
        H = np.full((4, 4), np.nan)
    return MuDerivatives(hessian=H, chi=H[:3, :3].copy(),
                         dn_dT=H[:3, 3].copy(), ds_dmu=H[3, :3].copy(),
                         ds_dT=float(H[3, 3]), method=method,
                         converged=not failed)


def _chi_implicit(par, st, pattern):
    """dn_i/dmu_j by the implicit-function theorem on `state_jacobian`.

    dx/dmu is the least-squares solution with the singular values below
    `NEWTON_RCOND` of the largest dropped, as in the Newton step: a field
    the rows leave undetermined -- mu_3 of 2SC under the gap, zero by
    red-green symmetry, a singular value 1e-16 of the largest -- does not
    move. Solved exactly, the round-off in that direction reached chi
    whenever the state carried a mu_3 of 1e-9 to 1e-8 MeV from a warm start
    (chi_BB off by up to 6% at one 2SC point, and the sound speed of a
    mixed-phase table with it)."""
    fields = internal_unknowns(par, pattern)
    sj = state_jacobian(par, st, fields + ("mu_B", "mu_C", "mu_S"))
    n_x = len(fields)
    R_x, R_mu = sj.fields[:, :n_x], sj.fields[:, n_x:]
    n_x_cols, n_mu = sj.densities[:, :n_x], sj.densities[:, n_x:]
    dx_dmu = np.linalg.lstsq(R_x, R_mu, rcond=NEWTON_RCOND)[0]
    return n_mu - n_x_cols @ dx_dmu
