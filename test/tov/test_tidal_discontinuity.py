"""
The tidal deformability across density discontinuities and soft stretches,
against an EoS whose tidal equation is integrated analytically.

The reference EoS is P = A eps^2 up to the first transition and a constant
sound speed above each; at a transition eps jumps by d_eps at fixed P (or, for
the soft-stretch case, rises along a linear segment over which P grows by a
fraction w). The reference integrates the same TOV + Y equations as
`eos.astro.tov.solver._tov_rhs_tidal`, with eps(P) and deps/dP in closed form
and the jump of Takatsy & Kovacs (2020) at each discontinuity; its own
check is that a segment of width w -> 0 converges to the jump.

What these pin, each a defect that shipped:
  - a table with two Maxwell plateaus (H -> 2SC -> CFL) had only its largest
    one treated as a discontinuity by the scipy backend; the other became a
    cs^2 ~ 0 spike, and k2 came out 7% low;
  - within a plateau the points were left in arbitrary eps order, which put
    the wrong eps just above the transition;
  - a cs^2 differenced at the table points and interpolated between them
    integrates (eps+P)/cs^2 wrongly across the edge of a soft stretch: k2 off
    by -4% (scipy) and -14% (fast) for a Gibbs-like segment, and by +3-5% for
    a smooth EoS tabulated at 60 points;
  - the fast backend applied the jump in Y at the end of the step that
    crossed it, not at the crossing.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from eos.general.physics_constants import M_sun_MeV, rho_sol
from eos.general.state import EOSTable_for_TOV
from eos.astro.tov.solver import (
    _dY_discontinuity, _love_number, compute_tov_sequence,
)

A, CS2 = 1e-4, 0.6               # soft branch P = A eps^2; sound speed above


def _pieces(jumps, w):
    """[(P_from, eps(P), deps/dP)] in ascending P."""
    pieces = [(0.0, lambda P: np.sqrt(P / A), lambda P: 0.5 / np.sqrt(A * P))]
    for P_t, de in jumps:
        e_t = pieces[-1][1](P_t)
        if w > 0.0:
            pieces.append((P_t,
                           lambda P, e_t=e_t, P_t=P_t, de=de:
                               e_t + de * (P - P_t) / (P_t * w),
                           lambda P, P_t=P_t, de=de: de / (P_t * w)))
        P0, e0 = P_t * (1.0 + w), e_t + de
        pieces.append((P0, lambda P, e0=e0, P0=P0: e0 + (P - P0) / CS2,
                       lambda P: 1.0 / CS2))
    return pieces


def _piece(pieces, P):
    return max(k for k, pc in enumerate(pieces) if P >= pc[0])


def _rhs(r, y, pieces, p0):
    m, p, Y = y
    if p <= 0.0:
        return [0.0, 0.0, 0.0]
    P = p * p0
    k = _piece(pieces, P)
    e, dedp = pieces[k][1](P), pieces[k][2](P)
    e_dl = e / rho_sol
    term = m + 3.0 * (P / rho_sol) * r ** 3
    dpdr = (-0.5 * (e / p0) * m * (1.0 + P / e)
            * (1.0 + 3.0 * (p0 / rho_sol) * p * r ** 3 / m) / (r * (r - m)))
    metric = r / (r - m)
    ratio = P / e
    F = (1.0 - 1.5 * e_dl * r * r * (1.0 - ratio)) * metric
    r2Q = (1.5 * e_dl * r * r * metric * (5.0 + 9.0 * ratio + (1.0 + ratio) * dedp)
           - 6.0 * metric - term ** 2 / (r - m) ** 2)
    return [3.0 * e_dl * r * r, dpdr, -(Y * Y + Y * F + r2Q) / r]


def reference_star(p0, jumps, w=0.0):
    """(e_c, M [Msun], k2) of the star of central pressure p0."""
    pieces = _pieces(jumps, w)
    e_c = pieces[_piece(pieces, p0)][1](p0)
    r0 = 1e-4
    y = [e_c * 4.0 / 3.0 * np.pi * r0 ** 3 / M_sun_MeV, 1.0, 2.0]

    def surface(r, y, *args):
        return y[1] - 1e-12
    surface.terminal, surface.direction = True, -1
    todo = sorted((j for j in jumps if j[0] < p0), reverse=True) if w == 0 else []
    while True:
        events = [surface]
        if todo:
            def crossing(r, y, *args, P_t=todo[0][0]):
                return y[1] - P_t / p0
            crossing.terminal, crossing.direction = True, -1
            events.append(crossing)
        sol = solve_ivp(_rhs, [r0, 20.0], y, args=(pieces, p0), method="DOP853",
                        events=events, rtol=1e-12, atol=1e-14, dense_output=True)
        if todo and sol.t_events[1].size:
            P_t, de = todo.pop(0)
            r0 = sol.t_events[1][0]
            st = sol.sol(r0)
            y = [st[0], P_t / p0, st[2] + _dY_discontinuity(de, r0, st[0], P_t)]
            continue
        break
    R = sol.t_events[0][0]
    st = sol.sol(R)
    return e_c, st[0], _love_number(st[2], st[0] / (2.0 * R))[0]


def tabulate(jumps, w=0.0, n_branch=1500, n_segment=5, wobble=0.0):
    """The reference EoS as a table: each branch at n_branch log-spaced
    pressures; a jump as 10 points at one pressure (with `wobble`, pressures
    jittered at that relative size, as in a solved Maxwell table), a segment
    as n_segment points. n_B ~ eps^0.75 (it only sets n_c and M_b)."""
    pieces = _pieces(jumps, w)
    rng = np.random.default_rng(1)
    edges = [1e-6] + [P_t for P_t, _ in jumps] + [3000.0]
    P_list, e_list = [], []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        start = lo * (1.0 + w) if k else lo
        # above a transition the first point is the plateau's or the
        # segment's last one already
        for P in np.geomspace(start, hi, n_branch)[1 if k else 0:-1]:
            P_list.append(P)
            e_list.append(pieces[_piece(pieces, P)][1](P))
        if k < len(jumps):
            P_t, de = jumps[k]
            e_t = pieces[_piece(pieces, P_t * (1.0 - 1e-12))][1](P_t)
            if w == 0.0:
                for f in np.linspace(0.0, 1.0, 10):
                    P_list.append(P_t * (1.0 + wobble * rng.uniform(-1.0, 1.0)))
                    e_list.append(e_t + f * de)
            else:
                for f in np.linspace(0.0, 1.0, n_segment):
                    P_list.append(P_t * (1.0 + w * f))
                    e_list.append(e_t + f * de)
    P, e = np.array(P_list), np.array(e_list)
    o = np.argsort(e)
    return EOSTable_for_TOV(P=P[o], epsilon=e[o], nB=0.16 * (e[o] / 150.0) ** 0.75)


def k2_of(table, e_c, backend):
    res = compute_tov_sequence(table, np.atleast_1d(e_c), compute_tidal=True,
                               verbose=False, backend=backend,
                               tov_parallel=False)
    return res[:, 4], res[:, 6]


ONE = [(20.0, 150.0)]
TWO = [(8.0, 40.0), (60.0, 250.0)]


def test_reference_jump_is_the_limit_of_a_thin_segment():
    """The explicit jump in Y is what a vanishing soft segment converges to."""
    p0 = 120.0
    _, _, k_jump = reference_star(p0, ONE)
    _, _, k_thin = reference_star(p0, ONE, w=1e-4)
    assert k_thin == pytest.approx(k_jump, rel=2e-5)


# Measured against the reference: scipy 1e-5 - 5e-5, fast 5e-5 - 3e-4 in k2;
# M to 2e-6 (scipy) and 2e-5 (fast) Msun. Tolerances keep about a factor 3.
TOL = {"scipy": 2e-4, "fast": 1e-3}
TOL_M = {"scipy": 1e-5, "fast": 1e-4}


@pytest.mark.parametrize("backend", ["scipy", "fast"])
@pytest.mark.parametrize("jumps, p0", [(ONE, 120.0), (TWO, 120.0), (TWO, 300.0)])
def test_k2_across_discontinuities(backend, jumps, p0):
    """One or two plateaus in the star, both backends, k2 and M."""
    e_c, M_ref, k_ref = reference_star(p0, jumps)
    M, k2 = k2_of(tabulate(jumps), e_c, backend)
    assert k2[0] == pytest.approx(k_ref, rel=TOL[backend])
    assert M[0] == pytest.approx(M_ref, abs=TOL_M[backend])


@pytest.mark.parametrize("backend", ["scipy", "fast"])
def test_plateau_wobbling_at_round_off(backend):
    """A solved plateau's pressures differ at ~1e-10 relative; the sort by P
    then scrambles eps within it, and its sides must still be found."""
    e_c, _, k_ref = reference_star(300.0, TWO)
    _, k2 = k2_of(tabulate(TWO, wobble=1e-10), e_c, backend)
    assert k2[0] == pytest.approx(k_ref, rel=TOL[backend])


@pytest.mark.parametrize("backend", ["scipy", "fast"])
@pytest.mark.parametrize("w, n_segment", [(1e-1, 5), (1e-2, 5), (1e-2, 50)])
def test_k2_through_a_soft_segment(backend, w, n_segment):
    """A steep but continuous stretch -- a Gibbs mixed phase -- sampled by a
    few table points. Measured: within 0.02% (scipy) and 0.08% (fast)."""
    e_c, _, k_ref = reference_star(120.0, ONE, w=w)
    _, k2 = k2_of(tabulate(ONE, w=w, n_segment=n_segment), e_c, backend)
    assert k2[0] == pytest.approx(k_ref, rel=3e-3)


def test_backends_agree_on_a_two_plateau_table():
    """The same table through both backends, over a sequence."""
    table = tabulate(TWO)
    e_c = np.geomspace(300.0, 1500.0, 12)
    _, k_s = k2_of(table, e_c, "scipy")
    _, k_f = k2_of(table, e_c, "fast")
    assert np.allclose(k_f, k_s, rtol=1e-3)


def _smooth_reference(p0, c1=60.0, c2=20.0, P_s=1e-9):
    """(e_c, k2) for the smooth eps(P) = c1 P^0.5 + c2 P^0.8, stiff at high P
    and soft at low P (a core under a crust), integrated in closed form."""
    eps = lambda P: c1 * P ** 0.5 + c2 * P ** 0.8
    deps = lambda P: 0.5 * c1 * P ** -0.5 + 0.8 * c2 * P ** -0.2
    pieces = [(0.0, eps, deps)]
    r0, e_c = 1e-5, eps(p0)
    y = [e_c * 4.0 / 3.0 * np.pi * r0 ** 3 / M_sun_MeV, 1.0, 2.0]

    def surface(r, y, *args):
        return y[1] - P_s / p0
    surface.terminal, surface.direction = True, -1
    sol = solve_ivp(_rhs, [r0, 30.0], y, args=(pieces, p0), method="DOP853",
                    events=surface, rtol=1e-12, atol=1e-14, dense_output=True)
    R = sol.t_events[0][0]
    st = sol.sol(R)
    return e_c, _love_number(st[2], st[0] / (2.0 * R))[0]


@pytest.mark.parametrize("backend", ["scipy", "fast"])
@pytest.mark.parametrize("p0", [30.0, 200.0])
def test_k2_of_a_coarse_smooth_table(backend, p0):
    """A smooth EoS at 60 log-spaced points over 12 decades in P. The cs² read
    as the slope of the interpolated eps(P) gets k2 to 0.34% (scipy) and
    0.03% (fast); the interpolated, differenced cs² it replaced was +3.8% to
    +4.8% high."""
    c1, c2 = 60.0, 20.0
    P = np.geomspace(1e-9, 2000.0, 60)
    e = c1 * P ** 0.5 + c2 * P ** 0.8
    table = EOSTable_for_TOV(P=P, epsilon=e, nB=0.16 * (e / 150.0) ** 0.75)
    e_c, k_ref = _smooth_reference(p0)
    _, k2 = k2_of(table, e_c, backend)
    assert k2[0] == pytest.approx(k_ref, rel=1e-2)
