"""
mixed/branches.py
=================
The stable equation of state of N branches -- the pairing patterns of one
quark model, or any set of phases -- with every first-order transition
between them constructed.

*Public API* (re-exported from `eos.mixed`): `Transition`, `BranchLine`,
`branch_table`, `branch_point`.

A model with several branches -- the unpaired, 2SC and CFL patterns of
`eos.njl` -- gives one smooth equation of state per branch. Choosing among
them at fixed n_B by the lowest free energy (what `eos.njl.eos_table` does)
puts the switch INSIDE the coexistence window and makes P drop there: that is
the raw equation of state, and `construct=False` returns it. The stable one
is built here, in two steps.

WHERE THE TRANSITIONS ARE. At fixed T and fixed fractions the Gibbs-Duhem
relation reads

    dP = n_B dg ,    g = (eps + P - T s)/n_B ,

in EVERY mode: in beta equilibrium the charge and lepton terms cancel against
neutrality, at fixed Y_C (and Y_S, Y_Le) they collect into g = mu_B + Y_C mu_C
+ ... . So each branch is a curve P(g) whose slope is its own density, built
as a cubic Hermite spline with that slope as data, and the stable branch at a
given g is the one of largest P. Where the upper envelope changes branch, two
branches cross at (g_t, P_t) with densities n_lo < n_hi: the coexistence with
EVERY charge held locally in each phase. In neutrinoless beta equilibrium with
local charge neutrality (eta = 1) baryon number is the only global charge and
that crossing IS the Maxwell construction; everywhere else it is the locator
and the seed of the real one.

THE WINDOW ITSELF is the eta-mixed phase of this engine, between the two
crossing branches as a pair: the chi = 0 and chi = 1 boundaries by
`solve_fixed_chi`, seeded from the crossing, and `sweep` through the window.
That is the equilibrium of every regime the engine declares -- a common
potential for each globally conserved charge, mechanical equilibrium with each
phase's local leptons weighted by eta, and the colour charges closed inside
each phase. So at fixed Y_C the window is a genuine mixed phase whose pressure
rises even at eta = 1 (B and C are both global; only the electric charge is
local there), and at eta = 0 it is the Gibbs construction.

eta is chosen PER TRANSITION, because it stands for the surface tension and
Coulomb cost of the structures between two particular phases: a dict
{("2SC", "CFL"): 1.0, ...} keyed by the low-density branch first, any pair
not named taking eta = 1.

WHAT IS NOT DONE: three phases at once. The engine mixes two, and by the Gibbs
phase rule up to (number of global charges) + 1 can coexist at fixed T -- two
in beta equilibrium at eta = 1, three at eta = 0 or at fixed Y_C. Two windows
that overlap are such a region; the line is reported as not deliverable,
naming the phases and the span, rather than patched (docs/DEFERRED.md).
"""
import time
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

from eos.general.tabulate import (
    lines_from_axes, print_progress, split_conditions,
)
from eos.mixed.boundaries import Window, solve_fixed_chi
from eos.mixed.solver import (
    has_leptons, mixed_slots, solve, sweep, warm_start,
)
from eos.mixed.table import (
    FRACTION_AXES, MODE_FRACTIONS, composition_row, make_charge_spec,
    sweep_window,
)

#: Two crossing branches whose densities agree to this fraction meet without
#: a jump: the transition is continuous (a gap closing at T > 0) and there is
#: no window to construct.
CONTINUOUS_RTOL = 1.0e-6

#: Points per solved row on the envelope scan in g. The crossings are
#: refined by root finding afterwards, so this only has to separate them.
SCAN_PER_ROW = 8

#: How far P may fall between consecutive delivered rows, relative to P, and
#: still be the construction's own accuracy rather than an instability. A
#: mixed row satisfies the pressure balance to the engine's 1e-10 residual
#: gate, and across a Maxwell plateau that is a jitter of up to ~1.5e-9 of P
#: (measured, `rg_njl1` 2SC|CFL at eta = 1); the smallest drop a raw
#: first-order switch produces is many MeV/fm^3. A drop within this is
#: clamped flat, as `eos.mixed.hybrid` clamps round-off; a larger one fails
#: the section 8 gate.
P_NOISE_RTOL = 1.0e-8

#: A branch whose own non-leptonic charge fraction at the crossing is below
#: this carries no electrons of its own -- a colour-flavour-locked insulator
#: -- and is handed to the engine `self_neutral` for that window.
SELF_NEUTRAL_YC = 1.0e-9

#: How far the pressure of a window's chi = 0 state may sit from its low
#: branch's own pure state at the same density before the two are called
#: inconsistent. At chi = 0 the mixture IS that branch, so they differ only by
#: interpolating the branch rows to the onset; a branch and a mixture built
#: with different species (muons, photons) disagree by far more.
EDGE_RTOL = 1.0e-5


@dataclass(frozen=True)
class Transition:
    """One first-order transition between two branches, constructed.

    labels        (low-density branch, high-density branch)
    eta           the local-neutrality fraction the window was built with
    g, P          where the two branches cross at equal P and equal Gibbs
                  energy per baryon g = (eps + P - T s)/n_B [MeV, MeV/fm^3]
    n_lo, n_hi    each branch's own density at that crossing [fm^-3]: the
                  window when every charge is held locally in each phase,
                  which in neutrinoless beta equilibrium at eta = 1 is the
                  Maxwell window
    n_onset, n_offset
                  the window at `eta`: chi = 0 and chi = 1 of the eta-mixed
                  phase, located exactly (nan where it was not)
    onset_state, offset_state
                  the engine's solved `Result`s at the two boundaries
    """
    labels: tuple
    eta: float
    g: float
    P: float
    n_lo: float
    n_hi: float
    n_onset: float = float("nan")
    n_offset: float = float("nan")
    onset_state: object = None
    offset_state: object = None

    @property
    def exists(self):
        return (np.isfinite(self.n_onset) and np.isfinite(self.n_offset)
                and self.n_offset > self.n_onset)

    def contains(self, n_B):
        return self.exists and self.n_onset <= n_B <= self.n_offset


@dataclass
class BranchLine:
    """What one (T, fractions) line came out as.

    sequence     the stable branches in density order
    transitions  the `Transition`s between consecutive ones
    deliverable  every requested density has a state and the table passes the
                 CLAUDE.md section 8 gate (P non-decreasing, 0 <= c_s^2 <= 1
                 along the isotherm)
    defect       why not, '' when deliverable
    trimmed      requested densities NOT delivered because the branches were
                 not all solved far enough to be compared there: near the
                 ends of the grid, where one branch's last solved row sits at
                 a lower g than another's. Not a defect -- every delivered row
                 is decided -- but widen the grid to reach them.
    wins_below   labels of branches open below (solved from the bottom of the
                 range) that certainly win somewhere below their first row:
                 their tangent there, a lower bound on P by convexity, already
                 exceeds the other branches (`maxwell_envelope`; a defect
                 where it falls inside the delivered range).
    """
    conditions: dict
    sequence: tuple = ()
    transitions: list = field(default_factory=list)
    deliverable: bool = True
    defect: str = ""
    trimmed: tuple = ()
    wins_below: tuple = ()

    def flag(self, message):
        self.deliverable = False
        self.defect = f"{self.defect}; {message}" if self.defect else message


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _checked_phases(phases):
    phases = tuple(phases)
    if not phases:
        raise ValueError("branch_table needs at least one Phase")
    names = [p.name for p in phases]
    if len(set(names)) != len(names):
        raise ValueError(f"branch labels must be unique, got {names}: the "
                         f"label is how a row and a transition name a branch")
    for p in phases:
        if p.branch_rows is None:
            raise NotImplementedError(
                f"the {p.name} phase has no branch_rows capability: a branch "
                f"construction needs each phase's pure rows at the mode's own "
                f"equilibrium (see docs/DEFERRED.md)")
    return phases


def _eta_of(eta, labels):
    """eta for the transition `labels` = (low, high)."""
    if isinstance(eta, dict):
        return float(eta.get(tuple(labels), 1.0))
    return float(eta)


def _checked_eta(eta, phases):
    names = {p.name for p in phases}
    values = eta.items() if isinstance(eta, dict) else [((), eta)]
    for key, value in values:
        if isinstance(eta, dict):
            key = tuple(key)
            if len(key) != 2:
                raise NotImplementedError(
                    f"eta key {key}: only a PAIR of branches can be "
                    f"constructed. Three coexisting phases are not "
                    f"implemented here (docs/DEFERRED.md)")
            unknown = [k for k in key if k not in names]
            if unknown:
                raise ValueError(f"eta key {key} names {unknown}, which are "
                                 f"not among the branches {sorted(names)}")
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"eta must lie in [0, 1], got {value}")


# ---------------------------------------------------------------------------
# the branches as curves P(g)
# ---------------------------------------------------------------------------

def gibbs_energy(row):
    """g = (eps + P - T s)/n_B [MeV], the Gibbs energy per baryon."""
    return (row["eps"] + row["P"] - row["T"] * row["s"]) / row["n_B"]


@dataclass
class _Piece:
    """One mechanically stable stretch of a branch, as P(g) with slope n_B."""
    label: str
    rows: list            # ascending in g
    curve: object         # CubicHermiteSpline(g, P, n_B)

    @property
    def g_lo(self):
        return self.curve.x[0]

    @property
    def g_hi(self):
        return self.curve.x[-1]

    def covers(self, g):
        return self.g_lo <= g <= self.g_hi

    def potentials_at(self, g):
        """The row potentials interpolated to g -- a SEED, not a state."""
        gs = self.curve.x
        out = {}
        for key in ("mu_slot", "mu_B", "mu_C", "mu_S", "mu_e", "mu_nue"):
            out[key] = float(np.interp(g, gs, [r.get(key, 0.0)
                                               for r in self.rows]))
        return out


def _pieces(label, rows):
    """A branch's rows cut into stretches along which g rises.

    Along a mechanically stable stretch dP/dn_B > 0 and therefore dg/dn_B > 0;
    a stretch where g falls is a spinodal loop inside the branch and is never
    the stable state, so it is dropped. Two rising stretches of ONE branch are
    two roots of the same equations -- a first-order transition inside the
    branch, which the caller is told about rather than handed a construction
    the two-phase engine cannot make between a phase and itself.
    """
    pieces, current = [], []
    for row in sorted(rows, key=lambda r: r["n_B"]):
        if current and gibbs_energy(row) <= gibbs_energy(current[-1]):
            if len(current) >= 2:
                pieces.append(current)
            current = []
        current.append(row)
    if len(current) >= 2:
        pieces.append(current)
    out = []
    for stretch in pieces:
        g = np.array([gibbs_energy(r) for r in stretch])
        curve = CubicHermiteSpline(g, [r["P"] for r in stretch],
                                   [r["n_B"] for r in stretch])
        out.append(_Piece(label, stretch, curve))
    return out


def _envelope(pieces, line, bottom=(), g_top=np.inf):
    """The upper envelope of P(g): [(piece, g_from, g_to)] and the crossings
    [(piece_low, piece_high, g_t)], in increasing g.

    Where the stable piece changes inside a scan interval covered by both, the
    two cross there and the crossing is refined by root finding. Where it
    changes because a piece BEGINS or ENDS inside the interval, the junction
    is that edge: continuous if the two meet there in P, and otherwise a
    junction nothing is known about -- a branch solved over too short a range
    -- which flags the line rather than inventing a crossing.

    The scan runs only where every branch is KNOWN. A branch solved to the
    top of the grid stops at its own g there, which is a property of the grid
    and not of the branch, so above the lowest such g (`g_top`) another branch
    could still overtake it unseen. At the bottom the pieces that start at the
    first grid density (`bottom`) bound themselves: P rises with g along a
    branch (dP/dg = n_B >= 0), so below its first row a piece has P <= its
    first P, and it cannot win anywhere the others already exceed that. The
    scan starts at the highest g any of them could still win at.
    """
    if not pieces:
        return [], []
    g_all = np.concatenate([p.curve.x for p in pieces])
    g_end = min(float(g_all.max()), g_top)
    # every piece's own ends are scan points, so a segment that starts or
    # stops at the end of a branch does so exactly there
    ends = [g for p in pieces for g in (p.g_lo, p.g_hi) if g <= g_end]
    scan = np.union1d(np.linspace(float(g_all.min()), g_end,
                                  max(SCAN_PER_ROW * len(g_all), 64)), ends)
    g_lo = float(scan[0])
    for piece in bottom:
        P_first = float(piece.curve(piece.g_lo))
        g_known = piece.g_lo
        for g in scan[scan < piece.g_lo][::-1]:
            others = [float(p.curve(g)) for p in pieces
                      if p is not piece and p.covers(g)]
            if not others or max(others) <= P_first:
                break
            g_known = g
        g_lo = max(g_lo, g_known)
    scan = scan[scan >= g_lo]
    if scan.size < 2:
        return [], []

    def best_at(g):
        covering = [p for p in pieces if p.covers(g)]
        if not covering:
            return None
        return max(covering, key=lambda p: float(p.curve(g)))

    segments, crossings = [], []
    prev, g_prev = None, None
    for g in scan:
        w = best_at(g)
        if w is None:                       # no branch reaches this g
            prev, g_prev = None, g
            continue
        if prev is None:
            segments.append((w, g, g))
        elif w is prev:
            segments[-1] = (w, segments[-1][1], g)
        elif prev.covers(g) and w.covers(g_prev):
            g_t = brentq(lambda x: float(prev.curve(x) - w.curve(x)),
                         g_prev, g, xtol=1e-12, rtol=1e-14)
            crossings.append((prev, w, g_t))
            segments[-1] = (prev, segments[-1][1], g_t)
            segments.append((w, g_t, g))
        else:
            ended = not prev.covers(g)
            g_j = prev.g_hi if ended else w.g_lo
            P_prev, P_w = float(prev.curve(g_j)), float(w.curve(g_j))
            if abs(P_prev - P_w) > CONTINUOUS_RTOL * max(abs(P_prev), 1.0):
                what = (f"{prev.label!r} ends" if ended
                        else f"{w.label!r} begins")
                line.flag(f"branch {what} at g = {g_j:.3f} MeV inside the "
                          f"stable region and the two branches do not meet "
                          f"there (dP = {P_w - P_prev:.3g} MeV/fm^3): solve "
                          f"the branches over a wider density range")
            segments[-1] = (prev, segments[-1][1], g_j)
            segments.append((w, g_j, g))
        prev, g_prev = w, g
    return segments, crossings


# ---------------------------------------------------------------------------
# the window between two crossing branches
# ---------------------------------------------------------------------------

def _seed_values(lo, hi, w, pins=(False, False)):
    """Engine slot values for a mixture weighted w towards the high branch,
    from the two branches' own potentials at the crossing.

    The potentials the regime declares common are made common -- the
    physical mu_B, and (mu_C + mu_e) where each phase carries its own local
    leptons -- at the weighted average of the two branches' values, and each
    phase keeps its own local electron potential, its mu_C shifted to match.
    At w = 0 that is the low branch exactly with the high one a droplet at
    its potentials, which is what the chi = 0 boundary is, and symmetrically
    at w = 1. A kinetic baryon slot moves with the physical mu_B it carries.

    A phase declared self-neutral (`pins`) carries no local electrons, so the
    common (mu_C + mu_e) IS its mu_C, and it is taken at that phase's own: an
    insulator stays inside the band of mu_C where it is one only if the seed
    puts it there.
    """
    def mix(key):
        return (1.0 - w) * lo[key] + w * hi[key]

    mu_B = mix("mu_B")
    if pins[1] and not pins[0]:
        lam = hi["mu_C"]
    elif pins[0] and not pins[1]:
        lam = lo["mu_C"]
    else:
        lam = mix("mu_C") + mix("mu_e")
    values = {"chi": w, "n_B": mix("n_B"), "mu_C": mix("mu_C"),
              "mu_S": mix("mu_S"), "mu_nue": mix("mu_nue"),
              "mu_eG": mix("mu_e")}
    for position, row in (("H", lo), ("Q", hi)):
        values[f"mu_eL_{position}"] = row["mu_e"]
        values[f"mu_C_{position}"] = lam - row["mu_e"]
        values[f"slot_{position}"] = row["mu_slot"] + (mu_B - row["mu_B"])
    return values


def _slot_vector(slots, values):
    x = []
    for name in slots:
        if name.startswith(("mu_B_", "mu_tilde_B_")):
            x.append(values[f"slot_{name[-1]}"])
        else:
            x.append(values[name])
    return x


def _seed(slots, lo, hi, chi, pins=(False, False)):
    """The engine's fixed-chi unknown vector at a boundary (chi = 0 or 1)."""
    return _slot_vector(slots, _seed_values(lo, hi, chi, pins))


def _seeded(phase, rows):
    """`phase`, seeded from its own branch rows where it has no seed.

    A branch-declared phase carries no seed because a seed chooses the root.
    A seed taken from THE SAME BRANCH'S solved state is the
    one choice that cannot be wrong: it starts the phase's own solve in the
    basin of the root this branch is. It is a pure function of
    (T, n_B_guess) -- the row nearest n_B_guess -- so it is as constant across
    one engine solve as the engine requires.
    """
    seeds = [(r["n_B"], r["_seed"]) for r in rows
             if r.get("_seed") is not None]
    if phase.seed is not None or not seeds:
        return phase
    densities = np.array([n for n, _ in seeds])

    def seed(T, n_B_guess):
        return seeds[int(np.argmin(np.abs(densities - n_B_guess)))][1]

    return replace(phase, seed=seed)


_SOLVE_ERRORS = (RuntimeError, ValueError, np.linalg.LinAlgError)

#: Where in the crossing's density jump [n_lo, n_hi] the first mixed state
#: is looked for, in order, when the boundaries cannot be solved for
#: directly.
MID_FRACTIONS = (0.5, 0.3, 0.7)

#: Halvings a missed step of the walk out of a window may take back towards
#: the last state inside. Where the mixed system genuinely ends, every one of
#: them is a failing solve (`sweep`'s default is six); two still carry the
#: walk across a hard point inside the window.
WALK_BISECT = 2


@dataclass
class _Window:
    """What `_window` found: the boundaries, the mixed states at the grid
    densities inside, and what could not be done."""
    onset: object = None            # Result at chi = 0, or None
    offset: object = None           # Result at chi = 1, or None
    n_onset: float = float("nan")
    n_offset: float = float("nan")
    results: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _self_neutral(piece, g):
    """Does this branch carry no non-leptonic charge of its own at g
    (`SELF_NEUTRAL_YC`)? Read off its row nearest g."""
    row = min(piece.rows, key=lambda r: abs(gibbs_energy(r) - g))
    return bool(abs(row.get("Y_C", float("nan"))) <= SELF_NEUTRAL_YC)


def _pin_attempts(cs, eta, piece_lo, piece_hi, g):
    """The `self_neutral` declarations to try for one window, in order.

    Only where each phase carries local leptons (eta > 0 and a mode with
    leptons) is there anything to pin. First the declaration the branch rows
    make -- a branch neutral on its own at the crossing -- and then the
    others: inside a window the phases trade charge, so a branch charged on
    its own (gapless CFL at a held Y_C) can be the neutral insulator in the
    mixture. Each declaration is checked by the engine on the solved state,
    so trying a wrong one costs time, never a wrong answer.
    """
    if not (has_leptons(cs) and eta > 0.0):
        return [(False, False)]
    first = (_self_neutral(piece_lo, g), _self_neutral(piece_hi, g))
    rest = [p for p in ((False, True), (True, False), (False, False))
            if p != first]
    return [first] + rest


def _window(pair, piece_lo, piece_hi, g_t, eta, cs, T, nB, species,
            analytic_jac):
    """The eta-mixed window between two crossing branches.

    FAST PATH: both boundaries as the engine's fixed-chi solves seeded from
    the crossing, then `sweep_window` through the grid densities between. It
    holds wherever the window hugs the crossing -- the Maxwell window of beta
    equilibrium at eta = 1 above all.

    OTHERWISE, FROM INSIDE: one mixed solve half-way through the crossing's
    density jump, seeded from both branches, and from it a walk along the
    grid in both directions, every step warm started from the last (`sweep`).
    The walk IS the window's rows, and each end is where chi leaves (0, 1);
    that end is then refined by a fixed-chi solve seeded from the last state
    inside, and where the refinement fails it is the chi-interpolated bracket
    (noted). A walk that stops because the mixed system has no solution
    before chi reaches 0 or 1 has found a window that does not close with two
    phases -- a third one is needed there -- and that is noted too.
    """
    lo = dict(piece_lo.potentials_at(g_t), n_B=float(piece_lo.curve(g_t, 1)))
    hi = dict(piece_hi.potentials_at(g_t), n_B=float(piece_hi.curve(g_t, 1)))
    chi_slots = mixed_slots(cs, eta, pair, fixed_chi=True)
    slots = mixed_slots(cs, eta, pair)
    labels = f"{pair[0].name}|{pair[1].name}"
    pins = (pair[0].self_neutral, pair[1].self_neutral)
    out = _Window()

    try:
        on = solve_fixed_chi(pair, 0.0, eta, cs, T=T, n_B0=lo["n_B"],
                             x0=_seed(chi_slots, lo, hi, 0.0, pins),
                             species=species)
        off = solve_fixed_chi(pair, 1.0, eta, cs, T=T, n_B0=lo["n_B"],
                              x0=_seed(chi_slots, lo, hi, 1.0, pins),
                              species=species)
        if off.n_B > on.n_B:
            window = Window(on.n_B, off.n_B, [], on, off)
            results, _ = sweep_window(pair, window, nB, eta, cs, T=T,
                                      analytic_jac=analytic_jac,
                                      species=species)
            out.onset, out.offset = on, off
            out.n_onset, out.n_offset = float(on.n_B), float(off.n_B)
            out.results = [r for r in results if r.in_mixed_phase]
            return out
    except _SOLVE_ERRORS:
        pass

    mid = None
    for fraction in MID_FRACTIONS:
        n_mid = lo["n_B"] + fraction * (hi["n_B"] - lo["n_B"])
        try:
            mid = solve(pair, n_mid, eta, cs, T=T,
                        x0=_slot_vector(slots, _seed_values(lo, hi, fraction,
                                                            pins)),
                        n_B_guess=lo["n_B"], check_consistency=False,
                        analytic_jac=analytic_jac, species=species)
        except _SOLVE_ERRORS:
            mid = None
            continue
        if mid.in_mixed_phase:
            break
        mid = None
    if mid is None:
        out.notes.append(f"the {labels} window at eta = {eta:g}: no mixed "
                         f"state found inside the crossing's density jump "
                         f"{lo['n_B']:.4f} .. {hi['n_B']:.4f} fm^-3")
        return out

    def walk(start, path, direction):
        """Step along `path` from `start` while the mixture stays mixed:
        (states inside, last state inside, first state beyond, density where
        the mixed system had no solution)."""
        inside, last = [], start
        for n_B in path:
            try:
                stepped = sweep(pair, [last.n_B, float(n_B)], eta, cs, T=T,
                                x0=warm_start(last, slots),
                                nH0=last.th_H.n_B, analytic_jac=analytic_jac,
                                species=species, max_bisect=WALK_BISECT)
            except _SOLVE_ERRORS:
                stepped = []
            if not stepped or abs(stepped[-1].n_B - n_B) > 1e-12:
                return inside, last, None, float(n_B)
            r = stepped[-1]
            if not r.in_mixed_phase:
                return inside, last, r, None
            inside.append(r)
            last = r
        return inside, last, None, None

    for direction, target in ((+1, 1.0), (-1, 0.0)):
        path = (nB[nB > mid.n_B] if direction > 0 else nB[nB < mid.n_B][::-1])
        inside, last, beyond, stopped = walk(mid, path, direction)
        out.results += inside
        # The boundary, refined from the last state inside.
        guess = dict(last.potentials, n_B=last.n_B)
        try:
            edge = solve_fixed_chi(pair, target, eta, cs, T=T,
                                   n_B0=last.th_H.n_B,
                                   x0=[guess[s] for s in chi_slots],
                                   species=species)
        except _SOLVE_ERRORS:
            edge = None
        if edge is not None and (edge.n_B - last.n_B) * direction <= 0.0:
            edge = None                     # landed behind the walk
        if (edge is not None and beyond is not None
                and (beyond.n_B - edge.n_B) * direction < 0.0):
            edge = None                     # past a state already outside
        side = "offset" if direction > 0 else "onset"
        if edge is not None:
            n_edge = float(edge.n_B)
            if stopped is not None:
                # The walk stopped at a hard point INSIDE the window, which
                # goes on to this edge: walk back from the edge to fill the
                # grid densities between.
                back = nB[(nB - stopped) * direction >= 0.0]
                back = back[(n_edge - back) * direction > 0.0]
                start = replace(edge, potentials=dict(edge.potentials,
                                                      chi=target))
                more, _, _, _ = walk(start, back[::-1] if direction > 0
                                     else back, -direction)
                out.results += more
        elif beyond is not None:
            # chi interpolated between the last state inside and the first
            # beyond: the boundary to the grid's resolution, and said so
            f = (target - last.chi) / (beyond.chi - last.chi)
            n_edge = float(last.n_B + f * (beyond.n_B - last.n_B))
            out.notes.append(f"the {labels} window at eta = {eta:g}: its "
                             f"{side} is interpolated in chi, n_B = "
                             f"{n_edge:.4f} fm^-3")
        elif stopped is not None:
            n_edge = float(last.n_B)
            out.notes.append(f"the {labels} window at eta = {eta:g} does not "
                             f"close {'above' if direction > 0 else 'below'} "
                             f"n_B = {n_edge:.4f} fm^-3 with two phases: "
                             f"chi = {last.chi:.4f} there and the mixed "
                             f"system has no solution beyond it")
        else:
            n_edge = float(last.n_B)
            out.notes.append(f"the {labels} window at eta = {eta:g} reaches "
                             f"the end of the grid at n_B = {n_edge:.4f} "
                             f"fm^-3 (chi = {last.chi:.4f}); its {side} lies "
                             f"beyond: widen the grid")
        if direction > 0:
            out.offset, out.n_offset = edge, n_edge
        else:
            out.onset, out.n_onset = edge, n_edge
    out.results.sort(key=lambda r: r.n_B)
    return out


def _same_density(rows, n_B):
    for row in rows:
        if abs(row["n_B"] - n_B) <= 1e-9 * max(n_B, 1e-3):
            return row
    return None


# ---------------------------------------------------------------------------
# one line
# ---------------------------------------------------------------------------

def _raw_line(branch_rows, nB, line):
    """The lowest free energy f = eps - T s among the branches at each
    density: the raw equation of state, with the drop in P at a first-order
    switch left in it."""
    rows = []
    for n_B in nB:
        candidates = [r for rows_b in branch_rows.values()
                      if (r := _same_density(rows_b, n_B)) is not None]
        if not candidates:
            line.flag(f"no branch reached n_B = {n_B:g} fm^-3")
            continue
        best = min(candidates, key=lambda r: r["eps"] - r["T"] * r["s"])
        rows.append(dict(best))
    line.sequence = tuple(dict.fromkeys(r["branch"] for r in rows))
    return rows


def _constructed_line(phases, branch_rows, nB, eta, cs, T, species,
                      analytic_jac, line):
    seeded = {p.name: _seeded(p, branch_rows[p.name]) for p in phases}
    pairs = {(a, b): (seeded[a], seeded[b]) for a in seeded for b in seeded}
    pieces = []
    for label, rows in branch_rows.items():
        stretches = _pieces(label, rows)
        if len(stretches) > 1:
            line.flag(f"branch {label!r} has {len(stretches)} separate "
                      f"stable stretches: a first-order transition inside "
                      f"one branch; declare its roots as separate branches")
        pieces += stretches

    # Where the comparison is complete: a branch reaching the END of the
    # grid stops there for want of rows, one ending inside it stops because
    # it ends -- only the first kind bounds what is known.
    edge = 1e-9 * max(nB[-1], 1e-3)
    bottom = [p for p in pieces
              if abs(p.rows[0]["n_B"] - nB[0]) <= edge]
    tops = [p.g_hi for p in pieces
            if abs(p.rows[-1]["n_B"] - nB[-1]) <= edge]
    segments, crossings = _envelope(pieces, line, bottom,
                                    min(tops) if tops else np.inf)
    line.sequence = tuple(p.label for p, _, _ in segments)

    mixed = {}
    for piece_lo, piece_hi, g_t in crossings:
        labels = (piece_lo.label, piece_hi.label)
        n_lo = float(piece_lo.curve(g_t, 1))
        n_hi = float(piece_hi.curve(g_t, 1))
        t = Transition(labels=labels, eta=_eta_of(eta, labels), g=float(g_t),
                       P=float(piece_lo.curve(g_t)), n_lo=n_lo, n_hi=n_hi)
        if n_hi - n_lo <= CONTINUOUS_RTOL * n_lo:
            continue                        # no jump, nothing to construct
        if labels[0] == labels[1]:
            line.transitions.append(t)
            continue                        # flagged by _pieces already
        # The first declaration that builds the window cleanly wins; failing
        # that, the first that builds any of it, with its notes.
        found = None
        for pins in _pin_attempts(cs, t.eta, piece_lo, piece_hi, g_t):
            pair = tuple(replace(p, self_neutral=pin)
                         for p, pin in zip(pairs[labels], pins))
            attempt = _window(pair, piece_lo, piece_hi, g_t, t.eta, cs, T,
                              nB, species, analytic_jac)
            built_any = np.isfinite(attempt.n_onset + attempt.n_offset)
            if built_any and not attempt.notes:
                found = attempt
                break
            if found is None or (built_any and not np.isfinite(
                    found.n_onset + found.n_offset)):
                found = attempt
        for note in found.notes:
            line.flag(note)
        t = Transition(labels=labels, eta=t.eta, g=t.g, P=t.P, n_lo=n_lo,
                       n_hi=n_hi, n_onset=found.n_onset,
                       n_offset=found.n_offset, onset_state=found.onset,
                       offset_state=found.offset)
        line.transitions.append(t)
        if not t.exists:
            if not found.notes:
                line.flag(f"the {labels[0]}|{labels[1]} window at eta = "
                          f"{t.eta:g} could not be located")
            continue
        mixed[labels] = found.results
        # At chi = 0 the mixture IS the low branch at its own equilibrium, so
        # the two must agree; they do not when the branches and the mixture
        # were built with different species (muons, photons).
        on = found.onset
        g_on = (None if on is None
                else (on.eps + on.P - T * on.s) / on.n_B)
        if g_on is not None and piece_lo.covers(g_on):
            # the branch's own P at the onset's g, on its Hermite curve
            P_edge = float(piece_lo.curve(g_on))
            if abs(on.P - P_edge) > EDGE_RTOL * max(abs(P_edge), 1.0):
                line.flag(f"the {labels[0]}|{labels[1]} window's chi = 0 "
                          f"state has P = {on.P:.6g} against the branch's "
                          f"{P_edge:.6g} MeV/fm^3 at the same g: are the "
                          f"branches and `species` built with the same "
                          f"muons and photons?")

    built = [t for t in line.transitions if t.exists]
    for a, b in zip(built, built[1:]):
        if a.n_offset > b.n_onset:
            line.flag(f"windows {a.labels[0]}|{a.labels[1]} and "
                      f"{b.labels[0]}|{b.labels[1]} overlap on n_B = "
                      f"{b.n_onset:.4f} .. {a.n_offset:.4f} fm^-3: three "
                      f"phases coexist there, which the two-phase engine "
                      f"cannot represent (docs/DEFERRED.md)")

    # Which pure branch answers a density outside every window: the segment
    # of the envelope whose density range holds it.
    ranges = []
    for piece, g_from, g_to in segments:
        ranges.append((piece.label, float(piece.curve(g_from, 1)),
                       float(piece.curve(g_to, 1))))

    mixed_rows = {}
    for t in built:
        for r in mixed.get(t.labels, ()):
            if r.in_mixed_phase:
                row = composition_row(r)
                row.update(branch=f"{t.labels[0]}+{t.labels[1]}")
                mixed_rows[r.n_B] = row

    covered = ((min(a for _, a, _ in ranges), max(b for _, _, b in ranges))
               if ranges else (np.inf, -np.inf))
    rows, trimmed = [], []
    for n_B in nB:
        inside = next((t for t in built if t.contains(n_B)), None)
        if inside is not None:
            row = next((r for n, r in mixed_rows.items()
                        if abs(n - n_B) <= 1e-9 * max(n_B, 1e-3)), None)
            if row is None:
                line.flag(f"the mixed phase did not converge at n_B = "
                          f"{n_B:g} fm^-3")
                continue
            rows.append(row)
            continue
        if not covered[0] * (1 - 1e-9) <= n_B <= covered[1] * (1 + 1e-9):
            trimmed.append(float(n_B))
            continue
        label = next((lab for lab, a, b in ranges
                      if a * (1 - 1e-9) <= n_B <= b * (1 + 1e-9)), None)
        row = (None if label is None
               else _same_density(branch_rows[label], n_B))
        if row is None:
            line.flag(f"no stable state at n_B = {n_B:g} fm^-3")
            continue
        rows.append(dict(row))
    line.trimmed = tuple(trimmed)
    return rows


def _gate(rows, line):
    """CLAUDE.md section 8 on the delivered rows: P non-decreasing in n_B,
    with a plateau's solver jitter (`P_NOISE_RTOL`) clamped flat, and
    0 <= dP/deps <= 1 along the isotherm."""
    if len(rows) < 2:
        return rows
    P = np.array([r["P"] for r in rows])
    eps = np.array([r["eps"] for r in rows])
    drop = np.diff(P)
    scale = np.maximum(np.abs(P[:-1]), 1.0)
    real = drop < -P_NOISE_RTOL * scale
    if real.any():
        i = int(np.argmax(real))
        line.flag(f"P decreases by {abs(drop[i]):.3e} MeV/fm^3 at n_B = "
                  f"{rows[i]['n_B']:.4f} fm^-3")
        return rows
    P = np.maximum.accumulate(P)
    for row, p in zip(rows, P):
        row["P"] = float(p)
    deps = np.diff(eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        cs2 = np.where(deps > 0.0, np.diff(P) / deps, np.nan)
    bad = np.flatnonzero((cs2 < -1e-12) | (cs2 > 1.0 + 1e-12))
    if bad.size:
        i = int(bad[0])
        line.flag(f"dP/deps = {cs2[i]:.4f} at n_B = {rows[i]['n_B']:.4f} "
                  f"fm^-3 is outside [0, 1]")
    return rows


# ---------------------------------------------------------------------------
# the public entry points
# ---------------------------------------------------------------------------

def branch_table(phases, mode, species=None, axes=None, eta=1.0, fixed=None,
                 leptons=None, construct=True, analytic_jac=False,
                 progress=None, verbose=False):
    """The stable equation of state across N branches, on a grid.

    Parameters
    ----------
    phases : tuple of `Phase`
        One per branch, each carrying `branch_rows`, with unique names -- e.g.
        `eos.mixed.adapters.njl_branches(par, flags)` for the pairing patterns
        of one NJL parameter set. The tuple IS the parameter argument
        (CLAUDE.md section 5): each phase closes over its own model's numbers.
    mode : str
        One of the four modes; the fractions it fixes come as `axes` or
        `fixed`, and `leptons` is the fixed-fraction flag as everywhere.
    species : the ENGINE's `SpeciesFlags` -- the muons of the eta-split lepton
        domains and the photon gas, counted once over a mixture. They must
        match what the branches were built with, and a window whose chi = 0
        state disagrees with its own low branch is flagged.
    axes : {'nB': grid, 'T': grid, and any of 'Y_C', 'Y_S', 'Y_Le'}. An
        entropy axis raises: locating a window at fixed S/n_B puts an outer
        solve for T around it (docs/DEFERRED.md).
    eta : float in [0, 1], or {(low, high): eta} per transition with every
        pair not named at 1 -- 1 local charge neutrality, 0 global.
    construct : False returns the RAW equation of state -- the lowest free
        energy among the branches at each density, with its drop in P at a
        first-order switch -- from the same branch rows, at no extra cost.

    Returns
    -------
    (rows, lines) : the long-format rows, ascending in n_B within each line,
        and {(T, *fractions): `BranchLine`}. A row names its `branch` -- one
        label, or 'low+high' inside a window, where `chi` is the volume
        fraction of the high-density branch; a pure row keeps the columns
        its own model's row carries -- and test `line.deliverable` before
        handing a line to a structure solver.

    NON-CONVERGENCE IS A RETURN VALUE: a window that cannot be located, a
    density with no state, overlapping windows and a failed section 8 gate all
    come back as `deliverable = False` with the reason in `defect`. A
    malformed call raises before any solve.
    """
    phases = _checked_phases(phases)
    _checked_eta(eta, phases)
    axes = dict(axes or {})
    fixed = dict(fixed or {})
    if "nB" not in axes:
        raise ValueError("axes must contain 'nB'")
    if "SnB" in axes:
        raise NotImplementedError(
            "branch_table: an entropy-per-baryon axis is not wired -- the "
            "windows are located at fixed T (docs/DEFERRED.md); use 'T'")
    if "T" not in axes:
        raise ValueError("axes needs 'T'")
    if mode not in MODE_FRACTIONS:
        raise ValueError(f"unknown mode {mode!r}; expected one of "
                         f"{list(MODE_FRACTIONS)}")
    if verbose and progress is None:
        progress = print_progress

    nB = np.sort(np.asarray(axes["nB"], dtype=float))
    frac_keys = [k for k in FRACTION_AXES if k in axes]
    line_axes = {"T": axes["T"]}
    line_axes.update((k, axes[k]) for k in frac_keys)
    conditions_list = lines_from_axes(line_axes, fixed=fixed)

    # Every malformed request raises HERE, before the first solve: the
    # fractions the mode needs, and each phase's own refusal of the spec.
    specs = []
    for conditions in conditions_list:
        _, tv, fracs = split_conditions(conditions)
        for need in MODE_FRACTIONS[mode]:
            if need not in fracs:
                raise ValueError(f"mode {mode!r} needs {need!r} as an axis "
                                 f"or in `fixed`")
        cs = make_charge_spec(mode, fracs, leptons=leptons)
        for phase in phases:
            phase.branch_rows(cs, np.zeros(0), float(tv))
        specs.append((conditions, float(tv), fracs, cs))

    all_rows, lines = [], {}
    for i_line, (conditions, T, fracs, cs) in enumerate(specs, start=1):
        t0 = time.time()
        line = BranchLine(conditions=dict(conditions))
        branch_rows = {}
        for phase in phases:
            rows = phase.branch_rows(cs, nB, T)
            for row in rows:
                row["branch"] = phase.name
                row["g"] = gibbs_energy(row)
            branch_rows[phase.name] = rows
        if construct:
            rows = _constructed_line(phases, branch_rows, nB, eta, cs, T,
                                     species, analytic_jac, line)
        else:
            rows = _raw_line(branch_rows, nB, line)
        rows = [{k: v for k, v in r.items() if not k.startswith("_")}
                for r in rows]
        rows.sort(key=lambda r: r["n_B"])
        if construct:
            rows = _gate(rows, line)
        for row in rows:
            row.update(T=T, **{k: fracs[k] for k in MODE_FRACTIONS[mode]})
        all_rows += rows
        key = (T,) + tuple(round(float(fracs[k]), 6) for k in frac_keys)
        lines[key] = line
        if progress is not None:
            progress(dict(mode=mode, line=i_line, n_lines=len(specs),
                          temp_key="T", temp=T, fracs=dict(fracs),
                          n_solved=len(rows), n_requested=len(nB),
                          elapsed_s=time.time() - t0, eta=eta,
                          sequence=line.sequence,
                          transitions=line.transitions))
    return all_rows, lines


def branch_point(phases, mode, species=None, n_B=None, T=0.0, eta=1.0,
                 leptons=None, n_B_grid=None, construct=True,
                 analytic_jac=False, **conditions):
    """The stable state at one density, read off a line of `branch_table`.

    A state at one n_B is not decidable from that density alone: whether it
    is a pure branch or inside a window depends on where the branches cross,
    which is a statement about the curves P(g) around it. So the point is
    taken from a line on `n_B_grid` -- by default n_B/2 to 2 n_B -- with n_B
    added to it. The line must cover every branch at the point's g; widen
    the grid if the point sits near the end of a branch.

    Returns `PointResult(ok, message, point)` with `point` the row (a dict)
    and the line's `BranchLine` under `point["line"]`.
    """
    from eos.mixed.api import PointResult
    if n_B is None:
        raise ValueError("n_B is required")
    grid = (np.linspace(0.5 * n_B, 2.0 * n_B, 31) if n_B_grid is None
            else np.asarray(n_B_grid, dtype=float))
    grid = np.unique(np.append(grid, float(n_B)))
    rows, lines = branch_table(phases, mode, species=species,
                               axes={"nB": grid, "T": [float(T)]}, eta=eta,
                               fixed=conditions, leptons=leptons,
                               construct=construct,
                               analytic_jac=analytic_jac)
    line = next(iter(lines.values()))
    row = next((r for r in rows
                if abs(r["n_B"] - n_B) <= 1e-9 * max(n_B, 1e-3)), None)
    if row is None:
        return PointResult(False, line.defect or f"no state at n_B = {n_B:g}")
    row = dict(row, line=line)
    if not line.deliverable:
        return PointResult(True, f"converged; the line is not deliverable: "
                                 f"{line.defect}", row)
    return PointResult(True, f"converged in {row['branch']!r}", row)


def maxwell_envelope(lines, n_range=None, below="decided"):
    """The cold neutrinoless beta-equilibrium equation of state at eta = 1,
    from each branch's own line solved elsewhere.

    At T = 0 in neutrinoless beta equilibrium with every phase neutral by
    itself (eta = 1), baryon number is the only charge the phases share and
    g = (eps + P)/n_B is mu_B. The crossing of two branches' P(mu_B) curves
    at equal mu_B and P is then the Maxwell construction exactly, so the
    stable equation of state is the upper envelope of the curves with a
    plateau at every change of branch, and no mixed phase has to be solved.
    It is the construction `branch_table` makes at eta = 1 in this mode, on
    the same P(g) curves and the same envelope scan, without the engine
    solve that confirms each window there: it takes lines rather than
    phases, so a line can be cached, shifted (`eos.njl.singlet_vector_terms`)
    or shared between pairings before it is compared.

    Two stable stretches of ONE line (a loop: a first-order onset inside a
    model, like a Delta onset whose scalar attraction wins) cross the same
    way, and the plateau between them is built like any other: at eta = 1
    every transition is a Maxwell one.

    Parameters
    ----------
    lines : {label: (n_B, P, eps)}
        Each branch in its own neutrinoless beta equilibrium at T = 0 with
        local charge neutrality, as arrays ascending in n_B [fm^-3,
        MeV/fm^3, MeV/fm^3]: P and eps are totals, the leptons included.
    n_range : (n_lo, n_hi), optional
        The densities the lines were requested over. A line whose first row
        is n_lo may continue below it and one whose last row is n_hi above
        it; a line ending inside the range ends because its branch does (a
        pairing pattern merging into another, a scalar collapse). Above the
        lowest mu_B reached at n_hi another line could still overtake unseen,
        so the envelope stops there. Default: the lowest first and the
        highest last density of the lines.
    below : 'decided' | 'tangent'
        What a line open below says under its first row (mu_1, P_1, n_1).
        Along a branch P is convex in mu_B with slope n_B, so there
            P_1 - n_1 (mu_1 - mu_B)  <=  P(mu_B)  <=  P_1 .
        'decided' (the default, the rule of `branch_table`) delivers only
        where the upper bound already loses: the densities of the other
        lines below that are `trimmed`. That is rigorous and can be loose: a
        line whose first P is positive (a quark line with a repulsive vector
        coupling) leaves the hadronic rows undecided up to where their P
        reaches it, though below its own first row the quark phase turns
        into the vacuum. 'tangent' takes the line to LOSE below its first
        row, the reading of a line solved down to where its branch stops
        mattering. Either way the lower bound is checked: where the tangent
        already beats the other branches the line certainly wins below its
        first row and its label goes into `line.wins_below`. If that is
        inside the delivered range ('tangent' took it to lose there) the
        line is also flagged: it has to be solved lower to be read.

    Returns
    -------
    (rows, line) : the rows ascending in n_B -- n_B, P, eps, mu_B and
        `branch`, the label of the branch or 'low+high' for the two
        coexisting states of a plateau, with `chi` = 0 and 1 and both at the
        plateau's P -- and a `BranchLine` with the `sequence`, the
        `Transition`s (eta = 1, n_onset = n_lo and n_offset = n_hi, the
        Maxwell window), the densities of the lines' rows `trimmed` at a
        mu_B below or above what the envelope decides, `wins_below`, and
        `deliverable`/`defect` after the CLAUDE.md section 8 gate. The rows
        are the table a structure solver integrates: the plateau's two
        states are exactly its edges.

    A line that is not ascending, or an empty `lines`, raises.
    """
    if not lines:
        raise ValueError("maxwell_envelope needs at least one line")
    if below not in ("decided", "tangent"):
        raise ValueError(f"below must be 'decided' or 'tangent', got {below!r}")
    rows_of = {}
    for label, (n_B, P, eps) in lines.items():
        n_B, P, eps = (np.asarray(a, dtype=float) for a in (n_B, P, eps))
        if not (n_B.shape == P.shape == eps.shape and n_B.ndim == 1):
            raise ValueError(f"line {label!r}: n_B, P and eps must be 1-D "
                             f"arrays of one length")
        if np.any(np.diff(n_B) <= 0.0):
            raise ValueError(f"line {label!r} is not ascending in n_B")
        rows = []
        for n, p, e in zip(n_B, P, eps):
            rows.append(dict(n_B=float(n), P=float(p), eps=float(e),
                             mu_B=float((e + p) / n), T=0.0, s=0.0,
                             branch=label))
        rows_of[label] = rows
    firsts = [rows[0]["n_B"] for rows in rows_of.values() if rows]
    lasts = [rows[-1]["n_B"] for rows in rows_of.values() if rows]
    n_lo, n_hi = (min(firsts), max(lasts)) if n_range is None else n_range

    line = BranchLine(conditions={"T": 0.0})
    pieces = []
    for label, rows in rows_of.items():
        pieces += _pieces(label, rows)
    edge = 1e-9 * max(n_hi, 1e-3)
    bottom = [p for p in pieces if abs(p.rows[0]["n_B"] - n_lo) <= edge]
    tops = [p.g_hi for p in pieces if abs(p.rows[-1]["n_B"] - n_hi) <= edge]

    segments, crossings = _envelope(pieces, line,
                                    bottom if below == "decided" else (),
                                    min(tops) if tops else np.inf)
    line.sequence = tuple(p.label for p, _, _ in segments)

    # an open line whose tangent at its first row (the convexity lower bound
    # on its P below it) beats every other branch somewhere down there. Where
    # that is inside what the envelope delivers ('tangent' took the line to
    # lose there), the delivered table is wrong and the line is flagged.
    g_start, g_end = ((segments[0][1], segments[-1][2]) if segments
                      else (np.inf, -np.inf))
    for piece in bottom:
        first = piece.rows[0]
        others = [q for q in pieces if q.label != piece.label]
        wins, delivered_there = False, False
        for row in (r for q in others for r in q.rows):
            g = row["mu_B"]
            if g >= first["mu_B"]:
                continue
            stable = max(float(q.curve(g)) for q in others if q.covers(g))
            tangent = first["P"] - first["n_B"] * (first["mu_B"] - g)
            if tangent > stable:
                wins = True
                delivered_there = g >= g_start
                if delivered_there:
                    break                   # nothing more to learn
        if wins:
            line.wins_below += (piece.label,)
        if delivered_there:
            line.flag(f"branch {piece.label!r} wins below its first row "
                      f"(n_B = {first['n_B']:g} fm^-3), where the envelope "
                      f"took it to lose: its tangent there, a lower bound on "
                      f"its P, exceeds the stable branch; solve it lower")

    # each piece's rows inside the stretch of the envelope it wins, then the
    # two coexisting states of every plateau
    rows = []
    for piece, g_from, g_to in segments:
        for row in piece.rows:
            g = row["mu_B"]
            if g_from <= g <= g_to:
                rows.append(dict(row))
    for piece_lo, piece_hi, g_t in crossings:
        labels = (piece_lo.label, piece_hi.label)
        n_t_lo = float(piece_lo.curve(g_t, 1))
        n_t_hi = float(piece_hi.curve(g_t, 1))
        P_t = float(piece_lo.curve(g_t))
        t = Transition(labels=labels, eta=1.0, g=float(g_t), P=P_t,
                       n_lo=n_t_lo, n_hi=n_t_hi, n_onset=n_t_lo,
                       n_offset=n_t_hi)
        if n_t_hi - n_t_lo <= CONTINUOUS_RTOL * n_t_lo:
            continue                        # the branches meet without a jump
        line.transitions.append(t)
        name = f"{labels[0]}+{labels[1]}"
        for n, chi in ((n_t_lo, 0.0), (n_t_hi, 1.0)):
            rows.append(dict(n_B=n, P=P_t, eps=g_t * n - P_t, mu_B=float(g_t),
                             T=0.0, s=0.0, branch=name, chi=chi))
    # a pure row exactly at a plateau's mu_B IS one of its two coexisting
    # states, already delivered as the plateau's edge: keep it once
    plateau_g = [t.g for t in line.transitions]
    rows = [r for r in rows
            if "chi" in r
            or not any(abs(r["mu_B"] - g) <= 1e-12 * g for g in plateau_g)]
    rows.sort(key=lambda r: r["n_B"])

    if rows:
        # every line's rows at a mu_B the envelope does not decide
        trimmed = sorted({r["n_B"] for rs in rows_of.values() for r in rs
                          if r["mu_B"] < g_start * (1 - 1e-12)
                          or r["mu_B"] > g_end * (1 + 1e-12)})
        line.trimmed = tuple(trimmed)
    else:
        line.flag("the lines decide the stable state nowhere")
    rows = [{k: v for k, v in r.items() if k not in ("T", "s")} for r in rows]
    return _gate(rows, line), line


__all__ = ["Transition", "BranchLine", "branch_table", "branch_point",
           "maxwell_envelope", "gibbs_energy"]
