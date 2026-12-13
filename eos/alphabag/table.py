"""Table driver for alphaBag: a TableSpec, and build_table() that solves it.

A table is a set of lines -- one per temperature and per combination of the
fractions the mode fixes (or, for the paired phase, per pairing gap) -- each
swept along the baryon density with a warm start. That loop is not written
here: it is `eos.general.tabulate`, shared with every other model. What this
module supplies is the alphaBag-specific part, which is only three things:
which solver a mode name means, what a solved point carries into the next warm
start, and how a point flattens into a table row.

    spec = TableSpec(Parameters.default(), "beta_eq_neutrinoless",
                     axes={"nB": np.linspace(0.3, 2.0, 100), "T": [0.0, 30.0]})
    result = build_table(spec, verbose=True)

The colour-flavour locked phase is driven through the same spec, as the mode
name `cfl` with a `Delta0` axis: it is a phase rather than an equilibrium, but
it is a line-per-parameter sweep along density like any other and there is no
reason for it to have a second driver.
"""
from dataclasses import dataclass, field

import numpy as np

from eos.general.tabulate import (
    lines_from_axes, sweep_lines, TEMPERATURE_AXES,
)
from eos.general.modes import resolve_leptons
from eos.alphabag.parameters import Parameters
from eos.alphabag.solver import (
    MODE_FRACTIONS, solve_beta_eq_neutrinoless, solve_beta_eq_neutrino_trapped,
    solve_cfl, solve_fixed_yc, solve_fixed_yc_ys, warm_start,
)
from eos.alphabag.species import SpeciesFlags


#: How many times a missed density step may be halved back towards the last
#: solved point. alphaBag has two real thresholds along a density sweep -- the
#: strange quark's onset, and the gap closing at T_c in the paired phase --
#: so a warm start carried across one grid interval can land outside the
#: basin, which is what a bisected step walks through.
MAX_BISECT = 6


def solve_at(params, mode, n_B, conditions, species, leptons, x0=None):
    """One point of a table: dispatch to the mode's solver.

    `conditions` carries the line's temperature (`T`) and whichever fractions
    the mode fixes -- or, for `cfl`, the pairing gap -- under the spec names.
    Non-convergence comes back on the result, not as an exception.
    """
    T = conditions["T"]
    if mode == "beta_eq_neutrinoless":
        return solve_beta_eq_neutrinoless(params, n_B, T, species,
                                          initial_guess=x0)
    if mode == "beta_eq_neutrino_trapped":
        return solve_beta_eq_neutrino_trapped(
            params, n_B, conditions["Y_Le"], T, species, initial_guess=x0)
    if mode == "fixed_YC":
        return solve_fixed_yc(params, n_B, conditions["Y_C"], T, species,
                              leptons=leptons, initial_guess=x0)
    if mode == "fixed_YC_YS":
        return solve_fixed_yc_ys(
            params, n_B, conditions["Y_C"], conditions["Y_S"], T, species,
            leptons=leptons, initial_guess=x0)
    if mode == "cfl":
        # The paired phase carries no lepton condition, and three of the
        # sectors are not its physics: `gluons` (the eight gluons are
        # Meissner-massive, only the rotated photon stays massless),
        # `thermal_neutrinos` (the paired phase has never carried the gas --
        # docs/DEFERRED.md) and `two_flavour` (locking fixes Y_S = +1). All
        # three are refused inside `solve_cfl`, where the flags object now
        # arrives, so a direct caller meets the same refusal rather than
        # having it silently dropped (CLAUDE.md section 4).
        return solve_cfl(params, n_B, T, conditions["Delta0"], species,
                         initial_guess=x0)
    raise ValueError(f"unknown mode {mode!r}; expected one of "
                     f"{list(MODE_FRACTIONS)}")


def quark_row(result, mode):
    """Flatten one solved point into a table row.

    Keyed the way `eos.vmit.table.quark_row` and `eos.dd2.table.hadronic_row`
    key their points, so a quark table and a hadronic one concatenate without
    renaming: chi = 1 and phase = 'Q' say the matter is entirely deconfined.
    The paired phase adds the gap it was solved at, which is the one thing a
    reader cannot recover from the other columns.
    """
    n_B = result.n_B
    row = dict(n_B=n_B, T=result.T, chi=1.0, phase="Q",
               P=result.P, eps=result.eps, s=result.s,
               S_per_B=(result.s / n_B if n_B else 0.0),
               mu_B=result.mu_B, mu_C=result.mu_C, mu_S=result.mu_S,
               mu_e=result.mu_e,
               Y_C=result.Y_C, Y_S=result.Y_S,
               Y_u=result.Y_u, Y_d=result.Y_d, Y_s=result.Y_s,
               Y_e=result.Y_e)
    if mode == "beta_eq_neutrino_trapped":
        row["Y_nue"] = result.Y_nu
        row["mu_nue"] = result.mu_nu
    if mode == "cfl":
        row["Delta0"] = result.Delta0
        row["Delta"] = result.Delta
    return row


@dataclass
class TableSpec:
    """One table request.

    axes  : {'nB': grid, exactly one of 'T'/'SnB': grid, and optionally any
            condition the mode fixes ('Y_C', 'Y_S', 'Y_Le', or 'Delta0' for
            the paired phase) as a further axis}
    fixed : scalar values for the conditions the mode needs and the axes do
            not sweep
    leptons: for the fixed-fraction modes, whether neutralizing electrons are
            added. None leaves it at alphaBag's leptonless default; in the
            beta-equilibrium modes the leptons are constitutive, so True is
            redundant and ignored and False raises. The paired phase is
            neutral by construction.
    """
    params: Parameters = field(default_factory=Parameters.default)
    mode: str = "beta_eq_neutrinoless"
    axes: dict = field(default_factory=dict)
    include: SpeciesFlags = field(default_factory=SpeciesFlags)
    fixed: dict = field(default_factory=dict)
    leptons: bool = None

    def __post_init__(self):
        if "nB" not in self.axes:
            raise ValueError("TableSpec.axes must contain 'nB'")
        if self.mode not in MODE_FRACTIONS:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of "
                             f"{list(MODE_FRACTIONS)}")
        temp_keys = [k for k in self.axes if k in TEMPERATURE_AXES]
        if len(temp_keys) != 1:
            raise ValueError("TableSpec.axes needs exactly one of 'T' / 'SnB'")
        if temp_keys[0] == "SnB":
            raise NotImplementedError(
                "alphaBag tables take a temperature axis; the "
                "entropy-per-baryon axis is not wired "
                "(see docs/DEFERRED.md)")
        # Every condition the mode fixes must arrive, as an axis or a scalar.
        supplied = set(self.axes) | set(self.fixed)
        for key in MODE_FRACTIONS[self.mode]:
            if key not in supplied:
                raise ValueError(f"mode {self.mode!r} needs {key!r}, as an "
                                 f"axis or in fixed")
        self.leptons = resolve_leptons(self.mode, self.leptons, default=False)


@dataclass
class TableResult:
    spec: TableSpec
    nB: np.ndarray
    #: One entry per line, parallel to `points`: the conditions that line was
    #: solved at ({'T': ..., and whichever conditions the mode fixes}).
    lines: list
    #: points[i_line][i_nB], the solved states of each line. With
    #: skip_errors a line is shorter than `nB`.
    points: list


def build_table(spec, skip_errors=True, rows=False, progress=None,
                verbose=False):
    """Solve a TableSpec over the product of its temperature and fraction axes.

    Within a line the density axis is swept with a warm start: each solved
    point seeds the next, and where a solve misses the step is bisected, which
    is what carries the sweep through the strange-quark onset rather than
    stopping at it. A warm start is only valid within its own mode, since the
    unknown vectors differ.

    rows=False (default) returns a `TableResult`. rows=True instead returns
    the long format `eos.general.table_io` writes -- one flat dict per solved
    point.

    skip_errors=True drops points the solver could not reach instead of
    aborting the table; progress/verbose report per line, in the shape every
    table builder in this repository uses.
    """
    axes = {k: v for k, v in spec.axes.items() if k != "nB"}
    lines = lines_from_axes(axes, fixed=spec.fixed)

    def solve(n_B, conditions, x0):
        return solve_at(spec.params, spec.mode, n_B, conditions, spec.include,
                        spec.leptons, x0=x0)

    def seed(point):
        return warm_start(point, spec.mode,
                          two_flavour=spec.include.two_flavour)

    points = sweep_lines(lines, spec.axes["nB"], solve, warm_start=seed,
                         skip_errors=skip_errors, progress=progress,
                         verbose=verbose, mode=spec.mode,
                         max_bisect=MAX_BISECT)
    result = TableResult(spec=spec,
                         nB=np.asarray(spec.axes["nB"], dtype=float),
                         lines=lines, points=points)
    return rows_from_result(result) if rows else result


def rows_from_result(result):
    """A solved `TableResult` as the long-format rows `eos.general.table_io`
    writes. Separate from `build_table` so a table already in hand can be
    written out without being solved a second time.
    """
    out = []
    for conditions, line in zip(result.lines, result.points):
        for point in line:
            row = quark_row(point, result.spec.mode)
            # The line's conditions are recorded, but never on top of a
            # quantity the row already carries: Y_C in the row is the charge
            # the solved state turned out to have, which is what a table is
            # for, not the value that was asked for.
            for key, value in conditions.items():
                row.setdefault(key, value)
            out.append(row)
    return out
