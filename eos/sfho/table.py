"""
table.py
========
The grid driver: a `TableSpec` naming the parametrization, the mode, the axes
and the active species, and `build_table` solving that grid.

One driver, not one per mode. A mode is a declaration (`eos.general.modes`),
`MODES` below says which declaration each table mode name means, and the sweep
never branches on it again. The density axis is the stiff one, so it is swept
innermost and warm-started -- the continuation tactics are on
`_continuation_guess`. The temperature axis is given either as 'T' or, per
CLAUDE.md section 3, as entropy per baryon 'SnB', which moves T into the
unknown vector.

`eos.dd2.table` has the same three names with the same meanings -- `TableSpec`,
`build_table`, `TableResult` -- and `build_table(rows=True)` emits the same row
keys, so a purely hadronic table from either model concatenates with a hybrid
table from `eos.mixed` without renaming a column.

References:
- Fortin, Oertel, Providencia, PASA 35 (2018) e044
- Steiner, Hempel, Fischer, ApJ 774 (2013) 17
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List
from itertools import product

from eos.general import modes
from eos.sfho.species import SpeciesFlags
from eos.sfho.solver import (
    EoSPoint, solve_mode, default_guess, warm_start,
)
from eos.sfho.parameters import Parameters


# =============================================================================
# THE MODES A TABLE CAN BE BUILT IN
# =============================================================================

#: Table mode name -> the `eos.general.modes` factory that declares it, plus
#: whether neutralizing leptons are present. The names are CLAUDE.md section
#: 3's, and match the ones `eos.dd2.table` and `eos.mixed` offer, so the same
#: table is requested from any of the three the same way:
#:
#:   beta_eq_neutrinoless      charge-neutral beta equilibrium, neutrinos escape
#:   beta_eq_neutrino_trapped  ... with the electron family trapped at Y_Le
#:   fixed_YC                  fixed non-leptonic charge fraction
#:   fixed_YC_YS               charge and strangeness fixed
#:
#: Whether the neutralizing electrons are present is the orthogonal `leptons`
#: flag of CLAUDE.md section 3, carried beside the mode rather than folded
#: into its name: with leptons=False the matter is charged, which is what a
#: mixed-phase construction needs per pure phase before imposing global
#: neutrality. `takes_leptons` says which modes the flag applies to -- in the
#: beta-equilibrium modes the leptons are what the equilibrium is about.
MODES = {
    "beta_eq_neutrinoless":     dict(spec=modes.beta_eq_neutrinoless),
    "beta_eq_neutrino_trapped": dict(spec=modes.beta_eq_neutrino_trapped),
    "fixed_YC":                 dict(spec=modes.fixed_YC, takes_leptons=True),
    "fixed_YC_YS":              dict(spec=modes.fixed_YC_YS, takes_leptons=True),
}

#: mode name -> the fractions it consumes, in the order its factory takes
#: them. Supplied either as a `TableSpec.axes` grid, to be swept, or as a
#: scalar in `TableSpec.fixed`.
MODE_FRACTIONS = {
    "beta_eq_neutrinoless": (),
    "beta_eq_neutrino_trapped": ("Y_Le",),
    "fixed_YC": ("Y_C",),
    "fixed_YC_YS": ("Y_C", "Y_S"),
}


def mode_spec(mode: str, fracs: Dict[str, float],
              leptons: bool = None) -> modes.ModeSpec:
    """The `ModeSpec` a mode name declares, at these fractions and this flag.

    One place where a name becomes a declaration; nothing downstream of here
    branches on the name again. `leptons` is the section 3 flag: it applies to
    the fixed-fraction modes, and `leptons=None` is the caller not naming it,
    which SFHo reads as its leptonless default. What an explicit value means
    on a beta-equilibrium mode is `eos.general.modes.resolve_leptons`'s.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {list(MODES)}")
    entry = dict(MODES[mode])
    factory = entry.pop("spec")
    leptons = modes.resolve_leptons(mode, leptons, default=False)
    if entry.pop("takes_leptons", False):
        entry["leptons"] = leptons
    values = []
    for key in MODE_FRACTIONS[mode]:
        if key not in fracs:
            raise ValueError(f"mode {mode!r} needs fixed[{key!r}]")
        values.append(fracs[key])
    return factory(*values, **entry)


# =============================================================================
# ONE POINT AS A ROW
# =============================================================================

def hadronic_row(r: EoSPoint) -> Dict[str, Any]:
    """Flatten one solved point into a dict row.

    Keyed the way `eos.dd2.table.hadronic_row` and `eos.mixed.composition_row`
    key theirs, so a pure-hadronic table and a hybrid table concatenate without
    renaming anything. chi = 0 and phase = 'H': no quark matter is present.

    Y_C and Y_S are the TOTAL non-leptonic fractions read off the solved state,
    so they count the thermal meson gas as well as the baryons (CLAUDE.md
    section 2) -- at T = 40 MeV with pions the two differ by 10 to 20 percent.
    """
    n_B = r.n_B
    row = dict(n_B=n_B, T=r.T, chi=0.0, phase="H",
               P=r.P, eps=r.eps, s=r.s,
               S_per_B=r.entropy_per_baryon,
               mu_B=r.matter.mu_B, mu_C=r.matter.mu_C, mu_S=r.matter.mu_S,
               Y_C=r.matter.Y_C, Y_S=r.matter.Y_S,
               mu_e=r.leptons.mu_e, mu_nue=r.leptons.mu_nue,
               Y_e=r.leptons.densities['e-'] / n_B, **{"Y_mu-": 0.0})
    for name, n in r.matter.densities.items():
        row[f"Y_{name}"] = n / n_B
    if r.leptons.densities['nu_e']:
        row["Y_nue"] = r.leptons.densities['nu_e'] / n_B
    return row


# =============================================================================
# THE REQUEST AND THE RESULT
# =============================================================================

@dataclass
class TableSpec:
    """One table request.

    parametrization: the Parameters to solve with -- an argument, never module
        state, because inference varies it (CLAUDE.md section 6)
    mode : a key of MODES
    axes : {'nB': grid, exactly one of 'T'/'SnB': grid, and optionally any of
           'Y_C'/'Y_S'/'Y_Le': grid to sweep that fraction as a further axis}
    include: the active degrees of freedom
    fixed: scalar values for the fractions the mode needs that are not swept
    leptons: for the fixed-fraction modes, whether the neutralizing electrons
        are present. The orthogonal flag of CLAUDE.md section 3, not part of
        the mode name. None leaves it at SFHo's leptonless default; on a
        beta-equilibrium mode True is redundant and ignored and False raises.
    """
    parametrization: Parameters
    mode: str
    axes: dict
    include: SpeciesFlags = field(default_factory=SpeciesFlags)
    fixed: dict = field(default_factory=dict)
    leptons: bool = None

    def __post_init__(self):
        if "nB" not in self.axes:
            raise ValueError("TableSpec.axes must contain 'nB'")
        temp_axes = [k for k in self.axes if k in ("T", "SnB")]
        if len(temp_axes) != 1:
            raise ValueError("TableSpec.axes needs exactly one of 'T' / 'SnB'")
        self._temp_key = temp_axes[0]
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of "
                             f"{list(MODES)}")
        self._frac_keys = [k for k in ("Y_C", "Y_S", "Y_Le") if k in self.axes]
        # Validate early that every fraction the mode needs is supplied, by an
        # axis or a scalar; an axis value stands in here only for the check.
        probe = dict(self.fixed)
        probe.update({k: 0.0 for k in self._frac_keys})
        mode_spec(self.mode, probe, self.leptons)


@dataclass
class TableResult:
    spec: TableSpec
    nB: np.ndarray
    temp_values: np.ndarray               # the T or S/A grid
    temp_key: str                         # 'T' or 'SnB'
    points: list                          # points[i_combo][i_nB] EoSPoint
    #: [(temperature value, {fraction: value}), ...], parallel to `points`.
    #: One entry per line; with no fraction axes it is one entry per
    #: temperature and the dict is empty.
    combos: list = None


def _print_progress(info):
    """The built-in progress printer (verbose=True)."""
    fracs = "".join(f" {k}={v:g}" for k, v in info["fracs"].items())
    print(f"[{info['line']}/{info['n_lines']}] {info['mode']} "
          f"{info['temp_key']}={info['temp']:g}{fracs}: "
          f"{info['n_solved']}/{info['n_requested']} points "
          f"in {info['elapsed_s']:.1f}s")


# =============================================================================
# THE WARM-STARTED SWEEP
# =============================================================================

def _continuation_guess(seeds, seed_nB, n_B):
    """The seed for the next density from the ones already solved on this line.

    Linear extrapolation in n_B from the last two converged points, which is
    what makes a fine density sweep cheap: every unknown varies smoothly with
    n_B away from a threshold, so a first-order step lands close enough that
    the solve takes a few iterations. With only one point behind it there is
    nothing to extrapolate along and that point is reused as it stands.

    Returns None when the line is empty, and the caller falls back to the
    cold start.
    """
    if len(seeds) >= 2 and abs(seed_nB[-1] - seed_nB[-2]) > 1e-15:
        slope = (seeds[-1] - seeds[-2]) / (seed_nB[-1] - seed_nB[-2])
        return seeds[-1] + slope * (n_B - seed_nB[-1])
    if seeds:
        return seeds[-1].copy()
    return None


def build_table(spec: TableSpec, skip_errors: bool = False,
                rows: bool = False, progress=None, verbose: bool = False):
    """
    Solve the TableSpec grid over the product of its temperature and fraction
    axes. Within each combination the n_B sweep is warm-started along density
    (the stiff axis); the 'SnB' axis puts T in the unknown vector instead of
    imposing it.

    rows=False (default) returns a `TableResult`, whose `points` are indexed
    [i_combination][i_nB] -- one line per (temperature, fractions) pair, in the
    order `TableResult.combos` records.

    rows=True instead returns the long format: a list with one flat dict per
    CONVERGED point, ready for `eos.general.table_io` and
    `EOSTable_for_TOV.from_rows`.

    skip_errors: SFHo reports non-convergence as a return value rather than an
    exception (CLAUDE.md section 6), so this chooses what happens to such a
    point rather than whether it is fatal: True drops it from its line and
    resets the warm start, False keeps it in place with converged=False for
    the caller to filter. Either way `rows=True` emits converged points only.

    progress: optional callable, invoked once per completed line with a dict
    {mode, line, n_lines, temp_key, temp, fracs, n_solved, n_requested,
    elapsed_s} -- the same shape every table builder in this repository uses.
    Default is silent; verbose=True installs the built-in one-line printer.
    Deep solver code never prints.
    """
    if verbose and progress is None:
        progress = _print_progress
    par = spec.parametrization
    flags = spec.include
    nB = np.asarray(spec.axes["nB"], dtype=float)
    temp = np.asarray(spec.axes[spec._temp_key], dtype=float)
    isentropic = spec._temp_key == "SnB"
    frac_keys = spec._frac_keys
    frac_grids = [np.atleast_1d(np.asarray(spec.axes[k], float))
                  for k in frac_keys]
    n_lines = len(temp) * max(1, int(np.prod([len(g) for g in frac_grids])))

    points, combos = [], []
    previous_line = None      # the line before this one, seeds it point by point
    # Fractions outermost, temperature innermost, so consecutive lines differ
    # by a step in T (or S/A) at the same composition. That is the smaller step
    # for every unknown, which is what makes the line-to-line seeding below
    # worth having; `TableResult.combos` records the order it produced.
    for combo in product(*frac_grids) if frac_grids else [()]:
        for tv in temp:
            fracs = dict(spec.fixed)
            fracs.update(zip(frac_keys, (float(c) for c in combo)))
            spec_mode = mode_spec(spec.mode, fracs, spec.leptons)
            T = None if isentropic else float(tv)
            SnB = float(tv) if isentropic else None
            # The cold start needs a temperature even when T is an unknown;
            # 10 MeV is the solver's own default seed for that case.
            T_seed = 10.0 if isentropic else float(tv)

            combos.append((float(tv), dict(zip(frac_keys, map(float, combo)))))
            t_line = time.time()
            line, seeds, seed_nB = [], [], []
            for i, n in enumerate(nB):
                cold = default_guess(spec_mode, float(n), T_seed, par,
                                     SnB=SnB)
                x0 = _continuation_guess(seeds, seed_nB, float(n))
                if x0 is None and previous_line is not None and i < len(previous_line):
                    # Nothing solved yet on this line: take the point at the
                    # same density from the previous one. A step in T or in a
                    # fraction moves the unknowns far less than a step in n_B.
                    neighbour = previous_line[i]
                    if neighbour.converged:
                        x0 = warm_start(neighbour, spec_mode, isentropic)
                if x0 is None:
                    x0 = cold
                r = solve_mode(par, float(n), flags, spec_mode, T=T, SnB=SnB,
                               x0=x0)
                if not r.converged and x0 is not cold:
                    r = solve_mode(par, float(n), flags, spec_mode, T=T,
                                   SnB=SnB, x0=cold)
                if r.converged:
                    seeds.append(warm_start(r, spec_mode, isentropic))
                    seed_nB.append(float(n))
                    if len(seeds) > 2:
                        seeds.pop(0)
                        seed_nB.pop(0)
                    line.append(r)
                elif skip_errors:
                    seeds, seed_nB = [], []     # reset the warm start past a gap
                else:
                    line.append(r)
            points.append(line)
            previous_line = line
            # `fracs` is the FULL set the line was solved at, swept and
            # fixed alike (CLAUDE.md section 5); `combos` records only the
            # swept keys, because that is the grid axis order it indexes.
            if progress is not None:
                progress(dict(mode=spec.mode, line=len(points),
                              n_lines=n_lines, temp_key=spec._temp_key,
                              temp=float(tv), fracs=dict(fracs),
                              n_solved=sum(1 for r in line if r.converged),
                              n_requested=len(nB),
                              elapsed_s=time.time() - t_line))

    result = TableResult(spec=spec, nB=nB, temp_values=temp,
                         temp_key=spec._temp_key, points=points, combos=combos)
    return rows_from_result(result) if rows else result


def rows_from_result(result: TableResult) -> List[Dict[str, Any]]:
    """A solved `TableResult` to the long-format rows `eos.general.table_io`
    writes -- the same shape `eos.dd2.rows_from_result` produces.

    Separate from `build_table` so a table already solved for its
    `TableResult` can be written out without being solved a second time.
    Non-converged points are dropped here: a row is a state, and a point that
    did not converge is not one.
    """
    out = []
    for (tv, fracs), line in zip(result.combos, result.points):
        for r in line:
            if not r.converged:
                continue
            row = hadronic_row(r)
            row.update(fracs)
            if result.temp_key == "SnB":
                row["SnB"] = tv
            out.append(row)
    return out

