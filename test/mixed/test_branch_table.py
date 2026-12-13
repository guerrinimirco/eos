"""The stable equation of state across the pairing patterns of one NJL set:
`eos.mixed.branch_table` over `njl_branches`.

What it pins:

  - in neutrinoless beta equilibrium at eta = 1 the 2SC -> CFL transition is
    the Maxwell window `test_locate_maxwell.py` pins (`NJL_WINDOW`): one
    crossing of the P(g) curves, a constant-pressure plateau between the two
    edges, and the pure branch rows outside it unchanged;
  - a hadronic branch (DD2) next to the patterns, with eta given per
    transition: a Gibbs DD2|2SC window whose P rises, and the same 2SC|CFL
    plateau;
  - the raw table (`construct=False`) is the lowest free energy at each
    density, with the drop in P at the switch left in it;
  - eta given per transition is the same construction as eta given once;
  - malformed calls raise before any solve.

RUNTIME: a few minutes. The branch rows are seconds; each window boundary is
an engine solve over NJL internal solves (~0.1 s each, ~200 per boundary,
seeded from the branch's own rows), and the window sweep about ten more.
"""
import numpy as np
import pytest

from eos.mixed import (
    SpeciesFlags as MixedFlags, branch_point, branch_table, njl_branches,
    njl_phase,
)
from eos.njl import Parameters, SpeciesFlags

#: The eta = 1 window of `rg_njl1` without muons: `test_njl_pattern_pair.py`
#: pins mu_B = 1369.78 MeV, P = 163.179 MeV/fm^3, n_B 0.5828 -> 0.7358.
G_TRANS, P_TRANS = 1369.78, 163.179
N_LO, N_HI = 0.5828, 0.7358

GRID = np.round(np.arange(0.50, 0.851, 0.025), 4)
BETA = "beta_eq_neutrinoless"


@pytest.fixture(scope="module")
def branches():
    return njl_branches(Parameters.named("rg_njl1"), SpeciesFlags(csc=True),
                        backend="fast")


@pytest.fixture(scope="module")
def maxwell(branches):
    return branch_table(branches, BETA, axes={"nB": GRID, "T": [0.0]},
                        eta=1.0)


@pytest.fixture(scope="module")
def raw(branches):
    return branch_table(branches, BETA, axes={"nB": GRID, "T": [0.0]},
                        construct=False)


def _line(table):
    rows, lines = table
    assert len(lines) == 1
    return rows, next(iter(lines.values()))


@pytest.mark.slow
def test_beta_eq_eta1_is_the_maxwell_window(maxwell):
    rows, line = _line(maxwell)
    assert line.deliverable, line.defect
    assert line.sequence == ("2SC", "CFL")
    (t,) = line.transitions
    assert t.labels == ("2SC", "CFL") and t.eta == 1.0
    # the crossing of the P(g) curves IS the Maxwell point in this mode
    assert t.g == pytest.approx(G_TRANS, abs=0.05)
    assert t.P == pytest.approx(P_TRANS, abs=5e-3)
    assert (t.n_lo, t.n_hi) == pytest.approx((N_LO, N_HI), abs=2e-4)
    # ... and the engine's eta = 1 window lands on it exactly
    assert (t.n_onset, t.n_offset) == pytest.approx((t.n_lo, t.n_hi),
                                                    rel=1e-4)
    inside = [r for r in rows if r["branch"] == "2SC+CFL"]
    assert len(inside) == np.count_nonzero((GRID > t.n_onset)
                                           & (GRID < t.n_offset))
    plateau = np.array([r["P"] for r in inside])
    assert np.ptp(plateau) <= 1e-8 * P_TRANS
    assert plateau[0] == pytest.approx(t.P, rel=1e-5)
    chi = [r["chi"] for r in inside]
    assert chi == sorted(chi) and 0.0 < chi[0] and chi[-1] < 1.0


@pytest.mark.slow
def test_the_pure_rows_are_the_branch_rows(maxwell, raw):
    """Outside the window the delivered state is the stable branch AS SOLVED:
    the construction adds a window, it does not move a pure row."""
    rows, line = _line(maxwell)
    (t,) = line.transitions
    raw_rows, _ = _line(raw)
    by_n = {round(r["n_B"], 6): r for r in raw_rows}
    for row in rows:
        if row["branch"] in ("2SC", "CFL"):
            same = by_n[round(row["n_B"], 6)]
            assert row["branch"] == same["branch"]
            assert row["P"] == same["P"] and row["eps"] == same["eps"]


@pytest.mark.slow
def test_the_raw_table_drops_in_P_at_the_switch(raw):
    """construct=False is the lowest free energy at each density, and across
    a first-order switch that makes P FALL -- the defect the construction
    exists to remove (CLAUDE.md section 8)."""
    rows, line = _line(raw)
    assert line.transitions == []
    P = np.array([r["P"] for r in rows])
    assert np.any(np.diff(P) < -1.0), "no drop at the 2SC -> CFL switch"
    assert {r["branch"] for r in rows} == {"2SC", "CFL"}


@pytest.mark.slow
def test_the_raw_table_is_the_models_own(raw):
    """construct=False is what `eos.njl.eos_table` returns over the same
    patterns -- the lowest free energy at each density -- from branch rows
    walked down rather than an enumeration walked up: the same roots, to the
    solver's gate."""
    from eos.njl import eos_table
    rows, _ = _line(raw)
    table = eos_table(Parameters.named("rg_njl1"), BETA,
                      SpeciesFlags(csc=True), {"nB": GRID, "T": [0.0]},
                      patterns=("unpaired", "2SC", "CFL"), backend="fast")
    ref = {round(p.n_B, 6): p for p in table.points[0]}
    for row in rows:
        p = ref[round(row["n_B"], 6)]
        assert row["branch"] == p.pattern_realised
        assert row["P"] == pytest.approx(p.P, rel=1e-8)
        assert row["eps"] == pytest.approx(p.eps, rel=1e-8)


@pytest.mark.slow
def test_a_hybrid_takes_eta_per_transition(branches):
    """DD2 and the three NJL patterns in one call, with a Gibbs construction
    for the hadron-quark transition and a Maxwell one for 2SC -> CFL.

    The hadronic phase is one more branch: the sequence DD2 -> 2SC -> CFL
    comes out of the P(g) envelope, the DD2|2SC window at eta = 0 is a mixed
    phase whose pressure RISES through it (two global charges, B and Q), and
    the 2SC|CFL one at eta = 1 is the plateau the quark-only table has --
    the same window, since it does not know a hadronic phase exists.
    """
    from eos import dd2
    from eos.mixed import dd2_phase
    phases = (dd2_phase(dd2.Parameters.default(), dd2.SpeciesFlags()),
              *branches)
    grid = np.round(np.arange(0.25, 0.801, 0.025), 4)
    rows, lines = branch_table(phases, BETA, axes={"nB": grid, "T": [0.0]},
                               eta={("DD2", "2SC"): 0.0, ("2SC", "CFL"): 1.0})
    line = next(iter(lines.values()))
    assert line.deliverable, line.defect
    assert line.sequence == ("DD2", "2SC", "CFL")
    gibbs, maxwell = line.transitions
    assert gibbs.labels == ("DD2", "2SC") and gibbs.eta == 0.0
    assert maxwell.labels == ("2SC", "CFL") and maxwell.eta == 1.0
    # the Gibbs window opens below the all-local crossing and closes above
    assert gibbs.n_onset < gibbs.n_lo < gibbs.n_hi < gibbs.n_offset
    P = [r["P"] for r in rows if r["branch"] == "DD2+2SC"]
    assert len(P) >= 2 and P == sorted(P) and P[-1] - P[0] > 0.5
    assert (maxwell.n_onset, maxwell.n_offset) == pytest.approx(
        (N_LO, N_HI), abs=2e-4)
    plateau = [r["P"] for r in rows if r["branch"] == "2SC+CFL"]
    assert np.ptp(plateau) <= 1e-8 * P_TRANS


@pytest.mark.slow
def test_eta_per_transition_is_eta_once(branches, maxwell):
    rows_a, lines_a = maxwell
    rows_b, lines_b = branch_table(branches, BETA,
                                   axes={"nB": GRID, "T": [0.0]},
                                   eta={("2SC", "CFL"): 1.0})
    (a,), (b,) = (next(iter(lines_a.values())).transitions,
                  next(iter(lines_b.values())).transitions)
    assert b.eta == 1.0
    assert (b.n_onset, b.n_offset) == pytest.approx((a.n_onset, a.n_offset),
                                                    rel=1e-9)
    assert [r["P"] for r in rows_b] == pytest.approx(
        [r["P"] for r in rows_a], rel=1e-9)


@pytest.mark.slow
def test_a_point_inside_the_window_is_the_table_row(branches, maxwell):
    rows, _ = _line(maxwell)
    row = next(r for r in rows if abs(r["n_B"] - 0.65) < 1e-9)
    point = branch_point(branches, BETA, n_B=0.65, T=0.0, n_B_grid=GRID)
    assert point.ok, point.message
    assert point.point["branch"] == "2SC+CFL"
    assert point.point["P"] == pytest.approx(row["P"], rel=1e-9)


def test_malformed_calls_raise(branches):
    par = Parameters.named("rg_njl1")
    with pytest.raises(ValueError, match="unique"):
        branch_table(branches + branches[:1], BETA,
                     axes={"nB": GRID, "T": [0.0]})
    with pytest.raises(NotImplementedError, match="entropy"):
        branch_table(branches, BETA, axes={"nB": GRID, "SnB": [1.0]})
    with pytest.raises(NotImplementedError, match="PAIR"):
        branch_table(branches, BETA, axes={"nB": GRID, "T": [0.0]},
                     eta={("unpaired", "2SC", "CFL"): 1.0})
    with pytest.raises(ValueError, match="not among the branches"):
        branch_table(branches, BETA, axes={"nB": GRID, "T": [0.0]},
                     eta={("2SC", "dSC"): 1.0})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        branch_table(branches, BETA, axes={"nB": GRID, "T": [0.0]}, eta=1.5)
    with pytest.raises(ValueError, match="needs 'Y_C'"):
        branch_table(branches, "fixed_YC", axes={"nB": GRID, "T": [0.0]})
    with pytest.raises(ValueError, match="ONE pattern"):
        njl_phase(par, SpeciesFlags(csc=True), patterns=("2SC", "CFL"))
    no_rows = njl_phase(par, SpeciesFlags(csc=True), patterns=("2SC",))
    from dataclasses import replace
    with pytest.raises(NotImplementedError, match="branch_rows"):
        branch_table((replace(no_rows, branch_rows=None),), BETA,
                     axes={"nB": GRID, "T": [0.0]})


def test_one_branch_is_its_own_table():
    """With the pairing sector off there is one branch and nothing to
    construct: the table is that branch, every row delivered."""
    plain = njl_branches(Parameters.named("rg_njl1"), SpeciesFlags(),
                         backend="fast")
    rows, lines = branch_table(plain, BETA,
                               axes={"nB": GRID[:4], "T": [0.0]},
                               species=MixedFlags())
    line = next(iter(lines.values()))
    assert line.deliverable, line.defect
    assert line.sequence == ("unpaired",)
    assert len(rows) == 4 and all(r["branch"] == "unpaired" for r in rows)
