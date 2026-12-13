"""The eta = 1 equation of state from lines solved elsewhere:
`eos.mixed.maxwell_envelope`.

What it pins:

  - two analytic branches with a known Maxwell point: P = K n^2 (and the
    same with a bag constant B) gives mu_B = m + 2 K n and P(mu_B) quadratic,
    which the Hermite curves reproduce exactly, so the crossing, its two
    densities and the plateau come out to round-off;
  - two stable stretches of ONE line (a loop) cross the same way, with the
    plateau labelled by the line twice;
  - a line open below (its first row at the bottom of `n_range`) that
    already wins there: the densities below are trimmed, not guessed, its
    tangent proves the win (`wins_below`), and without the range the same
    line is a junction the line is flagged for;
  - `below='tangent'` takes an open line to lose under its first row where
    'decided' leaves the other line undecided, with the same plateau;
  - on the pairing patterns of `rg_njl1` the crossing is the one
    `branch_table` locates from the same rows, and the engine's eta = 1
    window lands on it;
  - malformed calls raise.

RUNTIME: the analytic cases are instant; the `rg_njl1` comparison builds the
`branch_table` windows (a few minutes) and is marked slow.
"""
import numpy as np
import pytest

from eos.mixed import beta_eq_neutrinoless, branch_table, maxwell_envelope
from eos.mixed import njl_branches
from eos.njl import Parameters, SpeciesFlags

M, K_A, K_B, BAG = 939.0, 200.0, 100.0, 50.0      # MeV, MeV fm^3, MeV/fm^3
#: The Maxwell point of P_A = K_A n^2 and P_B = K_B n^2 - BAG:
#: (mu - m)^2/4 (1/K_B - 1/K_A) = BAG, so mu - m = 200 MeV, P = 50 MeV/fm^3,
#: and the densities either side are (mu - m)/(2 K) = 0.5 and 1.0 fm^-3.
MU_T, P_T, N_LO, N_HI = M + 200.0, 50.0, 0.5, 1.0


def polytrope(n, K, bag=0.0):
    """(n_B, P, eps) of P = K n^2 - bag, eps = m n + K n^2 + bag."""
    n = np.asarray(n, dtype=float)
    return n, K * n ** 2 - bag, M * n + K * n ** 2 + bag


def test_two_branches_cross_at_the_maxwell_point():
    """A on 0.1-0.75 and B on 0.2-1.5 fm^-3: both start at mu_B = m + 40 MeV
    and end at m + 300, so the envelope decides every row of both."""
    n_a, n_b = np.linspace(0.1, 0.75, 27), np.linspace(0.2, 1.5, 53)
    rows, line = maxwell_envelope({"A": polytrope(n_a, K_A),
                                   "B": polytrope(n_b, K_B, BAG)})
    assert line.deliverable, line.defect
    assert line.sequence == ("A", "B") and line.trimmed == ()
    assert line.wins_below == ()
    (t,) = line.transitions
    assert t.labels == ("A", "B") and t.eta == 1.0
    assert t.g == pytest.approx(MU_T, rel=1e-13)
    assert t.P == pytest.approx(P_T, rel=1e-12)
    assert (t.n_lo, t.n_hi) == pytest.approx((N_LO, N_HI), rel=1e-12)
    assert (t.n_onset, t.n_offset) == (t.n_lo, t.n_hi)
    plateau = [r for r in rows if r["branch"] == "A+B"]
    assert [r["chi"] for r in plateau] == [0.0, 1.0]
    assert [r["P"] for r in plateau] == pytest.approx([P_T, P_T], rel=1e-12)
    # each pure row is the branch's own, on its own side of the plateau; the
    # grid has rows AT 0.5 and 1.0, which are the plateau's edges, kept once
    for r in rows:
        if r["branch"] == "A":
            assert r["n_B"] < N_LO * (1 - 1e-12)
        elif r["branch"] == "B":
            assert r["n_B"] > N_HI * (1 + 1e-12)
    assert len({round(r["n_B"], 12) for r in rows}) == len(rows)
    assert rows[0]["n_B"] == n_a[0] and rows[-1]["n_B"] == n_b[-1]


def test_a_loop_inside_one_line_is_a_plateau_of_its_own():
    """A on n <= 0.7 then B on n >= 0.8 as ONE line: mu_B falls between the
    two (0.7 -> 0.8 is m + 280 -> m + 160 MeV), so the line has two stable
    stretches, and they cross at the same Maxwell point."""
    a = polytrope(np.linspace(0.1, 0.7, 25), K_A)
    b = polytrope(np.linspace(0.8, 1.5, 29), K_B, BAG)
    one = tuple(np.concatenate([x, y]) for x, y in zip(a, b))
    rows, line = maxwell_envelope({"X": one})
    assert line.deliverable, line.defect
    (t,) = line.transitions
    assert t.labels == ("X", "X")
    assert (t.g, t.P) == pytest.approx((MU_T, P_T), rel=1e-12)
    assert (t.n_lo, t.n_hi) == pytest.approx((N_LO, N_HI), rel=1e-12)
    assert [r["n_B"] for r in rows if r["branch"] == "X+X"] == pytest.approx(
        [N_LO, N_HI], rel=1e-12)


def test_a_line_open_below_that_already_wins_is_not_extrapolated():
    """B with a small bag (5 MeV/fm^3) already beats A at its first row
    (n = 0.5, P = 20 against A's 12.5 at mu_B = m + 100 MeV). Opened below by
    `n_range`, it might win anywhere under that mu_B, so A's rows there
    (n < 0.25) are trimmed, and its tangent proves it does (`wins_below`);
    what is delivered is decided, so the line stands. Given as starting
    there because the branch does, it is a junction with a jump in P, and the
    line says so."""
    a = polytrope(np.linspace(0.06, 1.5, 49), K_A)     # no row at 0.5
    b = polytrope(np.linspace(0.5, 1.5, 41), K_B, 5.0)
    rows, line = maxwell_envelope({"A": a, "B": b}, n_range=(0.5, 1.5))
    assert line.sequence == ("B",)
    assert rows[0]["branch"] == "B" and rows[0]["n_B"] == pytest.approx(0.5)
    below = [n for n in line.trimmed if n < 0.5]
    assert below == pytest.approx(list(a[0][a[0] < 0.25]))
    assert line.wins_below == ("B",) and line.deliverable, line.defect
    rows, line = maxwell_envelope({"A": a, "B": b})
    assert not line.deliverable and line.wins_below == ()
    assert "'B' begins" in line.defect


def test_below_tangent_takes_an_open_line_to_lose_under_its_first_row():
    """B with a 15 MeV/fm^3 bag loses at its first row (P = 10 against A's
    12.5 at mu_B = m + 100 MeV), and its tangent there never reaches A below
    it, but its upper bound P <= 10 leaves A undecided wherever A's P is
    below 10 (n_B < 0.224). 'decided' trims those rows; 'tangent' delivers
    them. Both find the same A -> B plateau, at mu_B - m = sqrt(12000) MeV."""
    a = polytrope(np.linspace(0.06, 1.5, 49), K_A)
    b = polytrope(np.linspace(0.5, 1.5, 41), K_B, 15.0)
    x = np.sqrt(12000.0)
    for below, first in (("decided", 0.224), ("tangent", 0.06)):
        rows, line = maxwell_envelope({"A": a, "B": b}, n_range=(0.5, 1.5),
                                      below=below)
        assert line.deliverable and line.wins_below == (), below
        assert rows[0]["branch"] == "A"
        assert rows[0]["n_B"] == pytest.approx(first, abs=0.03), below
        (t,) = line.transitions
        assert t.g == pytest.approx(M + x, rel=1e-12)
        assert (t.n_lo, t.n_hi) == pytest.approx((x / (2 * K_A), x / (2 * K_B)),
                                                 rel=1e-12)


def test_malformed_calls_raise():
    n = np.linspace(0.1, 1.0, 10)
    with pytest.raises(ValueError, match="at least one line"):
        maxwell_envelope({})
    with pytest.raises(ValueError, match="not ascending"):
        maxwell_envelope({"A": polytrope(n[::-1], K_A)})
    with pytest.raises(ValueError, match="1-D arrays of one length"):
        maxwell_envelope({"A": (n, n[:-1], n)})
    with pytest.raises(ValueError, match="below must be"):
        maxwell_envelope({"A": polytrope(n, K_A)}, below="assume")


@pytest.mark.slow
def test_the_njl_patterns_cross_where_branch_table_builds_its_window():
    """The 2SC -> CFL transition of `rg_njl1` (`test_branch_table.py`):
    the same branch rows give the same crossing, and the engine's eta = 1
    window -- a full mixed-phase solve -- is the Maxwell plateau."""
    grid = np.round(np.arange(0.50, 0.851, 0.025), 4)
    phases = njl_branches(Parameters.named("rg_njl1"), SpeciesFlags(csc=True),
                          backend="fast")
    lines = {}
    for phase in phases:
        rows = phase.branch_rows(beta_eq_neutrinoless(), grid, 0.0)
        if rows:
            lines[phase.name] = tuple(np.array([r[k] for r in rows])
                                      for k in ("n_B", "P", "eps"))
    rows, line = maxwell_envelope(lines, n_range=(grid[0], grid[-1]))
    assert line.deliverable, line.defect
    assert line.sequence == ("2SC", "CFL")
    (t,) = line.transitions

    _, built = branch_table(phases, "beta_eq_neutrinoless",
                            axes={"nB": grid, "T": [0.0]}, eta=1.0)
    (ref,) = next(iter(built.values())).transitions
    assert (t.g, t.P, t.n_lo, t.n_hi) == pytest.approx(
        (ref.g, ref.P, ref.n_lo, ref.n_hi), rel=1e-12)
    assert (t.n_lo, t.n_hi) == pytest.approx((ref.n_onset, ref.n_offset),
                                             rel=1e-4)
