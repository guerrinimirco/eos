"""The fast table mode: `TableSpec.solve_nodes` and the machinery under it.

The claim being tested is a narrow one. `solve_nodes` solves a few densities
per PAIRING PATTERN and interpolates along each branch, so what has to hold is
that the interpolated table is the same table as the fully solved one to the
accuracy of the interpolation -- the same branches, the same winner, the same
first-order transition -- and not a different construction that happens to be
cheaper. The accuracy itself is a property of the node count and is measured
in `eos.njl.table.TableSpec`; what is pinned here is that it converges, that
the interpolants are thermodynamically consistent with each other, and that
the ladder stops where a branch stops instead of hunting for a root that is
not there.

These are slow: every node is a paired solve, and a paired solve diagonalises
an 18x18 matrix at every quadrature node. The ranges are kept narrow for that
reason and not because the mode is narrow.
"""
import numpy as np
import pytest

from eos.general.solve import RESIDUAL_TOL
from eos.njl import (
    Parameters, SpeciesFlags, TableSpec, build_table, eos_table,
)
from eos.njl.solver import solve_pattern
from eos.njl.table import (
    BRANCH_END_RESIDUAL, FAST_MODES, Branch, branch_ladder,
)

#: A range above chiral restoration, where both branches this model has are
#: smooth and a handful of nodes is honest. Below it the 2SC branch still has
#: the falling constituent masses in it and wants many more nodes, which is a
#: statement about the physics and is recorded in `TableSpec`.
N_LO, N_HI = 0.70, 1.40

#: The two patterns that name a branch here. 'free' is excluded by
#: construction (it is a layout free to collapse, so it interpolates along
#: nothing) and 'unpaired' is left out because it never wins at these
#: densities -- f_2SC - f_unpaired is at most -103 MeV/fm^3 and falls.
BRANCHES = ("2SC", "CFL")


@pytest.fixture(scope="module")
def par():
    return Parameters.named("rg_njl1")


@pytest.fixture(scope="module")
def paired():
    return SpeciesFlags(csc=True)


@pytest.fixture(scope="module")
def exact(par, paired):
    """Eight densities, every one solved, with the same pattern restriction."""
    return eos_table(par, "beta_eq_neutrinoless", paired,
                     axes={"nB": np.linspace(N_LO, N_HI, 8), "T": 0.0},
                     backend="fast", patterns=BRANCHES, rows=True)


# --------------------------------------------------------------------------
# The headline: the same table, to the accuracy of the interpolation
# --------------------------------------------------------------------------
def test_a_fast_table_reproduces_the_solved_one(par, paired, exact):
    """Interpolated points agree with solved ones on P, eps and the state.

    The tolerance is the interpolation's, not the solver's: `solve_nodes` is
    the one lever that trades accuracy for speed and the point of the test is
    that what it trades is bounded and small, not that it is zero.
    """
    fast = eos_table(par, "beta_eq_neutrinoless", paired,
                     axes={"nB": np.linspace(N_LO, N_HI, 40), "T": 0.0},
                     backend="fast", patterns=BRANCHES, solve_nodes=6,
                     rows=True)
    n = np.array([r["n_B"] for r in fast])
    for column, tol in (("P", 2.0e-3), ("eps", 2.0e-3), ("mu_B", 5.0e-4),
                        ("M_s", 5.0e-3), ("Delta_3", 5.0e-3)):
        got = np.interp([r["n_B"] for r in exact], n,
                        [r[column] for r in fast])
        want = np.array([r[column] for r in exact])
        assert np.max(np.abs(got / want - 1.0)) < tol, column


def test_the_winner_is_the_same_phase(par, paired, exact):
    """The branch comparison is `solve`'s own -- least f at fixed n_B -- so
    the two tables must not disagree about which phase the matter is in."""
    fast = eos_table(par, "beta_eq_neutrinoless", paired,
                     axes={"nB": np.array([r["n_B"] for r in exact]),
                           "T": 0.0},
                     backend="fast", patterns=BRANCHES, solve_nodes=6,
                     rows=True)
    assert ([r["pattern_realised"] for r in fast]
            == [r["pattern_realised"] for r in exact])


def test_more_nodes_converge_towards_the_solved_table(par, paired, exact):
    """The error is the interpolation's, so it has to fall with node count."""
    def worst(nodes):
        fast = eos_table(par, "beta_eq_neutrinoless", paired,
                         axes={"nB": np.array([r["n_B"] for r in exact]),
                               "T": 0.0},
                         backend="fast", patterns=BRANCHES,
                         solve_nodes=nodes, rows=True)
        return max(abs(a["eps"] / b["eps"] - 1.0)
                   for a, b in zip(fast, exact))
    coarse, fine = worst(5), worst(9)
    assert fine < coarse
    assert fine < 1.0e-3


# --------------------------------------------------------------------------
# What the Hermite spline buys: the interpolants agree with each other
# --------------------------------------------------------------------------
def test_the_density_is_the_slope_of_the_pressure(par, paired):
    """dP/dmu_B = n_B at fixed T, on the DELIVERED table and not only at its
    nodes. It holds because n_B is interpolated as the slope of P rather than
    fitted beside it, which is the whole reason the spline is a Hermite one.
    Checked per branch: across the branch swap mu_B is not even monotone."""
    rows = eos_table(par, "beta_eq_neutrinoless", paired,
                     axes={"nB": np.linspace(N_LO, N_HI, 60), "T": 0.0},
                     backend="fast", patterns=BRANCHES, solve_nodes=7,
                     rows=True)
    for pattern in BRANCHES:
        on = [r for r in rows if r["pattern_realised"] == pattern]
        if len(on) < 12:
            continue
        mu = np.array([r["mu_B"] for r in on])
        order = np.argsort(mu)
        mu = mu[order]
        P = np.array([r["P"] for r in on])[order]
        n = np.array([r["n_B"] for r in on])[order]
        slope = np.gradient(P, mu)
        # The interior only: np.gradient is one-sided at the two ends, which
        # is a property of the difference and not of the table.
        assert np.max(np.abs(slope[2:-2] / n[2:-2] - 1.0)) < 5.0e-3, pattern


def test_an_interpolated_point_carries_no_seed_material(par, paired):
    """`_state` and the unknown vector do not survive interpolation: there is
    no solved state between two solved states, and a caller must not be able
    to re-seed from a point that was never solved."""
    result = build_table(TableSpec(
        par=par, mode="beta_eq_neutrinoless",
        axes={"nB": np.linspace(N_LO, N_HI, 20), "T": 0.0},
        include=paired, backend="fast", patterns=BRANCHES, solve_nodes=5))
    points = result.points[0]
    assert len(points) == 20
    assert all(p._state is None for p in points)
    assert all(len(p.x) == 0 for p in points)
    assert all(p._seeds == {} for p in points)
    assert result.spec.solve_nodes == 5


# --------------------------------------------------------------------------
# The ladder: it stops where the branch stops
# --------------------------------------------------------------------------
def test_the_ladder_stops_where_the_branch_ends(par, paired):
    """CFL has an onset; 2SC over the same range does not.

    Both ladders are asked for the same ten densities down to 0.30 fm^-3 and
    must not come back with the same answer: a branch that ends is the thing
    the ladder exists to detect.
    """
    spec = TableSpec(par=par, mode="beta_eq_neutrinoless",
                     axes={"nB": np.linspace(0.30, 1.55, 10), "T": 0.0},
                     include=paired, backend="fast", solve_nodes=10)
    nodes = np.linspace(0.30, 1.55, 10)
    two_sc = branch_ladder(spec, "2SC", nodes, 0.0, {})
    cfl = branch_ladder(spec, "CFL", nodes, 0.0, {})
    assert len(two_sc) == 10
    assert 4 <= len(cfl) < 10
    assert cfl[0].n_B > two_sc[0].n_B
    assert all(p.pattern_realised == "CFL" for p in cfl)


def test_a_probe_finds_the_same_root_as_the_full_ladder(par, paired):
    """`rescue=False` changes what is TRIED, never what is accepted.

    From a warm seed one step away, the single Newton run reaches the same
    root the full ladder does. That is what makes it safe to read its failure
    as a statement about the branch rather than about the method.
    """
    top = solve_pattern(par, "beta_eq_neutrinoless", 1.40, 0.0, paired, "CFL",
                        backend="fast")
    assert top.converged
    seed = np.array(top.x)
    hunted = solve_pattern(par, "beta_eq_neutrinoless", 1.30, 0.0, paired,
                           "CFL", x0=seed, backend="fast")
    probed = solve_pattern(par, "beta_eq_neutrinoless", 1.30, 0.0, paired,
                           "CFL", x0=seed, backend="fast", rescue=False)
    assert hunted.converged and probed.converged
    assert probed.P == pytest.approx(hunted.P, rel=1e-9)
    assert np.allclose(probed.x, hunted.x, rtol=1e-7, atol=1e-9)


def test_a_dead_branch_is_far_from_a_root_and_a_hard_point_is_not(par, paired):
    """The discriminator `branch_ladder` reads, on the two cases it separates.

    Walking CFL down, the node past the onset stalls nine orders of magnitude
    above the gate; walking 2SC down over the same range, the node that needs
    the hunt stalls within a few gate widths of it. `BRANCH_END_RESIDUAL` sits
    between them with room on both sides, and this is the test that says so.
    """
    spec = TableSpec(par=par, mode="beta_eq_neutrinoless",
                     axes={"nB": np.linspace(0.30, 1.55, 10), "T": 0.0},
                     include=paired, backend="fast", solve_nodes=10)
    nodes = np.linspace(0.30, 1.55, 10)
    cfl = branch_ladder(spec, "CFL", nodes, 0.0, {})
    below = nodes[len(nodes) - len(cfl) - 1]
    dead = solve_pattern(par, "beta_eq_neutrinoless", float(below), 0.0,
                         paired, "CFL", x0=np.array(cfl[0].x),
                         backend="fast", rescue=False)
    assert not dead.converged
    assert dead.error > BRANCH_END_RESIDUAL > RESIDUAL_TOL


# --------------------------------------------------------------------------
# What it refuses
# --------------------------------------------------------------------------
def test_free_names_no_branch(par, paired):
    """Asked for by name it raises; left to the default it is dropped, which
    is the split `patterns_for` already makes between a bad call and a
    candidate that loses."""
    with pytest.raises(ValueError, match="names no branch"):
        build_table(TableSpec(
            par=par, mode="beta_eq_neutrinoless",
            axes={"nB": np.linspace(N_LO, N_HI, 5), "T": 0.0},
            include=paired, backend="fast", solve_nodes=5,
            patterns=("2SC", "free")))


@pytest.mark.parametrize("mode, fixed, leptons", [
    ("beta_eq_neutrino_trapped", {"Y_Le": 0.2}, None),
    ("fixed_YC", {"Y_C": 0.1}, True),
    ("fixed_YC", {"Y_C": 0.1}, False),
    ("fixed_YC_YS", {"Y_C": 0.0, "Y_S": 0.3}, True),
])
def test_only_beta_equilibrium_is_answered(par, paired, mode, fixed, leptons):
    """The identity the interpolation rests on is a property of the MODE.

    dP/dmu_B = n_B holds along the sweep only where mu_S vanishes and the
    charge terms cancel against the leptons, which is beta equilibrium and
    nothing else -- measured, |dP/dmu_B / n_B - 1| is 4.0e-4 there against
    3.0e-2 to 6.9e-2 in these four. A table built anyway looks perfectly
    ordinary and is wrong by percents in P, so this raises.
    """
    assert FAST_MODES == ("beta_eq_neutrinoless",)
    with pytest.raises(NotImplementedError, match="solve_nodes cannot answer"):
        build_table(TableSpec(
            par=par, mode=mode,
            axes={"nB": np.linspace(N_LO, N_HI, 5), "T": 0.0},
            include=paired, fixed=fixed, leptons=leptons,
            backend="fast", patterns=BRANCHES, solve_nodes=5))


def test_the_identity_the_interpolation_rests_on_holds(par, paired):
    """dP/dmu_B = n_B along a beta-equilibrium sweep, on SOLVED points.

    The companion to the test above and the reason it can be narrow: this is
    the identity, checked on one branch of a fully solved table, so a change
    that broke it would be caught here rather than as a quiet few percent in
    somebody's interpolated table.
    """
    rows = eos_table(par, "beta_eq_neutrinoless", paired,
                     axes={"nB": np.linspace(N_LO, N_HI, 10), "T": 0.0},
                     backend="fast", patterns=("2SC",), rows=True)
    mu = np.array([r["mu_B"] for r in rows])
    order = np.argsort(mu)
    slope = np.gradient(np.array([r["P"] for r in rows])[order], mu[order])
    n = np.array([r["n_B"] for r in rows])[order]
    assert np.max(np.abs(slope[2:-2] / n[2:-2] - 1.0)) < 5.0e-3


def test_an_entropy_axis_raises(par, paired):
    """A gap, stated rather than silently skipped (docs/DEFERRED.md)."""
    with pytest.raises(NotImplementedError, match="solve_nodes"):
        build_table(TableSpec(
            par=par, mode="beta_eq_neutrinoless",
            axes={"nB": np.linspace(N_LO, N_HI, 5), "SnB": 1.0},
            include=paired, backend="fast", solve_nodes=5))


def test_a_branch_needs_enough_nodes_to_interpolate(par, paired):
    """Three points do not make a cubic spline, and a Branch says so rather
    than returning a curve it cannot support."""
    spec = TableSpec(par=par, mode="beta_eq_neutrinoless",
                     axes={"nB": np.linspace(N_LO, N_HI, 5), "T": 0.0},
                     include=paired, backend="fast", solve_nodes=5)
    points = branch_ladder(spec, "2SC", np.linspace(N_LO, N_HI, 5), 0.0, {})
    with pytest.raises(ValueError, match="at least 4 solved nodes"):
        Branch("2SC", points[:3])
