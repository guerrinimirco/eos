"""The colour-superconducting sector as the model uses it: which pattern is
chosen, what it does to the state, and that it switches itself off.

The machinery is `eos.general.pairing` and is tested in
`test/general/test_pairing.py`; what is tested here is the MODEL's use of it --
the enumeration, colour neutrality, and the anchor point of section 6 of
docs/njl_csc_implementation.md.

These are the slow tests in the suite: a paired solve diagonalises an 18x18
matrix at every quadrature node, and each point enumerates several candidates.
"""
from dataclasses import replace

import numpy as np
import pytest

from eos.general.solve import RESIDUAL_TOL
from eos.njl import Parameters, SpeciesFlags, solve, thermo_from_mu


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def paired():
    return SpeciesFlags(csc=True)


@pytest.fixture(scope="module")
def plain():
    return SpeciesFlags(csc=False)


# --------------------------------------------------------------------------
# The anchor of section 6
# --------------------------------------------------------------------------
def test_unpaired_anchor_point(par, plain):
    """mu_B = 1500 MeV, T = 0: M = (9.84, 8.55, 265.59), mu_C = -34.20,
    n_B = 1.4319 fm^-3, P = 302.12 MeV/fm^3."""
    p = solve(par, "beta_eq_neutrinoless", 1.4319, 0.0, plain)
    assert p.converged
    assert p.mu_B == pytest.approx(1500.0, abs=0.5)
    assert p.M[0] == pytest.approx(9.84, abs=0.01)
    assert p.M[1] == pytest.approx(8.55, abs=0.01)
    assert p.M[2] == pytest.approx(265.59, abs=0.01)
    assert p.mu_C == pytest.approx(-34.20, abs=0.01)
    assert p.P == pytest.approx(302.12, abs=0.05)


def test_2sc_anchor_point(par, paired):
    """The same potential in 2SC: Delta_3 = 95.50, mu_8 = -2.46 MeV,
    n_B = 1.4887 fm^-3, P = 324.75 MeV/fm^3, and the pressure rises.

    M_u and M_d are NOT asserted. The specification reports (11.96, 7.65) and
    this implementation gives (9.73, 8.90); the difference is the sign of the
    hole amplitudes in the PAIRED scalar density, and n_B = dP/dmu_B decides
    it -- see `test_paired_scalar_density_is_thermodynamically_consistent`.
    Near chiral restoration M - m is the small difference of two large
    numbers, so a percent-level change in a scalar density moves the light
    masses by twenty percent and moves nothing else measurably.
    """
    # A SHARP-CUTOFF golden value (CLAUDE.md section 12), so it is asserted at
    # lambda = 1 and stays asserted there. The model's default is now
    # RG-consistent, under which this same point pairs far more strongly --
    # that is the physics the scheme was changed for, not a drift in this
    # anchor, and `test_rg_consistency_is_lambda_independent` is its check.
    p = solve(replace(par, lambda_UV=1.0), "beta_eq_neutrinoless", 1.4887,
              0.0, paired, patterns=("2SC",))
    assert p.converged and p.error <= RESIDUAL_TOL
    assert p.pattern == "2SC"
    assert p.mu_B == pytest.approx(1500.0, abs=0.5)
    assert p.Delta[0] == 0.0 and p.Delta[1] == 0.0
    assert p.Delta[2] == pytest.approx(95.50, abs=0.05)
    assert p.mu_3 == pytest.approx(0.0, abs=1e-6)      # r <-> g symmetry
    assert p.mu_8 == pytest.approx(-2.46, abs=0.02)
    assert p.M[2] == pytest.approx(243.13, abs=0.05)
    assert p.mu_C == pytest.approx(-62.27, abs=0.1)
    assert p.P == pytest.approx(324.75, abs=0.1)


def test_counterterm_pairs_are_the_gap_matrix_own_pairs():
    """`PAIRS` against the gap matrix the code actually builds.

    The counterterm sums over the six Cooper pairs and takes each one's mean
    potential, so a wrong entry silently attributes a divergence to the wrong
    modes -- and the constant is a transcription of Table I of Ruester et al.,
    which is exactly the kind of thing a refactor of the mode indexing would
    leave behind. Read the pairs off `gap_matrix` instead of trusting it.
    """
    from eos.general.pairing import gap_matrix
    from eos.njl.thermodynamics import PAIRS

    for eta in range(3):
        Delta = np.zeros(3)
        Delta[eta] = 1.0
        G = np.asarray(gap_matrix(Delta))
        coupled = {(min(i, j), max(i, j))
                   for i in range(9) for j in range(9)
                   if abs(G[i, j]) > 1e-12}
        declared = {(min(i, j), max(i, j)) for e, i, j in PAIRS if e == eta}
        assert coupled == declared


def test_rg_consistency_is_lambda_independent(par):
    """The counterterm's own acceptance test, and the definition of the scheme.

    RG consistency IS Lambda d(Gamma)/d(Lambda) -> 0, so a wrong counterterm
    does not need to be recognised as wrong -- it shows up as an answer that
    still moves when Lambda_UV does. Doubling lambda from 10 to 20 must leave
    Omega and the gaps alone; measured drift is 1.4e-3 (2SC) and 1.9e-3 (CFL),
    the O(1/p^3) remainder the asymptotic expansion of the divergence drops.
    """
    strong = replace(par, eta_D=1.0)
    for pattern in ("2SC", "CFL"):
        ten, ok10, _ = thermo_from_mu(replace(strong, lambda_UV=10.0), 1400.0,
                                      pattern=pattern)
        twenty, ok20, _ = thermo_from_mu(replace(strong, lambda_UV=20.0),
                                         1400.0, pattern=pattern)
        assert ok10 and ok20
        assert twenty.Omega == pytest.approx(ten.Omega, rel=5e-3)
        assert np.max(np.abs(twenty.Delta)) == pytest.approx(
            np.max(np.abs(ten.Delta)), rel=5e-3)


def test_the_gap_no_longer_collapses_above_the_cutoff(par):
    """The artifact the scheme exists to remove.

    Under a sharp cutoff the 2SC gap peaks near mu* = 0.83 Lambda and is gone
    by mu* = 1.13 Lambda -- the loop contributions are cut off entirely and the
    model silently returns a free gas, at densities well inside a neutron-star
    core. RG-consistently the gap rises monotonically instead. Values at
    eta_D = 1: 149.5 -> 0.0 against 214.5 -> 306.9 MeV.
    """
    strong = replace(par, eta_D=1.0)
    below, ok_b, _ = thermo_from_mu(replace(strong, lambda_UV=1.0), 1500.0,
                                    pattern="2SC")
    above, ok_a, _ = thermo_from_mu(replace(strong, lambda_UV=1.0), 2400.0,
                                    pattern="2SC")
    assert ok_b and ok_a
    assert below.Delta[2] > 100.0
    assert above.Delta[2] == pytest.approx(0.0, abs=1e-6)   # the artifact

    rg_below, ok_b, _ = thermo_from_mu(replace(strong, lambda_UV=10.0), 1500.0,
                                       pattern="2SC")
    rg_above, ok_a, _ = thermo_from_mu(replace(strong, lambda_UV=10.0), 2400.0,
                                       pattern="2SC")
    assert ok_b and ok_a
    assert rg_above.Delta[2] > rg_below.Delta[2] > 100.0


def test_pairing_lowers_the_free_energy(par, paired, plain):
    """The point of the enumeration: 2SC beats the unpaired phase."""
    n_B = 1.4887
    unpaired = solve(par, "beta_eq_neutrinoless", n_B, 0.0, plain)
    two_sc = solve(par, "beta_eq_neutrinoless", n_B, 0.0, paired,
                   patterns=("2SC",))
    assert two_sc.f < unpaired.f


def test_paired_scalar_density_is_thermodynamically_consistent(par, paired):
    """n_B = dP/dmu_B along the paired neutral solution.

    The identity that decides the sign of the hole amplitudes in the paired
    scalar density: it holds to the finite-difference floor as implemented and
    fails by 2.6e-4 with the other sign, which is what the specification's
    reported light masses correspond to.
    """
    n_B, dn = 1.4887, 0.015
    points = [solve(par, "beta_eq_neutrinoless", n, 0.0, paired,
                    patterns=("2SC",)) for n in (n_B - dn, n_B, n_B + dn)]
    assert all(p.converged for p in points)
    slope = ((points[2].P - points[0].P)
             / (points[2].mu_B - points[0].mu_B))
    assert slope == pytest.approx(points[1].n_B, rel=1e-5)


# --------------------------------------------------------------------------
# Structure of the paired solve
# --------------------------------------------------------------------------
def test_colour_neutrality_is_solved_in_a_paired_phase(par, paired):
    p = solve(par, "beta_eq_neutrinoless", 1.4887, 0.0, paired,
              patterns=("2SC",))
    scale = abs(p._state.n_q)
    assert abs(p._state.n_3) / scale < 1e-10
    assert abs(p._state.n_8) / scale < 1e-10
    assert p.mu_8 != 0.0


def test_colour_potentials_are_pinned_in_an_unpaired_phase(par, paired):
    """n_8 vanishes identically at mu_8 = 0, so it is not an unknown there."""
    p = solve(par, "beta_eq_neutrinoless", 1.0, 0.0, paired,
              patterns=("unpaired",))
    assert p.mu_3 == 0.0 and p.mu_8 == 0.0
    assert p._state.n_3 == pytest.approx(0.0, abs=1e-6)
    assert p._state.n_8 == pytest.approx(0.0, abs=1e-6)


def test_the_csc_flag_off_reproduces_the_unpaired_state_exactly(par, paired,
                                                                plain):
    """Off is off: the paired code path at Delta = 0 gives the same numbers."""
    a = solve(par, "beta_eq_neutrinoless", 1.0, 0.0, plain)
    b = solve(par, "beta_eq_neutrinoless", 1.0, 0.0, paired,
              patterns=("unpaired",))
    assert a.P == pytest.approx(b.P, rel=1e-14)
    assert a.eps == pytest.approx(b.eps, rel=1e-14)
    assert b.Delta == (0.0, 0.0, 0.0)


def test_a_pattern_needs_the_csc_flag(par, plain):
    with pytest.raises(ValueError, match="csc=True"):
        solve(par, "beta_eq_neutrinoless", 1.0, 0.0, plain, patterns=("2SC",))


def test_every_point_reports_its_pattern_and_gaps(par, paired):
    p = solve(par, "beta_eq_neutrinoless", 1.4887, 0.0, paired,
              patterns=("2SC",))
    assert p.pattern == "2SC"
    assert len(p.Delta) == 3
    assert isinstance(p.gapless, bool)


def test_paired_state_satisfies_euler_at_finite_temperature(par, paired):
    """The entropy correction is in the assembly: without s_pair this fails
    only at T > 0, which is how it hid during development."""
    p = solve(par, "beta_eq_neutrinoless", 1.4, 20.0, paired,
              patterns=("2SC",))
    assert p.converged and p.error <= RESIDUAL_TOL
    assert p.Delta[2] > 0.0
    assert abs(p._state.euler_residual()) < 1e-10


def test_the_enumeration_picks_the_lowest_free_energy(par, paired):
    """CFL wins at eta_D = 0.75 once it converges, and `solve` finds it.

    The assertion is on the STATE, not on the label. 'CFL' and 'free' declare
    the same mask (True, True, True) and differ only in seeding, so both
    seeds can converge on this root and which name is reported is decided by
    a `<` on two Omegas that agree to the last bit -- the coin-flip
    `eos.general.pairing` documents as "the order only decides which of two
    exactly degenerate answers is reported". Asserting the label pinned that
    coin-flip, and it duly flipped when an unrelated default changed the
    arithmetic in the sixteenth digit. The gap magnitudes are what carries
    the physics: Omega depends on Delta through |Delta|^2, so the sign of a
    component is a phase convention and is not asserted either.
    """
    chosen = solve(par, "beta_eq_neutrinoless", 1.2, 0.0, paired)
    candidates = {name: solve(par, "beta_eq_neutrinoless", 1.2, 0.0, paired,
                              patterns=(name,))
                  for name in ("unpaired", "2SC", "CFL")}
    converged = [p for p in candidates.values() if p.converged]
    assert chosen.f == pytest.approx(min(p.f for p in converged),
                                           rel=1e-9)
    assert chosen.pattern in ("CFL", "free")
    assert np.abs(chosen.Delta) == pytest.approx(
        np.abs(candidates["CFL"].Delta), rel=1e-9)


# --------------------------------------------------------------------------
# The surface the mixed engine consumes
# --------------------------------------------------------------------------
def test_thermo_from_mu_closes_colour_neutrality_internally(par):
    """The mixed engine hands over three potentials and never learns about
    mu_3 or mu_8."""
    st, ok, err = thermo_from_mu(par, 1500.0, -62.27, 0.0, 0.0,
                                 pattern="2SC")
    assert ok and err <= RESIDUAL_TOL
    assert abs(st.n_3) / abs(st.n_q) < 1e-10
    assert abs(st.n_8) / abs(st.n_q) < 1e-10
    assert st.Delta[2] > 0.0


def test_the_phase_adapter_reports_a_consistent_block(par, plain):
    from eos.mixed import njl_phase
    phase = njl_phase(par, plain)
    assert phase.potential_kind == "physical"
    assert phase.seed_cacheable is False
    block = phase.thermo(1500.0, -34.20, 0.0, 0.0)
    assert block.n_B == pytest.approx(1.4319, abs=1e-3)
    assert block.P == pytest.approx(302.12, abs=0.05)
    assert abs(block.euler_residual()) < 1e-10
    assert set(block.densities) == {"u", "d", "s"}
    assert "Delta_3" in block.fields and "mu_8" in block.fields


def test_the_adapter_is_one_pattern(par, paired):
    """A phase is ONE pattern: a branch, named after it, with no seed.

    Held to one pattern nothing is compared against it, so where its solve
    starts IS which root is reported, so the rule is: no seed,
    and `seed_cacheable` False. Asking it to choose between several raises:
    that choice is `eos.mixed.branches.branch_table`'s, over the branches
    `njl_branches` builds.
    """
    from eos.mixed import njl_branches, njl_phase
    branch = njl_phase(par, paired, patterns=("2SC",))
    assert branch.name == "2SC"
    assert branch.seed is None
    assert branch.seed_cacheable is False
    assert branch.branch_rows is not None

    with pytest.raises(ValueError, match="ONE pattern"):
        njl_phase(par, paired, patterns=("unpaired", "2SC", "CFL"))
    with pytest.raises(ValueError, match="name the ONE pattern"):
        njl_phase(par, paired)
    assert [p.name for p in njl_branches(par, paired)] == [
        "unpaired", "2SC", "CFL"]


# --------------------------------------------------------------------------
# The restriction, through the table path
# --------------------------------------------------------------------------
def test_table_restriction_matches_the_point_solve(par, paired):
    """eos_table(patterns=...) is the same restriction eos_point makes.

    The restricted set ('unpaired', '2SC', 'CFL') is the documented fast one:
    it drops only the asymmetric 'free' seed, whose job is to let a CFL-layout
    solve fall to a state that is not CFL. Where no such state exists it burns
    its whole retry ladder discovering so, which is why a caller may declare
    it away -- and the declaration must give the same numbers as making it
    point by point.
    """
    from eos.njl import eos_table
    from eos.njl.table import rows_from_result

    restricted = ("unpaired", "2SC", "CFL")
    grid = np.array([1.35, 1.45])
    table = eos_table(par, "beta_eq_neutrinoless", paired,
                      {"nB": grid, "T": np.array([0.0])},
                      patterns=restricted)
    rows = rows_from_result(table)
    assert len(rows) == len(grid)
    for row, n_B in zip(rows, grid):
        point = solve(par, "beta_eq_neutrinoless", float(n_B), 0.0, paired,
                      patterns=restricted)
        assert point.converged
        assert row["pattern"] == point.pattern
        assert row["P"] == pytest.approx(point.P, rel=1e-9)


def test_table_restriction_is_validated_at_construction(par, plain):
    """A malformed restriction raises when the table is REQUESTED: inside the
    sweep, skip_errors would swallow the per-point error and hand back an
    empty table with no explanation."""
    from eos.njl import eos_table

    with pytest.raises(ValueError):
        eos_table(par, "beta_eq_neutrinoless", plain,
                  {"nB": np.array([1.4]), "T": np.array([0.0])},
                  patterns=("2SC",))          # needs csc=True
    with pytest.raises(ValueError):
        eos_table(par, "beta_eq_neutrinoless", SpeciesFlags(csc=True),
                  {"nB": np.array([1.4]), "T": np.array([0.0])},
                  patterns=("CLF",))          # a typo, not a candidate


# =============================================================================
# THE PATTERN A POINT IS IN, AGAINST THE PATTERN IT WAS ASKED FOR
# =============================================================================
def test_realised_pattern_reads_the_gaps():
    """The map from solved gaps to a pattern name, including the one no seed
    aims at.

    Delta_1 pairs d-s, Delta_2 pairs u-s, Delta_3 pairs u-d, so a vector with
    only Delta_3 nonzero is 2SC however it was reached. 'sSC' is the state a
    free seed can land on that `PATTERNS` does not offer as a request.
    """
    from eos.general.pairing import realised_pattern

    assert realised_pattern((0.0, 0.0, 0.0)) == "unpaired"
    assert realised_pattern((0.0, 0.0, 260.0)) == "2SC"
    assert realised_pattern((-0.0, 0.0, 235.4)) == "2SC"
    assert realised_pattern((163.0, 163.0, 182.0)) == "CFL"
    assert realised_pattern((0.0, 47.2, 121.9)) == "uSC"
    assert realised_pattern((47.2, 0.0, 121.9)) == "dSC"
    assert realised_pattern((50.0, 50.0, 0.0)) == "sSC"
    # Round-off is not a condensate: gaps this small are the unpaired state.
    assert realised_pattern((1e-14, 1e-14, 1e-13)) == "unpaired"


def test_a_cfl_request_that_lands_on_2sc_says_so():
    """A pattern RESTRICTION is not a guarantee, and the point must admit it.

    Delta_1 = Delta_2 = 0 is a valid root of the CFL layout and it is the 2SC
    state, so a warm-started sweep asked for 'CFL' from below the CFL onset
    converges there at its first density and carries that root upward. Every
    point of such a sweep used to come back labelled 'CFL' with
    Delta = (0, 0, ~260) and nothing on the result contradicted it.

    `pattern` still names the LAYOUT, because that is what `warm_start` and
    `seed_from` unpack the vector by; `pattern_realised` names the state.
    """
    import numpy as np
    from eos.general.pairing import realised_pattern
    from eos.njl import Parameters, SpeciesFlags, eos_table

    par = Parameters.named("rg_njl1")
    table = eos_table(par, "beta_eq_neutrinoless", SpeciesFlags(csc=True),
                      {"nB": np.linspace(0.30, 0.50, 5), "T": [0.0]},
                      patterns=("CFL",), backend="fast")
    points = [p for line in table.points for p in line if p.converged]
    assert points, "the CFL-restricted sweep solved nothing"

    for point in points:
        # the layout is what was asked for ...
        assert point.pattern == "CFL"
        # ... and the state is whatever the gaps say, on every point
        assert point.pattern_realised == realised_pattern(point.Delta)

    # Below the CFL onset this sweep is 2SC, and that is now visible.
    two_sc = [p for p in points if p.pattern_realised == "2SC"]
    assert two_sc, ("this sweep is entirely below the CFL onset and every "
                    "point should have realised 2SC")
    for point in two_sc:
        assert abs(point.Delta[0]) < 1.0 and abs(point.Delta[1]) < 1.0
        assert abs(point.Delta[2]) > 1.0


def realised_gaps(Delta):
    from eos.general.pairing import realised_pattern
    return realised_pattern(Delta)


def test_the_api_message_names_the_state_it_reached():
    """`eos_point`'s message says both names when they differ.

    The 'free' layout is the case that always differs when it succeeds: it
    makes all three gaps free, exactly as CFL does, and differs only in being
    seeded asymmetrically -- so where no asymmetric state exists it lands on
    CFL and the two names must both appear.
    """
    from eos.njl import Parameters, SpeciesFlags, eos_point

    result = eos_point(Parameters.default(), "beta_eq_neutrinoless",
                       SpeciesFlags(csc=True), n_B=1.2, T=0.0,
                       patterns=("free",), backend="fast")
    assert result.ok, result.message
    point = result.point
    assert point.pattern == "free"
    assert point.pattern_realised == "CFL"
    assert "free" in result.message and "realised 'CFL'" in result.message


def test_pairing_node_count_is_reachable_and_default_preserving():
    """`pair_nodes_per_panel` reaches the pairing quadrature from `eos_point`.

    The node count is the third speed lever after the compiled backend and the
    pattern restriction, and the only one that moves numbers: the
    diagonalisation count is linear in it. Two claims are checked -- passing
    the shipped rule explicitly reproduces the default BIT FOR BIT, so the
    argument reaches the quadrature and nothing else, and halving it costs
    what the docstrings say it costs.

    Measured on a 9-point csc=True table over n_B = 1.0 to 1.4 fm^-3 at T = 0,
    backend='fast' with patterns=('unpaired', '2SC', 'CFL'): 11.5 s at the
    shipped 24 nodes, 6.2 s at 16, 3.6 s at 12. What it buys is bounded by
    accuracy rather than by speed: P moves by 1e-9 relative at 16 nodes, which
    is the trade the argument exists to let a caller make deliberately. (This
    point used to miss the convergence gate at 16 nodes as well; that was
    MINPACK's forward-difference Jacobian stalling on the coarser quadrature,
    and the analytic Jacobian of `backends/jacobian` reaches the gate there.)
    """
    from eos.njl import Parameters, SpeciesFlags, eos_point

    par = Parameters.named("rg_njl1")
    flags = SpeciesFlags(csc=True)

    def solve_with(nodes):
        return eos_point(par, "beta_eq_neutrinoless", flags, n_B=1.2, T=0.0,
                         patterns=("CFL",), backend="fast",
                         pair_nodes_per_panel=nodes)

    shipped = solve_with(None)
    assert shipped.ok, shipped.message
    explicit = solve_with(24)
    assert explicit.ok, explicit.message
    assert explicit.point.P == shipped.point.P

    coarse = solve_with(16)
    assert abs(coarse.point.P / shipped.point.P - 1.0) < 1.0e-8


def test_vacuum_passes_keep_their_own_rule_in_residual_and_jacobian(
        monkeypatch):
    """The two RG vacuum passes run on `VACUUM_NODES_PER_PANEL`, whatever
    `pair_nodes_per_panel` asks of the in-medium pass, and the residual and
    the analytic Jacobian take them on the SAME rule.

    The second half is what the nested RG split needs: a Jacobian taken on
    another vacuum rule than its residual is the derivative of a different
    function, off by the rules' quadrature difference -- 1e-11 relative, far
    below what `verify/`'s central-difference parity check can resolve, so it
    is checked here by recording the rule each lookup is handed.
    """
    import eos.njl.backends.jacobian as jac
    import eos.njl.thermodynamics as th
    from eos.njl import Parameters, SpeciesFlags, eos_point

    seen = {"block": set(), "hessian": set()}
    block, hessian = th._vacuum_pair_block, jac._vacuum_pair_hessian

    def spy_block(M_bytes, Delta_bytes, k_max, nodes, backend):
        seen["block"].add(nodes)
        return block(M_bytes, Delta_bytes, k_max, nodes, backend)

    def spy_hessian(M_bytes, Delta_bytes, k_max, nodes):
        seen["hessian"].add(nodes)
        return hessian(M_bytes, Delta_bytes, k_max, nodes)

    monkeypatch.setattr(th, "_vacuum_pair_block", spy_block)
    monkeypatch.setattr(jac, "_vacuum_pair_hessian", spy_hessian)
    result = eos_point(Parameters.named("rg_njl1"), "beta_eq_neutrinoless",
                       SpeciesFlags(csc=True), n_B=1.2, T=0.0,
                       patterns=("CFL",), backend="fast",
                       pair_nodes_per_panel=16)
    assert result.ok, result.message
    assert seen["block"] == {th.VACUUM_NODES_PER_PANEL}, seen
    assert seen["hessian"] == {th.VACUUM_NODES_PER_PANEL}, seen


def test_a_collapsed_candidate_is_not_seeded_forward():
    """The guard that lets a sweep warm-start every pattern at once.

    A sweep carries one seed per candidate (`warm_start`), which is what makes
    a paired line affordable. The hazard is CAPTURE: below the CFL onset the
    CFL layout has no root but the 2SC one, so it converges there; seed the
    next density from that and the CFL candidate is stuck on a 2SC root for
    the rest of the line, and the branch that does exist higher up is never
    found.

    So a candidate contributes a seed only where `pattern_realised` agrees
    with the layout it was solved in. Below the onset, CFL is therefore absent
    from `_seeds` while the patterns that held their layout are present; above
    it, CFL is back -- which is the assertion that the guard did not simply
    disable the candidate.
    """
    from eos.njl import Parameters, SpeciesFlags
    from eos.njl.solver import solve, warm_start

    par = Parameters.named("rg_njl1")
    flags = SpeciesFlags(csc=True, muons=False)
    patterns = ("unpaired", "2SC", "CFL")

    below = solve(par, "beta_eq_neutrinoless", 0.50, 0.0, flags,
                  patterns=patterns, backend="fast")
    assert below.converged
    assert below.pattern_realised == below.pattern
    # CFL cannot hold its layout here, so it hands nothing forward
    assert "CFL" not in below._seeds
    assert {"unpaired", "2SC"} <= set(below._seeds)
    assert set(warm_start(below)) == set(below._seeds)

    above = solve(par, "beta_eq_neutrinoless", 0.80, 0.0, flags,
                  patterns=patterns, backend="fast")
    assert above.converged
    assert above.pattern_realised == "CFL"
    # the guard withholds a seed, it does not drop the candidate
    assert "CFL" in above._seeds

    # every seed carried is a vector of its own layout's length, which is what
    # makes it usable as a seed at all
    for pattern, vector in above._seeds.items():
        fresh = solve(par, "beta_eq_neutrinoless", 0.80, 0.0, flags,
                      patterns=(pattern,), backend="fast")
        assert vector.shape == fresh.x.shape


@pytest.mark.parametrize("backend", ["fast", "reference"])
def test_a_cross_seeded_cfl_candidate_finds_the_branch_where_it_begins(backend):
    """The bounded rescue ladder must not cost the CFL branch its first rows.

    A candidate seeded from ANOTHER pattern's state (`cross_seeded`) is given
    a shorter ladder on the fast backend: the Newton run and one `hybrj`,
    because there `hybrj` is what reaches the CFL root at the first density
    it exists, 0.5686 fm^-3 on this line. The reference backend has no Newton
    rung, and from the same seed `hybrd` stalls there -- it is
    Levenberg-Marquardt or the cold retry that reaches the root. Bounded, the
    reference sweep misses the branch at its first seven densities, then
    converges onto a second CFL root about 1 MeV/fm^3 higher in f, carries it
    forward as its own seed, and never finds the 2SC -> CFL onset at all.

    So `cross_seeded` is ignored without an analytic Jacobian, exactly as
    `rescue=False` is, and on both backends the candidate lands in layout.
    """
    from eos.njl.solver import mode_spec, seed_from, solve_pattern

    par = Parameters.named("rg_njl1")
    flags = SpeciesFlags(csc=True)
    spec = mode_spec("beta_eq_neutrinoless")
    n_B = float(np.linspace(0.5, 1.55, 200)[13])        # 0.5686 fm^-3

    unpaired = solve_pattern(par, "beta_eq_neutrinoless", n_B, 0.0, flags,
                             "unpaired", spec=spec, backend=backend)
    assert unpaired.converged
    cfl = solve_pattern(par, "beta_eq_neutrinoless", n_B, 0.0, flags, "CFL",
                        spec=spec, x0=seed_from(unpaired, par, spec, "CFL"),
                        backend=backend, cross_seeded=True)
    assert cfl.converged
    assert cfl.pattern_realised == "CFL"


@pytest.mark.parametrize("backend", ["fast", "reference"])
def test_the_enumeration_finds_the_gapless_cfl_ground_state(backend):
    """At fixed Y_C = 0.1 with leptons, T = 0, the ground state is gapless CFL.

    A gapped CFL state carries no rotated charge Q~, and no electric charge
    once colour neutral, so at a nonzero fixed Y_C the CFL root is the
    gapless one. From a gapped seed it lies along a direction the residual
    is exactly flat in until a Q~-charged pair unlocks -- 121.7 MeV of
    rotated-charge potential from the cross seed at this density -- and no
    derivative method can see which way to go from anywhere on that plateau
    (`eos.njl.solver.unlocked_seed`, which moves such a seed to the edge).

    Two seeds on the plateau, so both backends are held to it: the cross
    seed `solve` itself makes, and the same seed 60 MeV along the rotated
    charge. Before the move, the fast backend lost the ground state from
    both -- its bounded ladder stalls in the gapped valley at 4.6e-2, and the
    enumeration delivered a METASTABLE 2SC state 28.7 MeV/fm^3 above it in f
    -- and the reference backend from the second, where the round-off in its
    differenced Jacobian stepped the wrong way. A table built so had P
    falling across the density where the CFL branch was finally picked up.
    """
    from eos.njl.solver import (mode_spec, seed_from, solve_pattern,
                                unknown_slots)

    par = Parameters.named("rg_njl1")
    flags = SpeciesFlags(csc=True)
    point = solve(par, "fixed_YC", 1.0, 0.0, flags, backend=backend,
                  Y_C=0.1, leptons=True)
    assert point.converged
    assert point.pattern_realised == "CFL"
    assert point.gapless
    assert point.f == pytest.approx(1267.804, abs=1.0e-3)

    # the rotated charge moves (mu_C, mu_3, mu_8) by t (1, -1, -1/2)
    spec = mode_spec("fixed_YC", leptons=True, Y_C=0.1)
    names = unknown_slots(par, spec, "CFL")
    unpaired = solve_pattern(par, "fixed_YC", 1.0, 0.0, flags, "unpaired",
                             spec=spec, backend=backend)
    seed = seed_from(unpaired, par, spec, "CFL")
    seed[names.index("mu_C")] += 60.0
    seed[names.index("mu_3")] -= 60.0
    seed[names.index("mu_8")] -= 30.0
    cfl = solve_pattern(par, "fixed_YC", 1.0, 0.0, flags, "CFL", spec=spec,
                        x0=seed, backend=backend, cross_seeded=True)
    assert cfl.converged
    assert cfl.pattern_realised == "CFL"
    assert cfl.gapless
    assert cfl.f == pytest.approx(1267.804, abs=1.0e-3)


def test_a_barrier_root_at_fixed_potentials_is_stable_at_fixed_density():
    """Charged CFL past the upper edge of its band, (eta_D, eta_V) =
    (1.475, 0.875), T = 1 MeV, strong matter at Y_C = 0.01, n_B = 0.90
    fm^-3: at its own potentials a MAXIMUM of Omega in the gaps
    (`stable_in_gaps` False), at its densities a minimum of f
    (`stable_in_gaps_at_n`, the Schur complement of the mode's Jacobian). The
    fixed-potential solve is repelled from it; matter held at these
    densities sits in it. Where a root is stable at fixed potentials it is
    stable at fixed densities too: K_n exceeds K."""
    from eos.njl.solver import mode_spec, solve_pattern, stable_in_gaps_at_n
    from eos.njl.thermodynamics import stable_in_gaps, vacuum_solution
    pytest.importorskip("eos.njl.backends.jacobian")
    par = Parameters(eta_D=1.475, eta_V=0.875, eta_V8=0.0)
    flags = SpeciesFlags(csc=True)
    vac = vacuum_solution(par)
    for T, at_mu in ((1.0, False), (10.0, True)):
        spec = mode_spec("fixed_YC", leptons=False, Y_C=0.01)
        p = solve_pattern(par, "fixed_YC", 0.90, T, flags, "CFL", spec=spec,
                          vac=vac, backend="fast", Y_C=0.01)
        assert p.converged and p.pattern_realised == "CFL"
        K = stable_in_gaps(par, p._state, "CFL")
        K_n = stable_in_gaps_at_n(par, flags, spec, p, 0.90, T)
        assert K[0] is at_mu and K_n[0] is True
        assert K_n[1] > K[1]
