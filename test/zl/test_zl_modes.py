"""The ZL modes: what each one closes, and what the model refuses.

The closures are checked numerically by `eos.zl.verify.run_full_check`. What
this file pins is the API contract around them -- which mode takes which
fractions, which requests raise rather than being quietly accepted, and the
shape of a solved table -- because that is where a silent acceptance would do
its damage: a mode that ignores a condition returns a number, and a number
that answered the wrong question is worse than an exception.
"""
import numpy as np
import pytest

from eos.zl import (
    MODE_FRACTIONS, Parameters, SpeciesFlags, TableSpec, build_table,
    eos_point, eos_response, eos_table, solve_beta_eq_neutrinoless,
    solve_beta_eq_neutrino_trapped, solve_fixed_yc, solve_fixed_yc_ys,
    warm_start,
)


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


#: Bare nucleonic matter: `photons` is the only sector ZL wires, and none of
#: the assertions below is a statement about the radiation.
N = SpeciesFlags()


# ---------------------------------------------------------------------------
# What the model refuses
# ---------------------------------------------------------------------------
def test_fixed_yc_ys_raises_everywhere(par):
    """ZL has no strange degree of freedom, so n_S = 0 for every state it has
    and no Y_S can be imposed. The mode is meaningless rather than
    unimplemented, and it must raise at every entry point rather than
    returning fixed_YC under a name that promised a strangeness condition."""
    assert "fixed_YC_YS" not in MODE_FRACTIONS
    with pytest.raises(NotImplementedError, match="no strange"):
        solve_fixed_yc_ys(0.16, 0.3, 0.0, 10.0)
    with pytest.raises(NotImplementedError, match="no strange"):
        eos_point(par, "fixed_YC_YS", n_B=0.16, T=10.0, Y_C=0.3, Y_S=0.0)
    with pytest.raises(NotImplementedError, match="no strange"):
        TableSpec(params=par, mode="fixed_YC_YS",
                  axes={"nB": [0.16], "T": [10.0], "Y_C": [0.3],
                        "Y_S": [0.0]})


def test_strangeness_is_reported_as_zero(par):
    """Not merely absent from the modes: every solved state says so."""
    r = solve_beta_eq_neutrinoless(par, 0.32, N, 10.0)
    assert r.Y_S == 0.0 and r.mu_S == 0.0


@pytest.mark.parametrize("flag", ["hyperons", "deltas", "thermal_mesons",
                                  "muons", "thermal_neutrinos"])
def test_unwired_species_raise(flag):
    """A sector that is off must be off because its flag says so. Accepting
    the flag and ignoring it would return nucleonic matter labelled as
    something else."""
    with pytest.raises(NotImplementedError):
        SpeciesFlags(**{flag: True})


def test_muon_family_raises_in_the_trapped_mode(par):
    with pytest.raises(NotImplementedError, match="muon"):
        eos_point(par, "beta_eq_neutrino_trapped", n_B=0.32, T=10.0,
                  Y_Le=0.4, Y_Lmu=0.05)


def test_a_mode_takes_exactly_its_own_fractions(par):
    """A malformed CALL raises before any solve; only a failed SOLVE is a
    status. Getting this backwards costs a sampler a million silent wrong
    answers instead of one traceback."""
    with pytest.raises(ValueError, match="does not take"):
        eos_point(par, "beta_eq_neutrinoless", n_B=0.32, T=10.0, Y_C=0.3)
    with pytest.raises(ValueError, match="needs"):
        eos_point(par, "fixed_YC", n_B=0.32, T=10.0)
    with pytest.raises(ValueError, match="unknown mode"):
        eos_point(par, "gibbs", n_B=0.32, T=10.0)


# ---------------------------------------------------------------------------
# What the modes close
# ---------------------------------------------------------------------------
def test_beta_equilibrium_sets_the_sign_of_mu_C(par):
    """mu_C = mu_p - mu_n, so beta equilibrium reads mu_C + mu_e = 0 and mu_e
    comes out POSITIVE in neutron-rich matter. A flipped mu_C would satisfy
    the residual with mu_e < 0 and every other quantity unchanged."""
    r = solve_beta_eq_neutrinoless(par, 0.32, N, 10.0)
    assert r.converged
    assert r.mu_C == pytest.approx(r.mu_p - r.mu_n, rel=1e-12)
    assert r.mu_C + r.mu_e == pytest.approx(0.0, abs=1e-7 * abs(r.mu_B))
    assert r.mu_e > 0.0
    assert r.Y_p < 0.2          # neutron-rich, as beta equilibrium requires


def test_trapped_neutrinos_raise_the_proton_fraction(par):
    """Trapping the electron family at Y_Le = 0.4 forces far more protons than
    neutrinoless beta equilibrium does; this is the physics the mode exists
    for and it is a one-line check that Y_Le entered the residual at all."""
    free = solve_beta_eq_neutrinoless(par, 0.32, N, 10.0)
    trapped = solve_beta_eq_neutrino_trapped(par, 0.32, 0.4, N, 10.0)
    assert trapped.converged
    assert trapped.Y_p > 3 * free.Y_p
    assert (trapped.n_e + trapped.n_nu) / 0.32 == pytest.approx(0.4, abs=1e-8)
    assert trapped.mu_C + trapped.mu_e - trapped.mu_nu == pytest.approx(
        0.0, abs=1e-7 * abs(trapped.mu_B))


def test_symmetric_matter_is_isospin_symmetric(par):
    """Y_C = 0.5 with equal nucleon masses must return mu_p = mu_n exactly.
    A sign slip in the isovector term of mu_Hv survives every total and shows
    up only here."""
    r = solve_fixed_yc(par, 0.16, 0.5, N, 10.0, leptons=False)
    assert r.converged
    assert r.mu_C == pytest.approx(0.0, abs=1e-8 * abs(r.mu_B))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def test_table_sweeps_the_product_of_its_axes(par):
    grid = np.linspace(0.08, 0.8, 15)
    result = eos_table(par, "fixed_YC",
                       axes={"nB": grid, "T": [0.1, 30.0],
                             "Y_C": [0.1, 0.3, 0.5]})
    assert len(result.lines) == 2 * 3
    for conditions, line in zip(result.lines, result.points):
        assert set(conditions) == {"T", "Y_C"}
        assert len(line) == len(grid), (conditions, len(line))
        assert [p.n_B for p in line] == pytest.approx(list(grid))


def test_rows_carry_the_shared_column_names(par):
    """A nucleonic row and a quark row concatenate without renaming: chi and
    phase say which matter it is, and Y_S is a number rather than a gap."""
    rows = eos_table(par, "beta_eq_neutrinoless",
                     axes={"nB": [0.16, 0.32], "T": [10.0]}, rows=True)
    assert len(rows) == 2
    for row in rows:
        assert row["phase"] == "H" and row["chi"] == 0.0
        assert row["Y_S"] == 0.0 and row["mu_S"] == 0.0
        assert row["Y_C"] == pytest.approx(row["Y_p"], rel=1e-12)
        assert set(row) >= {"n_B", "T", "P", "eps", "s", "mu_B", "mu_C"}


def test_warm_start_layouts_match_their_residuals(par):
    """A warm start is only valid within its own mode, because the unknown
    vectors differ; the lengths are the contract."""
    beta = solve_beta_eq_neutrinoless(par, 0.32, N, 10.0)
    assert warm_start(beta, "beta_eq_neutrinoless").shape == (5,)
    trapped = solve_beta_eq_neutrino_trapped(par, 0.32, 0.4, N, 10.0)
    assert warm_start(trapped, "beta_eq_neutrino_trapped").shape == (6,)
    yc = solve_fixed_yc(par, 0.32, 0.3, N, 10.0)
    assert warm_start(yc, "fixed_YC", leptons=True).shape == (3,)
    assert warm_start(yc, "fixed_YC", leptons=False).shape == (2,)


def test_entropy_axis_solves_at_a_point_and_raises_in_a_table(par):
    """eos_point accepts s/n_B in place of T; TableSpec does not yet, and says
    so rather than silently treating it as a temperature."""
    result = eos_point(par, "fixed_YC", n_B=0.32, SnB=1.5, Y_C=0.3)
    assert result.ok
    assert result.point.s / 0.32 == pytest.approx(1.5, rel=1e-5)
    with pytest.raises(NotImplementedError, match="entropy"):
        eos_table(par, "fixed_YC",
                  axes={"nB": [0.32], "SnB": [1.5], "Y_C": [0.3]})


# ---------------------------------------------------------------------------
# Response functions
# ---------------------------------------------------------------------------
def test_response_is_causal_and_names_its_gaps(par):
    out = eos_response(par, "beta_eq_neutrinoless", n_B=0.4, T=20.0)
    assert 0.0 <= out["cs2_isothermal"] <= 1.0
    assert out["C_V"] > 0.0
    with pytest.raises(NotImplementedError, match="not wired"):
        eos_response(par, "beta_eq_neutrinoless", frozen="composition",
                     n_B=0.4, T=20.0)


def test_non_convergence_is_a_return_value(par):
    """A sampler must be able to score a bad point and move on. n_B <= 0 is a
    CALLER error and still raises; a state the solver cannot reach is not."""
    with pytest.raises(ValueError, match="positive"):
        eos_point(par, "beta_eq_neutrinoless", n_B=-0.1, T=10.0)
    result = eos_point(par, "fixed_YC", n_B=1e-8, T=0.0, Y_C=0.0)
    assert isinstance(result.ok, bool)      # a status, never an exception


def test_the_photon_flag_reaches_the_solver(par):
    """`photons` is honoured by the solver itself, not by a caller above it.

    The gas is additive and carries no conserved charge, so switching it on
    must move P, eps and s by exactly one photon gas and nothing else. Before
    the flags reached `solver.py` this difference was identically zero at
    every value of the flag, and a caller of the raw solver got radiation
    whatever it asked for.
    """
    from eos.general.thermodynamics_leptons import photon_thermo

    T = 30.0
    off = solve_beta_eq_neutrinoless(par, 0.32, SpeciesFlags(photons=False), T)
    on = solve_beta_eq_neutrinoless(par, 0.32, SpeciesFlags(photons=True), T)
    gamma = photon_thermo(T)
    assert off.converged and on.converged
    assert on.P - off.P == pytest.approx(gamma.P, rel=1e-12)
    assert on.eps - off.eps == pytest.approx(gamma.e, rel=1e-12)
    assert on.s - off.s == pytest.approx(gamma.s, rel=1e-12)
    # Photons carry no conserved charge: the composition is untouched.
    assert on.n_p == off.n_p and on.n_n == off.n_n and on.mu_e == off.mu_e
