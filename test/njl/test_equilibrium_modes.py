"""The four modes, and what each of them closes.

Unpaired throughout: the pairing sector has its own file. What is checked here
is that each mode imposes exactly its own conditions, that leptons=False
really does give charged matter, and that the API refuses a malformed call
before it solves anything.
"""
import numpy as np
import pytest

from eos.general.solve import RESIDUAL_TOL
from eos.njl import (
    Parameters, SpeciesFlags, eos_point, eos_table, solve_beta_eq_neutrinoless,
    solve_beta_eq_neutrino_trapped, solve_fixed_yc, solve_fixed_yc_ys,
)

N_B = 1.0


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def flags():
    return SpeciesFlags(csc=False)


@pytest.mark.parametrize("T", [0.0, 30.0])
def test_beta_equilibrium_closes_its_three_conditions(par, flags, T):
    """mu_C + mu_e = 0, mu_S = 0, and total electric neutrality."""
    p = solve_beta_eq_neutrinoless(par, N_B, T, flags)
    assert p.converged and p.error <= RESIDUAL_TOL
    assert p.mu_C + p.mu_e == pytest.approx(0.0, abs=1e-7)
    assert p.mu_S == 0.0
    assert p.Y_C * p.n_B == pytest.approx(p.n_e + p.n_mu, rel=1e-9)


def test_trapped_mode_conserves_the_electron_family(par, flags):
    p = solve_beta_eq_neutrino_trapped(par, N_B, 0.2, 30.0, flags)
    assert p.converged
    assert (p.n_e + p.n_nu) / p.n_B == pytest.approx(0.2, rel=1e-9)
    assert p.mu_nu > 0.0
    assert p.mu_C + p.mu_e == pytest.approx(p.mu_nu, abs=1e-7)


@pytest.mark.parametrize("Y_C", [0.0, 0.1, 0.3])
def test_fixed_yc_hits_its_target(par, flags, Y_C):
    p = solve_fixed_yc(par, N_B, Y_C, 20.0, flags, leptons=True)
    assert p.converged
    assert p.Y_C == pytest.approx(Y_C, abs=1e-9)


def test_fixed_yc_ys_hits_both_targets(par, flags):
    p = solve_fixed_yc_ys(par, N_B, 0.1, 0.3, 20.0, flags)
    assert p.converged
    assert p.Y_C == pytest.approx(0.1, abs=1e-9)
    assert p.Y_S == pytest.approx(0.3, abs=1e-9)


def test_leptonless_fixed_yc_is_charged_matter(par, flags):
    """The pure phase a mixed-phase construction needs: no neutrality at all."""
    charged = solve_fixed_yc(par, N_B, 0.2, 0.0, flags, leptons=False)
    assert charged.converged
    assert charged.n_e == 0.0 and charged.n_mu == 0.0
    assert charged.Y_C == pytest.approx(0.2, abs=1e-9)
    # ... and the matter block is identical to the neutral mode's, since the
    # leptons feel no field the matter feels. This reads the INTERNAL `_state`
    # deliberately: the claim is about the matter-only pressure, which is not
    # the point's `P` and has no public field -- adding one would put a
    # matter-only pressure on an fm-based boundary beside the total and invite
    # exactly the confusion the next line guards against.
    neutral = solve_fixed_yc(par, N_B, 0.2, 0.0, flags, leptons=True)
    assert charged._state.P_nat == pytest.approx(neutral._state.P_nat, rel=1e-9)
    assert charged.P < neutral.P


@pytest.mark.parametrize("T", [0.0, 30.0])
def test_euler_holds_in_every_mode(par, flags, T):
    points = [solve_beta_eq_neutrinoless(par, N_B, T, flags),
              solve_fixed_yc(par, N_B, 0.1, T, flags),
              solve_fixed_yc_ys(par, N_B, 0.1, 0.3, T, flags)]
    for p in points:
        assert p.converged
        assert abs(p._state.euler_residual()) < 1e-10


def test_entropy_vanishes_at_zero_temperature(par, flags):
    p = solve_beta_eq_neutrinoless(par, N_B, 0.0, flags)
    assert p.s == 0.0


def test_strangeness_grows_with_density_in_beta_equilibrium(par, flags):
    """The s quark switches on once mu_s clears its constituent mass."""
    fractions = [solve_beta_eq_neutrinoless(par, n, 0.0, flags).Y_s
                 for n in (0.5, 1.0, 1.5)]
    assert fractions[0] < fractions[1] < fractions[2]


# --------------------------------------------------------------------------
# The API boundary
# --------------------------------------------------------------------------
def test_eos_point_reports_convergence_rather_than_raising(par, flags):
    r = eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_B, T=0.0)
    assert r.ok and r.point.converged
    assert "unpaired" in r.message


def test_unknown_mode_raises(par, flags):
    with pytest.raises(ValueError, match="unknown mode"):
        eos_point(par, "not_a_mode", flags, n_B=N_B, T=0.0)


def test_missing_and_extra_fractions_raise(par, flags):
    with pytest.raises(ValueError, match="needs"):
        eos_point(par, "fixed_YC", flags, n_B=N_B, T=0.0)
    with pytest.raises(ValueError, match="does not take"):
        eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_B, T=0.0, Y_C=0.1)


def test_both_or_neither_of_T_and_SnB_raises(par, flags):
    with pytest.raises(ValueError, match="exactly one"):
        eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_B)
    with pytest.raises(ValueError, match="exactly one"):
        eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_B, T=1.0, SnB=1.0)


def test_trapped_muon_family_raises_rather_than_being_ignored(par, flags):
    with pytest.raises(NotImplementedError, match="muon lepton family"):
        eos_point(par, "beta_eq_neutrino_trapped", flags, n_B=N_B, T=10.0,
                  Y_Le=0.2, Y_Lmu=0.0)


def test_a_sector_the_model_does_not_have_raises():
    with pytest.raises(NotImplementedError, match="hyperons"):
        SpeciesFlags(hyperons=True)
    with pytest.raises(NotImplementedError, match="thermal_mesons"):
        SpeciesFlags(thermal_mesons=True)


def test_entropy_axis_solves_for_the_temperature(par, flags):
    r = eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_B, SnB=0.5)
    assert r.ok
    assert r.point.T > 0.0
    assert r.point.s / r.point.n_B == pytest.approx(0.5, rel=1e-3)


def test_table_sweeps_and_reports_progress(par, flags):
    seen = []
    table = eos_table(par, "beta_eq_neutrinoless", flags,
                      axes={"nB": np.linspace(0.8, 1.2, 4), "T": [0.0, 20.0]},
                      progress=seen.append)
    assert len(table.points) == 2
    assert all(len(line) == 4 for line in table.points)
    assert len(seen) == 2
    for info in seen:
        assert set(info) >= {"mode", "line", "n_lines", "temp_key", "temp",
                             "fracs", "n_solved", "n_requested", "elapsed_s",
                             "pattern"}
    # pressure rises along the density axis in the unpaired phase
    for line in table.P:
        assert np.all(np.diff(line) > 0.0)


def test_table_rows_are_flat_dicts(par, flags):
    rows = eos_table(par, "fixed_YC", flags, axes={"nB": [1.0], "T": [10.0]},
                     fixed={"Y_C": 0.1}, rows=True)
    assert len(rows) == 1
    assert rows[0]["phase"] == "Q" and rows[0]["chi"] == 1.0
    assert rows[0]["pattern"] == "unpaired"
    assert set(rows[0]) >= {"n_B", "T", "P", "eps", "s", "mu_B", "mu_C",
                            "M_u", "M_s", "Delta_3", "mu_8"}


def test_parameters_are_arguments(flags):
    """No entry point reaches for a default parameter set: `par` is the
    first argument and it is required, so omitting it is a TypeError from
    the signature itself rather than a default silently taken."""
    from eos.njl.solver import solve
    with pytest.raises(TypeError, match="par"):
        solve(mode="beta_eq_neutrinoless", n_B=N_B, T=0.0, flags=flags)


def test_entropy_target_below_the_floor_is_a_named_status(par):
    """An isentrope target already exceeded at the T_lo floor is a refusal
    with a message, never brentq's bare sign-change ValueError.

    The physical case is a fully gapped colour superconductor, whose
    e^(-Delta/T)-suppressed entropy can sit above a tiny target all the way
    down to the floor; under skip_errors the old ValueError silently dropped
    the densest points of the isentrope.
    """
    flags = SpeciesFlags()
    result = eos_point(par, "beta_eq_neutrinoless", flags,
                       n_B=1.2, SnB=1.0e-4)
    assert not result.ok
    assert "floor" in result.message
