"""The uniform API and the table driver of alphaBag.

eos_point / eos_table / eos_response with the spec signature, non-convergence
as a return value, and the shared line-grid driver underneath.
"""
import numpy as np
import pytest

from eos.alphabag import (
    Parameters, SpeciesFlags, TableSpec,
    eos_point, eos_response, eos_table, solve_at, warm_start,
)

PAR = Parameters.default()


def test_eos_point_returns_a_status_the_caller_can_test():
    r = eos_point(PAR, "beta_eq_neutrinoless", n_B=0.8, T=30.0)
    assert r.ok and r.point.converged
    assert r.point.n_B == pytest.approx(0.8, rel=1e-8)


def test_a_malformed_call_raises_rather_than_reporting_a_status():
    """A wrong mode name or a fraction the mode does not take is a
    programming error, not an unphysical point."""
    with pytest.raises(ValueError, match="unknown mode"):
        eos_point(PAR, "not_a_mode", n_B=0.8, T=10.0)
    with pytest.raises(ValueError, match="needs"):
        eos_point(PAR, "fixed_YC", n_B=0.8, T=10.0)
    with pytest.raises(ValueError, match="does not take"):
        eos_point(PAR, "beta_eq_neutrinoless", n_B=0.8, T=10.0, Y_C=0.3)
    with pytest.raises(ValueError, match="exactly one"):
        eos_point(PAR, "beta_eq_neutrinoless", n_B=0.8, T=10.0, SnB=2.0)
    with pytest.raises(NotImplementedError, match="muon"):
        eos_point(PAR, "beta_eq_neutrino_trapped", n_B=0.8, T=10.0,
                  Y_Le=0.3, Y_Lmu=0.1)


def test_the_paired_phase_is_reached_through_the_same_entry_point():
    r = eos_point(PAR, "cfl", n_B=0.8, T=0.0, Delta0=100.0)
    assert r.ok
    assert r.point.Delta0 == 100.0
    with pytest.raises(ValueError, match="needs"):
        eos_point(PAR, "cfl", n_B=0.8, T=0.0)


def test_the_entropy_axis_solves_for_its_own_temperature():
    r = eos_point(PAR, "beta_eq_neutrinoless", n_B=0.8, SnB=1.5)
    assert r.ok
    assert r.point.s / 0.8 == pytest.approx(1.5, rel=1e-4)
    assert r.point.T > 0.0


@pytest.mark.parametrize("mode,extra", [
    ("beta_eq_neutrinoless", {}),
    ("beta_eq_neutrino_trapped", {"Y_Le": [0.3]}),
    ("fixed_YC", {"Y_C": [0.0, 0.2]}),
    ("cfl", {"Delta0": [80.0]}),
])
def test_every_mode_tables_over_the_shared_driver(mode, extra):
    nB = np.linspace(0.4, 1.6, 12)
    axes = dict(nB=nB, T=[10.0, 40.0], **extra)
    result = eos_table(PAR, mode, axes=axes)
    n_lines = 2 * max(1, int(np.prod([len(v) for v in extra.values()])))
    assert len(result.points) == n_lines
    for line in result.points:
        assert len(line) == len(nB)
        assert all(p.converged for p in line)
        # The sweep is warm-started, so the line is monotone in mu_B.
        assert np.all(np.diff([p.mu_B for p in line]) > 0)


def test_rows_carry_the_shared_column_names():
    rows = eos_table(PAR, "beta_eq_neutrinoless",
                     axes=dict(nB=[0.8, 1.0], T=[20.0]), rows=True)
    assert {"n_B", "T", "chi", "phase", "P", "eps", "s", "mu_B", "mu_C",
            "mu_S", "Y_C", "Y_S"} <= set(rows[0])
    assert rows[0]["chi"] == 1.0 and rows[0]["phase"] == "Q"


def test_the_entropy_table_axis_raises_saying_so():
    with pytest.raises(NotImplementedError, match="entropy"):
        TableSpec(params=PAR, mode="beta_eq_neutrinoless",
                  axes=dict(nB=[0.8], SnB=[2.0]))


def test_response_returns_a_causal_cold_sound_speed():
    out = eos_response(PAR, "beta_eq_neutrinoless", n_B=0.8, T=0.0)
    assert 0.0 <= out["cs2_isothermal"] <= 1.0
    assert "C_V" not in out                  # undefined at T = 0
    hot = eos_response(PAR, "beta_eq_neutrinoless", n_B=0.8, T=30.0)
    assert hot["C_V"] > 0.0


def test_an_unwired_freeze_raises_naming_itself():
    with pytest.raises(NotImplementedError, match="frozen='fast'"):
        eos_response(PAR, "beta_eq_neutrinoless", frozen="fast", n_B=0.8,
                     T=10.0)


def test_the_warm_start_layout_matches_each_residual():
    """A warm start is only valid within its own mode, so its length must be
    the length of that mode's unknown vector."""
    lengths = {"beta_eq_neutrinoless": 4, "beta_eq_neutrino_trapped": 5,
               "fixed_YC": 3, "fixed_YC_YS": 3, "cfl": 3}
    conditions = {"beta_eq_neutrinoless": {}, "cfl": {"Delta0": 100.0},
                  "beta_eq_neutrino_trapped": {"Y_Le": 0.3},
                  "fixed_YC": {"Y_C": 0.1}, "fixed_YC_YS": {"Y_C": 0.1,
                                                            "Y_S": 0.5}}
    for mode, want in lengths.items():
        line = dict(conditions[mode], T=20.0)
        point = solve_at(PAR, mode, 0.8, line, SpeciesFlags(), False)
        assert len(warm_start(point, mode)) == want
