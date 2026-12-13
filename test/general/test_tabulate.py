"""The shared grid driver: lines, warm starts, skipping and progress.

`eos.general.tabulate` is the loop every model's table builder is made of, so
what it does with a failing point, with a warm start and with the callback is
the same for all of them. Tested here against a stand-in solver, so a failure
points at the driver rather than at whichever model happened to exercise it.
"""
import numpy as np
import pytest

from eos.general.tabulate import (
    lines_from_axes, split_conditions, sweep_lines, temperature_at_entropy,
    accepted, TEMPERATURE_AXES,
)


class FakePoint:
    """The least a solved point has to be: a value and a convergence flag."""

    def __init__(self, value, converged=True, seed=None):
        self.value = value
        self.converged = converged
        self.seed = seed


def test_lines_are_temperature_outermost():
    lines = lines_from_axes({"T": [0.0, 10.0], "Y_C": [0.1, 0.5]})
    assert lines == [
        {"T": 0.0, "Y_C": 0.1}, {"T": 0.0, "Y_C": 0.5},
        {"T": 10.0, "Y_C": 0.1}, {"T": 10.0, "Y_C": 0.5},
    ]


def test_fixed_fractions_ride_along_on_every_line():
    lines = lines_from_axes({"T": [5.0]}, fixed={"Y_S": 0.25})
    assert lines == [{"Y_S": 0.25, "T": 5.0}]


def test_entropy_axis_is_a_temperature_axis():
    """SnB stands in for T through an outer solve, so it is accepted in the
    same slot -- and only one of the two ever appears."""
    assert set(TEMPERATURE_AXES) == {"T", "SnB"}
    assert lines_from_axes({"SnB": [1.0, 2.0]}) == [{"SnB": 1.0}, {"SnB": 2.0}]
    with pytest.raises(ValueError):
        lines_from_axes({"T": [0.0], "SnB": [1.0]})
    with pytest.raises(ValueError):
        lines_from_axes({"Y_C": [0.1]})


def test_split_conditions_separates_temperature_from_fractions():
    key, value, fracs = split_conditions({"T": 10.0, "Y_C": 0.3, "Y_S": 0.0})
    assert (key, value) == ("T", 10.0)
    assert fracs == {"Y_C": 0.3, "Y_S": 0.0}


def test_a_solved_point_seeds_the_next():
    """The warm start is the whole reason the density axis is swept in order
    rather than in parallel."""
    seen = []

    def solve(value, conditions, x0):
        seen.append(x0)
        return FakePoint(value, seed=f"from {value}")

    sweep_lines([{"T": 0.0}], [0.1, 0.2, 0.3], solve,
                warm_start=lambda p: p.seed)
    assert seen == [None, "from 0.1", "from 0.2"]


def test_a_skipped_point_resets_the_warm_start():
    """A gap in a line means the next point is in a different basin, so
    carrying the old guess across it is worse than starting fresh."""
    seen = []

    def solve(value, conditions, x0):
        seen.append(x0)
        if value == 0.2:
            raise RuntimeError("no solution here")
        return FakePoint(value, seed=f"from {value}")

    lines = sweep_lines([{"T": 0.0}], [0.1, 0.2, 0.3], solve,
                        warm_start=lambda p: p.seed, skip_errors=True)
    assert [p.value for p in lines[0]] == [0.1, 0.3]
    assert seen == [None, "from 0.1", None]


def test_non_convergence_is_recognised_however_it_is_reported():
    """Models say 'no' either by returning nothing or by flagging the result;
    both count, so a model does not have to change how it reports."""
    assert accepted(FakePoint(1.0)) is True
    assert accepted(None) is False
    assert accepted(FakePoint(1.0, converged=False)) is False

    def solve(value, conditions, x0):
        return None if value == 0.2 else FakePoint(value)

    lines = sweep_lines([{"T": 0.0}], [0.1, 0.2, 0.3], solve)
    assert [p.value for p in lines[0]] == [0.1, 0.3]


def test_skip_errors_false_aborts_instead():
    """While developing a solver one wants the failure, not a short line."""
    def solve(value, conditions, x0):
        if value == 0.2:
            raise RuntimeError("no solution here")
        return FakePoint(value)

    with pytest.raises(RuntimeError):
        sweep_lines([{"T": 0.0}], [0.1, 0.2, 0.3], solve, skip_errors=False)


def test_progress_fires_once_per_line_with_the_shared_keys():
    calls = []

    def solve(value, conditions, x0):
        return None if value == 0.3 else FakePoint(value)

    sweep_lines(lines_from_axes({"T": [0.0, 10.0], "Y_C": [0.2]}),
                [0.1, 0.2, 0.3], solve, progress=calls.append, mode="demo")
    assert len(calls) == 2
    assert calls[0] == dict(mode="demo", line=1, n_lines=2, temp_key="T",
                            temp=0.0, fracs={"Y_C": 0.2}, n_solved=2,
                            n_requested=3, elapsed_s=calls[0]["elapsed_s"])
    assert calls[1]["temp"] == 10.0


def test_verbose_installs_the_printer(capsys):
    sweep_lines([{"T": 7.0}], [0.1], lambda v, c, x: FakePoint(v),
                verbose=True, mode="demo")
    out = capsys.readouterr().out
    assert "[1/1] demo T=7" in out
    assert "1/1 points" in out


def test_temperature_at_entropy_brackets_upward():
    """s(T) is monotone at fixed density, so the bracket is well posed; T_hi
    is doubled until the target is inside it."""
    T = temperature_at_entropy(lambda t: 0.05 * t, 6.0, T_hi=20.0)
    assert T == pytest.approx(120.0, abs=1e-3)


def test_an_unreachable_entropy_is_said_not_guessed():
    with pytest.raises(RuntimeError, match="unreachable"):
        temperature_at_entropy(lambda t: 0.001 * t, 50.0, T_cap=100.0)


# ---------------------------------------------------------------------------
# The bisected step through a threshold
# ---------------------------------------------------------------------------

def _threshold_solver(width, seen=None):
    """A solver that fails unless the step it was given is shorter than `width`.

    This is the shape of a real onset: the previous point's answer is a good
    seed only while the interval is small enough that the state has not
    changed character across it. `x0` here stands in for that seed and carries
    the value it came from.
    """
    def solve(value, conditions, x0):
        if seen is not None:
            seen.append(value)
        if x0 is None:                      # the first point of a line
            return FakePoint(value)
        if abs(value - x0) > width:
            return None
        return FakePoint(value)
    return solve


def test_a_missed_step_is_bisected_back_to_the_last_success():
    seen = []
    line = sweep_lines([{"T": 0.0}], [0.0, 1.0], _threshold_solver(0.3, seen),
                       warm_start=lambda p: p.value, max_bisect=4)[0]
    assert [p.value for p in line] == [0.0, 1.0]
    # The midpoints were solved as seeds and are not in the returned line.
    assert 0.5 in seen and 0.75 in seen


def test_bisection_is_off_by_default_so_nothing_pays_for_it():
    seen = []
    line = sweep_lines([{"T": 0.0}], [0.0, 1.0], _threshold_solver(0.3, seen),
                       warm_start=lambda p: p.value)[0]
    assert [p.value for p in line] == [0.0]
    assert seen == [0.0, 1.0]               # no midpoint was ever attempted


def test_a_step_that_cannot_be_walked_is_still_a_skip():
    """max_bisect bounds the work: an unreachable point stays unreachable."""
    line = sweep_lines([{"T": 0.0}], [0.0, 1.0],
                       _threshold_solver(1e-9), warm_start=lambda p: p.value,
                       max_bisect=3)[0]
    assert [p.value for p in line] == [0.0]


def test_the_solvers_own_error_survives_the_bisection():
    """With nothing left to try, the caller's exception is re-raised intact --
    not replaced by the driver's own."""
    def solve(value, conditions, x0):
        raise ValueError("the solver's own words")

    with pytest.raises(ValueError, match="the solver's own words"):
        sweep_lines([{"T": 0.0}], [0.1, 0.2], solve, skip_errors=False,
                    max_bisect=3)
