"""The Maxwell construction a delivered table goes through.

`stable_branch` takes a cold beta-equilibrium branch that may loop and returns
the rows a star is made of. What is pinned: a branch with no loop comes back
untouched; across a loop the two coexisting states share one mu_B and one P,
and the plateau they bound satisfies Maxwell's equal-area rule; every row is
in density order with P non-decreasing; and a jump across a transition, whose
coexistence point was never solved, is refused rather than guessed.
"""
import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from eos.general.state import EOSTable_for_TOV, stable_branch


def looped_table(n):
    """A thermodynamically consistent cold EoS with two loops: P(n) is
    chosen, and eps follows from d(eps/n)/dn = P/n^2."""
    P = (100.0 * n ** 2 + 60.0 * np.tanh((n - 0.55) / 0.03)
         - 1800.0 * (n - 0.55) * np.exp(-((n - 0.55) / 0.08) ** 2))
    P = P - P.min() + 1.0
    eps = n * (940.0 + cumulative_trapezoid(P / n ** 2, n, initial=0.0))
    return P, eps


def test_a_branch_without_a_loop_is_returned_unchanged():
    n = np.linspace(0.1, 1.0, 50)
    P, eps = n ** 2, n * (940.0 + n)
    out = stable_branch(EOSTable_for_TOV(P=P[::-1], epsilon=eps[::-1],
                                         nB=n[::-1]))
    assert np.array_equal(out.nB, n) and np.array_equal(out.P, P)
    assert np.array_equal(out.epsilon, eps)


def test_a_loop_becomes_an_equal_area_plateau():
    n = np.linspace(0.1, 1.2, 3000)
    P, eps = looped_table(n)
    assert (np.diff(P) < 0).any()
    out = stable_branch(EOSTable_for_TOV(P=P, epsilon=eps, nB=n))
    dP = np.diff(out.P)
    assert (np.diff(out.nB) > 0).all() and (dP >= 0).all()
    plateaus = np.flatnonzero(dP == 0.0)
    assert len(plateaus) == 2
    mu = (out.P + out.epsilon) / out.nB
    for f in plateaus:
        assert mu[f + 1] == pytest.approx(mu[f], rel=1e-7)
        inside = (n >= out.nB[f]) & (n <= out.nB[f + 1])
        loop_area = np.trapezoid(P[inside] - out.P[f], 1.0 / n[inside])
        swing = np.trapezoid(np.abs(P[inside] - out.P[f]), 1.0 / n[inside])
        assert abs(loop_area) < 1e-3 * abs(swing)


def test_a_jump_across_the_transition_is_refused():
    """The dense branch stays below the dilute one until the dilute one ends:
    the crossing lies in rows the sweep never solved."""
    n = np.array([0.10, 0.15, 0.20, 0.22, 0.24, 0.30, 0.40])
    mu = np.array([900.0, 910.0, 920.0, 915.0, 910.0, 930.0, 950.0])
    P = np.array([1.0, 2.0, 3.0, 2.5, 2.0, 2.6, 3.4])
    with pytest.raises(ValueError, match="coexistence point"):
        stable_branch(EOSTable_for_TOV(P=P, epsilon=mu * n - P, nB=n))
