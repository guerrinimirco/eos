"""
The jitted and NumPy evaluations of the hadronic phase's self-consistency
residual must agree.

`eos.dd2.thermodynamics.self_consistency_residual` runs its per-species loop in
the Numba kernel `meson_sources_t0` at T = 0 and in the NumPy `baryon_kinetics`
path otherwise. Both are the same closed form, so at T = 0 they must agree to
machine precision — the NumPy path is the oracle when they do not. This is the
backend-parity gate CLAUDE.md §9 requires, driven end to end through a mixed
sweep, which is where the residual is actually hot.

The residual used to live in `eos/mixed/adapters.py` as a second
implementation of dd2's field equations; it is dd2's own self-consistency, so
dd2 owns it and the adapter calls it.
"""
import numpy as np
import pytest

import eos.dd2.thermodynamics as dd2_thermo
from eos.dd2 import Parameters, SpeciesFlags
from eos.mixed import (
    beta_eq_neutrinoless, locate_window, sweep, solve,
)
from eos.mixed.adapters import default_pair

#: DD2's saturation density; the grid below is written in units of it.
N_SAT = Parameters.default().n_sat
from eos.vmit.parameters import Parameters as VMITParameters


@pytest.fixture(scope="module")
def setup():
    par = Parameters.default()
    flags = SpeciesFlags(hyperons=False, muons=False)
    return default_pair(par, flags, VMITParameters.default())


@pytest.fixture
def numpy_path(monkeypatch):
    """Force the residual down its NumPy branch."""
    monkeypatch.setattr(dd2_thermo, "_NUMBA_OK", False)


# Densities a COLD start reaches. Deeper into the window the mixed solve needs
# the warm start a sweep provides — that is a property of the solve, not of the
# residual backend, and `test_sweep_agrees` covers the full window.
@pytest.mark.parametrize("n_B", [0.5, 0.6, 0.7])
def test_single_point_agrees(setup, monkeypatch, n_B):
    pair = setup
    spec = beta_eq_neutrinoless()
    jit = solve(pair, n_B, 0.0, spec, T=0.0)
    monkeypatch.setattr(dd2_thermo, "_NUMBA_OK", False)
    ref = solve(pair, n_B, 0.0, spec, T=0.0)

    assert jit.P == pytest.approx(ref.P, rel=1e-10)
    assert jit.eps == pytest.approx(ref.eps, rel=1e-10)
    assert jit.chi == pytest.approx(ref.chi, abs=1e-10)
    assert jit.mu_B == pytest.approx(ref.mu_B, rel=1e-10)


def test_sweep_agrees(setup, monkeypatch):
    pair = setup
    spec = beta_eq_neutrinoless()
    grid = np.linspace(0.1 * N_SAT, 12.0 * N_SAT, 120)
    window = locate_window(pair, grid, 0.0, spec, T=0.0)
    assert window.exists
    inside = grid[(grid >= window.n_onset) & (grid <= window.n_offset)]

    jit = sweep(pair, inside, 0.0, spec, T=0.0)
    monkeypatch.setattr(dd2_thermo, "_NUMBA_OK", False)
    ref = sweep(pair, inside, 0.0, spec, T=0.0)

    assert len(jit) == len(ref)
    for a, b in zip(jit, ref):
        assert a.n_B == pytest.approx(b.n_B)
        assert a.P == pytest.approx(b.P, rel=1e-9)
        assert a.eps == pytest.approx(b.eps, rel=1e-9)
        assert a.chi == pytest.approx(b.chi, abs=1e-9)


def test_finite_T_uses_numpy_path(setup):
    """T > 0 has no jitted branch (the JEL integrals do not trace), so it must
    still solve — this guards the branch condition itself, not the numbers."""
    pair = setup
    r = solve(pair, 0.7, 0.0, beta_eq_neutrinoless(), T=20.0)
    assert r.converged and r.P > 0.0 and r.s > 0.0
