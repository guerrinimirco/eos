"""Phase boundaries by the fixed-chi solve: chi imposed, n_B unknown.

The same residual as solve with one slot swapped, so chi = 0 returns
n_onset and chi = 1 returns n_offset in one solve each, exactly — the scan of
`locate_window` decides WHICH root, the exact solve decides WHERE.
These tests pin:

  - the exact boundary is a genuine chi crossing: re-solving the NORMAL
    system at the exact onset density returns chi = 0 to round-off, far
    below the scan's half-grid-spacing resolution;
  - exact and bisected boundaries agree to the scan tolerance, at both eta
    endpoints and in between;
  - the offset solve is seeded from the converged onset and converges
    (the onset vector is the best predictor across the
    window);
  - the slot swap is loud about malformed contexts.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.mixed import (
    beta_eq_neutrinoless, fixed_YC, locate_window, solve_fixed_chi,
    solve,
)
from eos.mixed.solver import build_mixed_ctx, mixed_slots
from eos.mixed.adapters import default_pair

PAR = Parameters.default()
FLAGS = SpeciesFlags(muons=True)
#: The pairing — the engine's parameter argument (CLAUDE.md section 5).
PAIR = default_pair(PAR, FLAGS)
GRID = np.linspace(0.05, 1.5, 80)
TOL = 0.5 * float(np.min(np.diff(GRID)))          # the scan's own resolution
SPEC = beta_eq_neutrinoless()


@pytest.fixture(scope="module", params=[0.0, 0.5, 1.0])
def windows(request):
    """(eta, bisected window, exact window) for one eta."""
    eta = request.param
    bisected = locate_window(PAIR, GRID, eta, SPEC)
    exact = locate_window(PAIR, GRID, eta, SPEC, refine="exact")
    return eta, bisected, exact


def test_exact_agrees_with_bisected_to_scan_tolerance(windows):
    eta, bisected, exact = windows
    assert exact.exists
    assert abs(exact.n_onset - bisected.n_onset) <= TOL + 1e-12
    assert abs(exact.n_offset - bisected.n_offset) <= TOL + 1e-12


def test_exact_boundaries_carry_their_states(windows):
    """refine="exact" returns the converged boundary solves themselves."""
    eta, _, exact = windows
    assert exact.onset_state is not None
    assert exact.offset_state is not None
    assert exact.onset_state.chi == 0.0            # imposed, not solved
    assert exact.offset_state.chi == 1.0
    assert exact.onset_state.n_B == exact.n_onset
    assert exact.offset_state.n_B == exact.n_offset


def test_exact_onset_is_a_chi_crossing_not_an_estimate(windows):
    """The normal solve AT the exact onset density returns chi = 0 to
    round-off — the number is the crossing itself, with no grid resolution
    in it."""
    eta, _, exact = windows
    r = solve(PAIR, exact.n_onset, eta, SPEC, check_consistency=False)
    assert abs(r.chi) < 1e-8, (
        f"chi = {r.chi:.3e} at the reported onset: the boundary is an "
        f"estimate, not a root")


def test_offset_seeded_from_onset(windows):
    """The converged onset vector, with the density slot
    moved to the scan's offset estimate, converges on the offset."""
    eta, bisected, exact = windows
    slots = mixed_slots(SPEC, eta, PAIR, fixed_chi=True)
    filled = dict(exact.onset_state.potentials, n_B=bisected.n_offset)
    hi_probe = max((p for p in exact.probes if p.in_mixed_phase),
                   key=lambda p: p.n_B)
    r = solve_fixed_chi(PAIR, 1.0, eta, SPEC, n_B0=hi_probe.th_H.n_B,
                        x0=[filled[name] for name in slots])
    assert r.n_B == pytest.approx(exact.n_offset, rel=1e-8)


def test_fixed_yc_window_refines_too():
    """The slot swap is regime-derived, so an unnamed combination — here
    fixed Y_C with neutralizing leptons — needs no new code."""
    spec = fixed_YC(0.3, leptons=True)
    exact = locate_window(PAIR, GRID, 0.0, spec, refine="exact")
    assert exact.exists
    assert exact.onset_state is not None
    r = solve(PAIR, exact.n_onset, 0.0, spec, check_consistency=False)
    assert abs(r.chi) < 1e-8


def test_malformed_fixed_chi_calls_raise():
    with pytest.raises(ValueError, match="n_B0"):
        solve_fixed_chi(PAIR, 0.0, 0.0, SPEC)
    with pytest.raises(ValueError, match="exactly one"):
        build_mixed_ctx(SPEC, 0.0, 0.6, PAIR, chi=0.5)
    with pytest.raises(ValueError, match="exactly one"):
        build_mixed_ctx(SPEC, 0.0, None, PAIR)
    with pytest.raises(ValueError, match="refine"):
        locate_window(PAIR, GRID, 0.0, SPEC, refine="no_such_mode")
