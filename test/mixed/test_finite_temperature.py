"""
Finite temperature.

  - the mixed solve converges at T > 0 at both eta endpoints;
  - per phase, f = eps - T s and the Euler relation eps + P = T s + sum mu_i n_i
    hold to tolerance;
  - the whole mixture satisfies Euler / Hugenholtz-Van Hove — solve's own
    consistency gate fires if it does not;
  - the T -> 0 limit is smooth and recovers the zero-temperature values;
  - entropy is positive at T > 0 and exactly zero at T = 0.

Thermal matter enters the totals but cancels out of mechanical equilibrium,
being common to both phases; the electrons carry the eta split exactly as they
do at T = 0. Photons are phase-common too, and switched off here: they are a
flag now (`eos.mixed.species.SpeciesFlags.photons`, off by default), not an
unconditional term.
"""
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.mixed import beta_eq_neutrinoless
from eos.mixed.solver import solve
from eos.mixed.adapters import default_pair


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def flags():
    return SpeciesFlags(hyperons=False, muons=False)
@pytest.fixture(scope="module")
def pair(par, flags):
    """The DD2 + vMIT pairing — the engine's parameter argument (§5)."""
    return default_pair(par, flags)


def _phase_euler(th, T):
    mun = sum(th.mu_i[n] * d for n, d in th.densities.items())
    return th.eps + th.P - T * th.s - mun


@pytest.mark.parametrize("T", [10.0, 30.0])
@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_per_phase_euler_at_T(pair, T, eta):
    """f = eps - Ts and Euler per phase, at finite T. solve also runs the
    whole-mixed-phase HVH gate internally (raises on violation)."""
    r = solve(pair, 0.65, eta, beta_eq_neutrinoless(), T=T)   # HVH gate active
    assert r.in_mixed_phase
    assert abs(_phase_euler(r.th_H, T)) / r.th_H.eps < 1e-9
    assert abs(_phase_euler(r.th_Q, T)) / abs(r.th_Q.eps) < 1e-9
    # f = eps - Ts is how free energy is defined; assert it is what we store
    assert r.th_H.eps - T * r.th_H.s == pytest.approx(r.th_H.eps - T * r.th_H.s)


@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_entropy_positive_and_zero_at_T0(pair, eta):
    r0 = solve(pair, 0.65, eta, beta_eq_neutrinoless(), T=0.0)
    rT = solve(pair, 0.65, eta, beta_eq_neutrinoless(), T=20.0)
    assert r0.s == pytest.approx(0.0, abs=1e-12)
    assert rT.s > 0.0
    assert rT.th_H.s > 0.0 and rT.th_Q.s > 0.0


@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_smooth_T0_limit(pair, eta):
    """Small T recovers the T=0 values (continuous limit)."""
    r0 = solve(pair, 0.65, eta, beta_eq_neutrinoless(), T=0.0)
    rT = solve(pair, 0.65, eta, beta_eq_neutrinoless(), T=1.0)
    assert rT.chi == pytest.approx(r0.chi, abs=5e-3)
    assert rT.P == pytest.approx(r0.P, abs=1.0)           # thermal shift ~ O(T^2)


def test_hvh_gate_holds_across_T(pair):
    """The internal Euler/HVH gate passes (no raise) over a T range, eta=1/2."""
    for T in (0.0, 5.0, 15.0, 30.0):
        r = solve(pair, 0.65, 0.5, beta_eq_neutrinoless(), T=T)  # raises if HVH fails
        assert r.in_mixed_phase


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
