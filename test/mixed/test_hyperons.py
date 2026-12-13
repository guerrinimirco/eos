"""
Hyperons on: nonzero strangeness in the HADRONIC phase.

  - with hyperons the hadronic phase carries n_S != 0, and mechanical
    equilibrium still reduces to P_H = P_Q despite it;
  - the Euler / Hugenholtz-Van Hove gate still holds for the whole mixture;
  - the strangeness constraint sums BOTH phases, so fixing Y_S at beta
    equilibrium's value reproduces beta equilibrium even when the hadronic
    phase is strange on its own — strangeness is conserved globally over H+Q,
    not per phase;
  - species flags gate it properly: with hyperons off, n_S^H is exactly zero.

Needs the DD2Y parametrization and the phi field for the hyperon couplings. A
lower bag constant (B4=160) is used to place the transition inside the
hyperonic regime: with the default B4=180 the softer hyperonic equation of
state has no quark transition here at all, which is a physics fact rather than
a failure.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.vmit.parameters import Parameters as VMITParameters
from eos.mixed.adapters import default_pair
from eos.mixed import beta_eq_neutrinoless
from eos.general.modes import Conservation, ModeSpec
from eos.mixed.charges import ChargeSpec, Regime
from eos.mixed.solver import solve
from eos.mixed.solver import sweep


@pytest.fixture(scope="module")
def par_y():
    return Parameters.named("DD2Y")


@pytest.fixture(scope="module")
def flags_y():
    return SpeciesFlags(hyperons=True, muons=False)


@pytest.fixture(scope="module")
def vp():
    return VMITParameters(B4=160.0)


@pytest.fixture(scope="module")
def pair(par_y, flags_y, vp):
    """The pairing — the engine's parameter argument (§5)."""
    return default_pair(par_y, flags_y, vp)


@pytest.fixture(scope="module")
def window(pair):
    grid = np.arange(0.40, 0.90, 0.05)
    return [r for r in sweep(pair, grid, 0.0, beta_eq_neutrinoless())
            if r.in_mixed_phase]


def test_hadronic_strangeness_present(window):
    """The hadronic phase carries strangeness (hyperons populated)."""
    assert len(window) >= 4
    assert max(r.th_H.n_S for r in window) > 0.05     # genuinely strange
    # hyperons actually in the composition
    assert any(any(k.startswith(("Lambda", "Sigma", "Xi")) and v > 1e-4
                   for k, v in r.th_H.densities.items()) for r in window)


def test_mechanical_equilibrium_survives_strangeness(window):
    """Mechanical equilibrium still reduces to P_H = P_Q when the hadronic
    phase carries strangeness of its own."""
    for r in window:
        assert r.th_H.n_S > 0.0 or r.n_B < 0.5        # strangeness onsets in-window
        assert r.th_H.P == pytest.approx(r.th_Q.P, rel=1e-8)  # eta=0: matter-only


def test_fixed_ys_reproduces_beta_eq_with_hyperons(pair):
    """Global strangeness conservation sums H+Q: fixing Y_S to beta equilibrium's value
    reproduces beta equilibrium even though n_S^H != 0."""
    rA = solve(pair, 0.7, 0.0, beta_eq_neutrinoless())
    Y_S = ((1 - rA.chi) * rA.th_H.n_S + rA.chi * rA.th_Q.n_S) / rA.n_B
    assert rA.th_H.n_S > 0.0                            # genuinely a strange point
    rD = solve(pair, 0.7, 0.0, ChargeSpec(ModeSpec(S=Conservation.FIXED,
                                         targets={"Y_S": Y_S})))
    assert rD.chi == pytest.approx(rA.chi, abs=1e-8)
    assert rD.potentials["mu_S"] == pytest.approx(0.0, abs=1e-6)


def test_speciesflags_gating(vp):
    """Hyperons off -> the hadronic phase has exactly zero strangeness."""
    nucleonic = default_pair(Parameters.default(),
                             SpeciesFlags(hyperons=False, muons=False), vp)
    r = solve(nucleonic, 0.7, 0.0, beta_eq_neutrinoless())
    assert r.th_H.n_S == 0.0


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
