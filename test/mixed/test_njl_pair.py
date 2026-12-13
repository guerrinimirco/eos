"""DID + NJL: a hadronic phase paired with three-flavour NJL quark matter.

The smoke test the NJL adapter owes. What it pins is the phase-adapter
contract seen from the engine's side:

  - a genuine coexistence window exists and the mixed solve converges on it,
    with `check_consistency=True` asserting mechanical equilibrium and the
    whole-mixture Euler identity (CLAUDE.md section 8) -- so a passing solve
    IS the contract check;
  - the adapter is a deterministic function of its arguments, which the
    finite-differenced mixed Jacobian requires;
  - COLOUR NEUTRALITY IS INVISIBLE to the engine. mu_3 and mu_8 are not
    conserved charges of the mixed system -- no hadronic phase carries them
    and there is nothing across the interface for them to equilibrate with --
    so the adapter closes them inside and reports them as fields.

The pairing sector is off here (`csc=False`), and the window is located ONCE
in a module fixture. Both are about cost: unlike vMIT or alphabag, whose
thermodynamics is explicit in mu, this adapter runs a full internal Newton
solve per call (~0.15 s unpaired), and `seed_cacheable=False` forbids the
engine from memoizing the seed across the residual -- correctly, since the
seed chooses the chiral branch. A paired window would be minutes; the paired
adapter path is exercised at fixed potentials in
`test/njl/test_pairing_patterns.py` instead.
"""
import numpy as np
import pytest

from eos.did import Parameters as DIDParameters, SpeciesFlags as DIDFlags
from eos.mixed.species import SpeciesFlags as MixedFlags
from eos.mixed import beta_eq_neutrinoless, locate_window, solve
from eos.mixed.adapters import did_phase, njl_phase
from eos.njl import Parameters as NJLParameters, SpeciesFlags as NJLFlags

#: the engine's own section-4 flags, for a Phase-pair call
MU = MixedFlags(muons=True)
NO_MU = MixedFlags()

SPEC = beta_eq_neutrinoless()


@pytest.fixture(scope="module")
def did_njl():
    return (did_phase(DIDParameters.default(), DIDFlags(muons=True)),
            njl_phase(NJLParameters.default(), NJLFlags(csc=False)))


#: A density inside the coexistence window, so the tests that are ABOUT the
#: adapter rather than about the window do not each pay for a window search.
INSIDE = 0.9


@pytest.fixture(scope="module")
def window(did_njl):
    """Located once: every adapter call is an internal Newton solve."""
    return locate_window(did_njl, np.linspace(0.5, 2.0, 16), 0.0, SPEC,
                         species=MU, n_probe=8, refine="bisect")


def test_did_njl_has_a_window(window):
    assert window.exists, window.reason
    assert 0.5 < window.n_onset < INSIDE < window.n_offset < 2.0


def test_did_njl_mixed_point_satisfies_the_invariants(did_njl):
    r = solve(did_njl, INSIDE, 0.0, SPEC, species=MU, check_consistency=True)
    assert r.in_mixed_phase
    assert r.th_Q.densities["u"] > 0.0
    assert r.th_Q.mu_B == pytest.approx(r.mu_B, rel=1e-10)


def test_the_engine_never_sees_the_colour_potentials(did_njl):
    """They are the adapter's business, and are reported as fields."""
    r = solve(did_njl, INSIDE, 0.0, SPEC, species=MU)
    assert "mu_3" in r.th_Q.fields and "mu_8" in r.th_Q.fields
    # unpaired: both pinned at zero, where n_3 and n_8 vanish identically
    assert r.th_Q.fields["mu_3"] == 0.0
    assert r.th_Q.fields["mu_8"] == 0.0


def test_the_njl_adapter_is_deterministic(did_njl):
    """Two identical calls are bit-equal: the mixed Jacobian is a finite
    difference, and an adapter that remembered its last trial point would
    corrupt it."""
    a = did_njl[1].thermo(1450.0, -40.0, 0.0, 0.0)
    b = did_njl[1].thermo(1450.0, -40.0, 0.0, 0.0)
    assert a.P == b.P and a.n_B == b.n_B and a.eps == b.eps


def test_the_njl_seed_is_not_cacheable(did_njl):
    """For a branch-declared adapter the seed CHOOSES the root,
    so caching it would change physics rather than speed."""
    assert did_njl[1].seed_cacheable is False
    assert did_njl[1].potential_kind == "physical"


def test_the_pairing_survives_a_temperature(did_njl):
    """One mixed solve at T > 0, inside the cold window.

    A full finite-temperature window search is not run here for the cost
    reason in the module docstring; what this pins is that nothing in the
    adapter is a T = 0 special case.
    """
    r = solve(did_njl, INSIDE, 0.0, SPEC, T=20.0, species=MU, check_consistency=True)
    assert r.th_Q.s > 0.0
    assert r.th_Q.mu_B == pytest.approx(r.mu_B, rel=1e-10)
