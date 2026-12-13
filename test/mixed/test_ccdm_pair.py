"""DID + CCDM: a hadronic phase paired with chiral colour-dielectric quark
matter.

The smoke test the CCDM adapter owes, in the shape `test_njl_pair.py` set. What
it pins is the phase-adapter contract seen from the engine's side:

  - a genuine coexistence window exists and the mixed solve converges on it,
    with `check_consistency=True` asserting mechanical equilibrium and the
    whole-mixture Euler identity (CLAUDE.md section 8) -- so a passing solve
    IS the contract check;
  - the adapter is a deterministic function of its arguments, which the
    finite-differenced mixed Jacobian requires;
  - COLOUR NEUTRALITY IS INVISIBLE to the engine, exactly as for NJL;
  - and the one thing no other adapter here has: a CHIRAL/DIELECTRIC BRANCH
    as well as a pattern. A phase is ONE (branch, pattern) -- the restored
    branch here, which is the one the largest-pressure choice the adapter
    used to make picked at every potential this window reaches (measured at
    (mu_B, mu_C) = (1450, -40), (1500, -60) at T = 0 and (1450, -30),
    (1600, -60) at T = 30 MeV) -- and it is reported as a field. Choosing
    between candidates is `eos.mixed.branches.branch_table`'s; the confined
    branch, whose pressure is identically zero, is a phase by name only.

RUNTIME: about 17 minutes. The pairing sector is off here (`csc=False`) and
the window is located ONCE in a module fixture, both for cost: every adapter call is a full internal Newton
solve, and `seed_cacheable=False` forbids the engine from memoizing the seed
across the residual -- correctly, since here the seed chooses the branch as
well as the gap root. The paired path is exercised at fixed potentials in
`test/ccdm/test_pairing_patterns.py` instead.
"""
import numpy as np
import pytest

from eos.ccdm import Parameters as CCDMParameters, SpeciesFlags as CCDMFlags
from eos.did import Parameters as DIDParameters, SpeciesFlags as DIDFlags
from eos.mixed.species import SpeciesFlags as MixedFlags
from eos.mixed import beta_eq_neutrinoless, locate_window, solve
from eos.mixed.adapters import ccdm_phase, did_phase

#: the engine's own section-4 flags, for a Phase-pair call
MU = MixedFlags(muons=True)
NO_MU = MixedFlags()

SPEC = beta_eq_neutrinoless()


@pytest.fixture(scope="module")
def did_ccdm():
    return (did_phase(DIDParameters.default(), DIDFlags(muons=True)),
            ccdm_phase(CCDMParameters.default(), CCDMFlags(csc=False),
                       branches=("restored",)))


@pytest.fixture(scope="module")
def window(did_ccdm):
    """Located once: every adapter call is an internal Newton solve."""
    return locate_window(did_ccdm, np.linspace(0.6, 2.6, 21), 0.0, SPEC,
                         T=0.0, species=MU, n_probe=8, refine="bisect")


def test_did_ccdm_has_a_window(window):
    assert window.exists, window.reason
    assert 0.6 < window.n_onset < window.n_offset <= 2.6


def test_did_ccdm_mixed_point_satisfies_the_invariants(did_ccdm, window):
    inside = 0.5 * (window.n_onset + window.n_offset)
    r = solve(did_ccdm, inside, 0.0, SPEC, T=0.0, species=MU, check_consistency=True)
    assert r.in_mixed_phase
    assert r.th_Q.densities["u"] > 0.0
    assert r.th_Q.mu_B == pytest.approx(r.mu_B, rel=1e-10)


def test_the_engine_never_sees_the_colour_potentials(did_ccdm, window):
    """They are the adapter's business, and are reported as fields."""
    inside = 0.5 * (window.n_onset + window.n_offset)
    r = solve(did_ccdm, inside, 0.0, SPEC, T=0.0, species=MU)
    assert "mu_3" in r.th_Q.fields and "mu_8" in r.th_Q.fields
    # unpaired: both pinned at zero, where n_3 and n_8 vanish identically
    assert r.th_Q.fields["mu_3"] == 0.0
    assert r.th_Q.fields["mu_8"] == 0.0


def test_the_branch_is_reported_and_is_deconfined(did_ccdm, window):
    """The field a mixed table needs in order to say what it found.

    The phase is the restored branch it was declared as, unpaired.
    """
    inside = 0.5 * (window.n_onset + window.n_offset)
    r = solve(did_ccdm, inside, 0.0, SPEC, T=0.0, species=MU)
    assert r.th_Q.fields["branch"] == "restored"
    assert r.th_Q.fields["pattern"] == "unpaired"
    assert 0.0 < r.th_Q.fields["chi_diel"] <= 1.0
    assert 0.0 <= r.th_Q.fields["phi_bar"] < 1.0


def test_the_ccdm_adapter_is_deterministic(did_ccdm):
    """Two identical calls are bit-equal: the mixed Jacobian is a finite
    difference, and an adapter that remembered its last trial point would
    corrupt it."""
    a = did_ccdm[1].thermo(1450.0, -40.0, 0.0, 0.0)
    b = did_ccdm[1].thermo(1450.0, -40.0, 0.0, 0.0)
    assert a.P == b.P and a.n_B == b.n_B and a.eps == b.eps


def test_the_ccdm_seed_is_not_cacheable(did_ccdm):
    """The seed chooses the chiral branch
    as well as the gap root, so caching it would change physics."""
    assert did_ccdm[1].seed_cacheable is False


def test_the_confined_branch_is_reachable_and_carries_no_pressure(did_ccdm):
    """Available on request, because it is what locates the onset."""
    confined = ccdm_phase(CCDMParameters.default(), CCDMFlags(csc=False),
                          branches=("confined",))
    th = confined.thermo(1300.0, -30.0, 0.0, 0.0)
    assert th.P == pytest.approx(0.0, abs=1e-6)
    assert th.n_B == pytest.approx(0.0, abs=1e-12)


# --- the finite-temperature window ------------------------------------------
# The plan's verification asks for one DID+CCDM window at T = 0 and one above
# it. This is the second. It is a separate fixture rather than a parametrised
# one because a window search is minutes of work and there is no reason for the
# T = 0 tests above to pay for this one.

@pytest.fixture(scope="module")
def hot_window(did_ccdm):
    # NOTE the argument order: the fourth positional is ETA, not T. T is a
    # keyword, and passing 30.0 where eta belongs raises rather than silently
    # solving the wrong thing -- which is the right behaviour and is how this
    # was caught.
    return locate_window(did_ccdm, np.linspace(0.6, 2.6, 21), 0.0, SPEC,
                         T=30.0, species=MU, n_probe=8, refine="bisect")


def test_did_ccdm_has_a_window_at_finite_temperature(hot_window):
    assert hot_window.exists, hot_window.reason
    assert 0.6 < hot_window.n_onset < hot_window.n_offset <= 2.6


def test_the_hot_mixed_point_satisfies_the_invariants(did_ccdm):
    """Including the entropy, which the T = 0 case cannot exercise at all.

    THE TWO DENSITIES ARE CHOSEN, NOT ARBITRARY, and the reason is a real
    limitation of this adapter recorded in docs/DEFERRED.md. At T = 30 MeV the
    CCDM phase does not converge at ANY enumerated branch for mu_B below about
    1400 MeV: the confined branch is excluded from the adapter's default
    enumeration (its pressure is identically zero, so it is the vacuum and not
    a state a hybrid construction wants returned), and below the quark onset
    there is nothing else. The adapter therefore RAISES there rather than
    returning a block, and any mixed iteration whose path wanders into that
    band stalls with "not making good progress" -- the residual cannot be
    evaluated, so the finite-differenced Jacobian is undefined.

    Measured at T = 30: n_B = 0.9, 1.1 and 2.0 solve; 1.3 through 1.8 do not.
    So this checks one point either side of the band rather than the window
    midpoint, which is inside it. At T = 0 the same midpoint solves, which is
    why the cold test above can use it.
    """
    for n_B in (1.1, 2.0):
        r = solve(did_ccdm, n_B, 0.0, SPEC, T=30.0, species=MU, check_consistency=True)
        assert r.in_mixed_phase
        assert r.th_Q.s > 0.0, "the whole point of a finite-temperature check"
        assert r.th_Q.densities["u"] > 0.0
        assert r.th_Q.mu_B == pytest.approx(r.mu_B, rel=1e-10)


def test_the_adapter_raises_below_the_quark_onset_rather_than_inventing(did_ccdm):
    """The behaviour behind the density choice above, pinned so a change to
    the branch enumeration is visible.

    Reporting a branch as missing is the specification's own instruction --
    "a branch that fails to converge must be reported as missing, never
    replaced" -- and it is what makes a fake phase boundary impossible. The
    cost is that the mixed engine meets an exception rather than a smooth
    boundary, which is the trade recorded in docs/DEFERRED.md.
    """
    with pytest.raises(RuntimeError, match="did not converge"):
        did_ccdm[1].thermo(1300.0, -30.0, 0.0, 30.0)
    # and just above the onset it is fine
    th = did_ccdm[1].thermo(1450.0, -30.0, 0.0, 30.0)
    assert th.n_B > 0.0 and th.P > 0.0
