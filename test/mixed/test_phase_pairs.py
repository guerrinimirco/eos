"""The generalized pairings: any two declared `Phase`s drive the one engine.

What these tests pin, per pairing:

  - the mixed system converges on a genuine coexistence state, and with
    `check_consistency=True` that solve itself asserts mechanical equilibrium
    and the whole-mixture Euler identity (CLAUDE.md section 8) — so a passing
    solve IS the adapter-contract check;
  - the adapters are deterministic: two identical calls are bit-equal;
  - unsupported regimes raise BEFORE any solve, naming the phase (ZL and a
    globally-conserved strangeness; a pairing without a capability);
  - the DD2+vMIT front door and an explicit default pair are the same floats
    (the compatibility contract of the `phases=` keyword).
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.mixed.species import SpeciesFlags as MixedFlags
from eos.mixed import (
    beta_eq_neutrinoless, fixed_YC_YS, locate_window, solve,
    sound_speed_frozen,
)
from eos.mixed.adapters import (
    alphabag_phase, dd2_phase, default_pair, sfho_phase, vmit_phase, zl_phase,
)

#: the engine's own section-4 flags, for a Phase-pair call
MU = MixedFlags(muons=True)
NO_MU = MixedFlags()

PAR = Parameters.default()
FLAGS = SpeciesFlags(muons=True)
SPEC = beta_eq_neutrinoless()
#: The DD2 + vMIT pairing — one pairing among the shipped ones, and the
#: engine's parameter argument like any other (CLAUDE.md section 5).
PAIR = default_pair(PAR, FLAGS)


# ---------------------------------------------------------------------------
# dd2 + alphabag — a different quark model under the DD2 hadronic phase
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dd2_alphabag():
    return (dd2_phase(PAR, FLAGS), alphabag_phase())


def test_dd2_alphabag_has_a_window(dd2_alphabag):
    w = locate_window(dd2_alphabag, np.linspace(0.05, 1.5, 80), 0.0, SPEC, species=MU)
    assert w.exists, w.reason
    assert 0.1 < w.n_onset < w.n_offset < 1.5


def test_dd2_alphabag_mixed_point_satisfies_the_invariants(dd2_alphabag):
    """check_consistency=True asserts mechanical equilibrium and the Euler
    identity on the solved state — the sharpest single check on a pairing."""
    r = solve(dd2_alphabag, 0.5, 0.0, SPEC, species=MU, check_consistency=True)
    assert r.in_mixed_phase
    assert r.th_Q.densities["u"] > 0.0
    # the alphabag block reports the same conserved-charge decomposition
    assert r.th_Q.mu_B == pytest.approx(r.mu_B, rel=1e-10)


def test_pairings_are_deterministic(dd2_alphabag):
    a = solve(dd2_alphabag, 0.5, 0.0, SPEC, species=MU, check_consistency=False)
    b = solve(dd2_alphabag, 0.5, 0.0, SPEC, species=MU, check_consistency=False)
    assert a.P == b.P and a.chi == b.chi and a.eps == b.eps


def test_dd2_alphabag_frozen_raises_naming_the_phase(dd2_alphabag):
    """alphabag has no thermo-at-given-densities surface, so the
    frozen-composition sound speed raises naming it — never a silent skip."""
    r = solve(dd2_alphabag, 0.5, 0.0, SPEC, species=MU, check_consistency=False)
    with pytest.raises(NotImplementedError, match="alphaBag"):
        sound_speed_frozen(dd2_alphabag, r, species=MU)


# ---------------------------------------------------------------------------
# zl + vmit — a different hadronic model under the vMIT quark phase
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def zl_vmit():
    return (zl_phase(), vmit_phase())


def test_zl_vmit_mixed_point_converges(zl_vmit):
    r = solve(zl_vmit, 0.7, 0.0, SPEC, species=MU, check_consistency=True)
    assert r.in_mixed_phase
    assert set(r.th_H.densities) == {"p", "n"}


def test_zl_vmit_frozen_sound_speed_is_finite(zl_vmit):
    """Both phases carry frozen_thermo, so c_ad^2 exists for this pairing."""
    r = solve(zl_vmit, 0.7, 0.0, SPEC, species=MU, check_consistency=False)
    cs2 = sound_speed_frozen(zl_vmit, r, species=MU)
    assert np.isfinite(cs2) and 0.0 < cs2 < 1.0


def test_zl_global_strangeness_raises_by_name(zl_vmit):
    with pytest.raises(NotImplementedError, match="ZL"):
        solve(zl_vmit, 0.6, 0.0, fixed_YC_YS(0.3, 0.0, leptons=True), species=MU)


# ---------------------------------------------------------------------------
# sfho + vmit — the second RMF hadronic phase
# ---------------------------------------------------------------------------

def test_sfho_vmit_crosses_the_transition():
    from eos.sfho.parameters import Parameters as SFHoParameters
    from eos.sfho.species import SpeciesFlags as SFHoFlags

    pair = (sfho_phase(SFHoParameters.named("SFHo_2fam_phi"), SFHoFlags()),
            vmit_phase())
    lo = solve(pair, 0.7, 0.0, SPEC, species=NO_MU, check_consistency=False)
    hi = solve(pair, 0.9, 0.0, SPEC, species=NO_MU, check_consistency=False)
    assert lo.chi < 0.0 < hi.chi, (lo.chi, hi.chi)   # the onset lies between


# ---------------------------------------------------------------------------
# the pairing IS the parameter argument
# ---------------------------------------------------------------------------

def test_the_named_constructor_is_not_a_second_route():
    """`default_pair` builds the same object the factories do, by hand.

    It is a convenience for one pairing, not a privileged signature: the two
    pairs go into the same argument and give the same floats. That is the
    whole of what DD2 + vMIT being "the default" now means.
    """
    a = solve(default_pair(PAR, FLAGS), 0.6, 0.5, SPEC, species=MU,
              check_consistency=False)
    b = solve((dd2_phase(PAR, FLAGS), vmit_phase()), 0.6, 0.5, SPEC,
              species=MU, check_consistency=False)
    assert (a.P, a.eps, a.chi, a.mu_B) == (b.P, b.eps, b.chi, b.mu_B)


def test_a_missing_pairing_says_what_to_pass():
    """There is no model the engine falls back on: without a pairing it has no
    parameters at all, and says so naming what to pass."""
    with pytest.raises(ValueError, match=r"phases=\(Phase, Phase\)"):
        solve(None, 0.6, 0.0, SPEC)


def test_locate_windows_finds_the_single_dd2_vmit_window():
    """The multi-window loop reduces to [locate_window] where one transition
    exists, and its second search finds nothing above the offset."""
    from eos.mixed import locate_windows

    grid = np.linspace(0.05, 1.5, 80)
    ws = locate_windows(PAIR, grid, 0.0, SPEC)
    assert len(ws) == 1
    single = ws[0]
    assert single.exists
    assert 0.4 < single.n_onset < single.n_offset < 1.2
