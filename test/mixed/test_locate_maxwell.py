"""The eta = 1 Maxwell branch crossing, on two pairing patterns of `eos.njl`.

`locate_maxwell` needs no mixed system: each phase is separately neutralized
against its own leptons and the crossing of the TOTAL pressures in mu_B is the
transition.
"""
import numpy as np
import pytest

from eos.mixed.adapters import njl_phase
from eos.mixed.boundaries import locate_maxwell
from eos.njl import Parameters as NJLParameters, SpeciesFlags as NJLFlags

#: The 2SC -> CFL window of `eos.njl`'s `rg_njl1` set at T = 0, beta
#: equilibrium, electrons only. Not an author number: measured on
#: python.org 3.14.2 / numpy 2.3.5 by hand from the model's own two held-pattern
#: branches -- 23 solves of each over n_B = 0.40..0.95, the P(mu_B) crossing
#: read off by linear interpolation -- so it carries that sweep's resolution and
#: is checked no tighter. For orientation, the published transition of this
#: parameter set (Kunkel et al., and the MUSES module's own slices) is
#: mu_B = 1380.3 MeV with n_B 0.595 -> 0.749 fm^-3.
NJL_WINDOW = (1369.9, 163.4, 0.583, 0.736)


def _njl_pattern_pair():
    """The two branches as held-pattern phases, low density first.

    Holding the pattern is what makes each of these a BRANCH rather than the
    model's own enumerated answer: `njl_phase` with the enumeration left open
    re-picks the winner at every call, which is a step in mu_B, and a step is
    not a branch to construct between.
    """
    par = NJLParameters.named("rg_njl1")
    flags = NJLFlags(csc=True, muons=False)
    two = njl_phase(par, flags, patterns=("2SC",), backend="fast")
    cfl = njl_phase(par, flags, patterns=("CFL",), backend="fast")
    return (lambda mu_B, mu_C: two.thermo(mu_B, mu_C, 0.0, 0.0),
            lambda mu_B, mu_C: cfl.thermo(mu_B, mu_C, 0.0, 0.0))


@pytest.mark.slow
def test_maxwell_finds_a_phase_that_neutralizes_without_leptons():
    """CFL touches neutrality rather than crossing it, and is still located.

    Colour-flavour locking forces n_u = n_d = n_s, so n_C = 0 at EVERY mu_C:
    the neutrality residual is -n_e(-mu_C) <= 0 throughout and reaches zero
    only at mu_C = 0, with no electrons. A locator that only brackets sign
    changes reports such a branch as non-existent and the transition as absent
    -- which is what this one did, until `neutral_phase` learned to accept a
    root it touches.
    """
    mu_ref, P_ref, n_lo_ref, n_hi_ref = NJL_WINDOW
    lo, hi = _njl_pattern_pair()
    m = locate_maxwell(lo, hi, np.linspace(1300.0, 1460.0, 9), T=0.0,
                       muons=False, labels=("NJL-2SC", "NJL-CFL"))
    assert m.exists, "no crossing found on a grid that brackets one"
    assert m.g == pytest.approx(mu_ref, rel=1e-2)          # 1%, sweep-limited
    assert m.mu_B_lo == m.mu_B_hi == m.g                   # the beta closure
    assert m.P == pytest.approx(P_ref, rel=2e-2)
    assert m.n_B_lo == pytest.approx(n_lo_ref, rel=3e-2)   # 3%, sweep-limited
    assert m.n_B_hi == pytest.approx(n_hi_ref, rel=3e-2)
    assert m.n_B_hi > m.n_B_lo
    assert m.branches == ("NJL-2SC", "NJL-CFL")
    # The high branch is the self-neutral one: it neutralizes at mu_C = 0, so
    # its own electron potential is zero, while 2SC needs a real one.
    assert m.mu_e_hi == pytest.approx(0.0, abs=1.0)
    assert m.mu_e_lo > 100.0
