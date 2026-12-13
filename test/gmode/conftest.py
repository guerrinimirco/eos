"""Shared fixtures for the g-mode tests.

Building a DD2 background means a beta-equilibrium sweep plus a frozen sound
speed at every density, so it is built once per session and reused.
"""
import numpy as np
import pytest

from eos.dd2.parameters import Parameters
from eos.dd2.species import SpeciesFlags
from eos.astro.gmode.background import with_crust
from eos.astro.gmode.verify.run_full_check import dd2_table, dd2_frozen_cs2
from eos.astro.tov.crust import have_crust
from eos.general.state import EOSTable_for_TOV


@pytest.fixture(scope="session")
def dd2_par():
    return Parameters.default()


@pytest.fixture(scope="session")
def dd2_flags():
    return SpeciesFlags(muons=True)


@pytest.fixture(scope="session")
def dd2_frozen():
    """The DD2 frozen sound speed, as a callable, for the sound-speed tests."""
    return dd2_frozen_cs2


@pytest.fixture(scope="session")
def dd2_eos(dd2_par, dd2_flags):
    """(EOSTable_for_gmode, cs2_eq, cs2_ad, n_B, Y_p) for cold DD2 npemu matter.

    Built through `dd2_table`, the producer side of the contract in
    `eos.general.sound_speeds`. Both sound speeds are computed the same way --
    proper central differences on re-solved states, with the neutralising
    leptons included in both -- so that their difference is the composition
    effect and not a mismatch of conventions.

    The two loose sound-speed arrays are still returned alongside the table so
    that the tests can exercise `build_background`'s three-argument form as
    well as the contract form.
    """
    core, n_B, Y_p = dd2_table(dd2_par, dd2_flags)
    # The g-mode background needs a crust: the mode's outer turning point sits
    # in it, so a core-only background is not the same problem. Without the
    # table there is nothing to test, and that must SKIP rather than error --
    # a fresh clone carries no crust data.
    if not have_crust("BPS"):
        pytest.skip("BPS crust table not found; set $EOS_CRUST_DIR to supply it")
    full = with_crust(core, crust="BPS", n_transition=0.08)
    return full, full.cs2_equilibrium, full.cs2_frozen, n_B, Y_p


@pytest.fixture(scope="session")
def polytrope():
    """A Gamma = 2 polytrope, as a background with no composition at all.

    Returns (eos, cs2). Because it has one sound speed, N^2 vanishes and it must
    support no g-mode -- the sharpest available null test.
    """
    eps = np.logspace(np.log10(0.5), np.log10(4000.0), 1500)
    P = 2.0e-4 * eps**2
    eos = EOSTable_for_TOV(P=P, epsilon=eps, nB=eps / 939.0)
    return eos, np.gradient(P, eps)
