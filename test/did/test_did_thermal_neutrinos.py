"""`thermal_neutrinos` carries the flavours the composition does not track.

CLAUDE.md section 4 defines the flag by what it does NOT cover, so the count
follows the mode: three flavours where every neutrino is free-streaming, two
under `beta_eq_neutrino_trapped`, where nu_e is already carried at its own
mu_nue. The combination is meaningful and must not raise.

The gas carries no conserved charge and enters no row of the residual, so
switching it on moves eps, P and s by exactly N_nu times the single-flavour
mu = 0 gas and leaves the solved state alone. That is what makes the count
readable off a difference.
"""
import pytest

from eos.did import Parameters, SpeciesFlags
from eos.did.api import eos_point
from eos.did.thermodynamics import G_NU
from eos.general.thermodynamics_leptons import neutrino_thermo

N_B = 0.3
T = 20.0


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def _point(par, flag, **conditions):
    result = eos_point(par, species=SpeciesFlags(thermal_neutrinos=flag),
                       n_B=N_B, T=T, **conditions)
    assert result.ok, result.message
    return result.point


@pytest.mark.parametrize("n_flavours,mode,conditions", [
    (3.0, "beta_eq_neutrinoless", {}),
    (2.0, "beta_eq_neutrino_trapped", {"Y_Le": 0.4}),
])
def test_the_gas_carries_the_untracked_flavours(par, n_flavours, mode,
                                                conditions):
    off = _point(par, False, mode=mode, **conditions)
    on = _point(par, True, mode=mode, **conditions)
    gas = neutrino_thermo(0.0, T)

    assert on.P - off.P == pytest.approx(n_flavours * gas.P * G_NU, rel=1e-10)
    assert on.eps - off.eps == pytest.approx(n_flavours * gas.e * G_NU,
                                             rel=1e-10)
    assert on.s - off.s == pytest.approx(n_flavours * gas.s * G_NU, rel=1e-10)


def test_the_trapped_mode_does_not_raise_on_the_flag(par):
    """It used to. The flag means the flavours the mode leaves untracked, and
    under trapping that is the muon and tau families -- free-streaming, and
    carrying no lepton number the mode constrains."""
    result = eos_point(par, "beta_eq_neutrino_trapped",
                       SpeciesFlags(thermal_neutrinos=True),
                       n_B=N_B, T=T, Y_Le=0.4)
    assert result.ok, result.message
