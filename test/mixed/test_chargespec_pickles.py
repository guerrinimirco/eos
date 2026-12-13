"""A ChargeSpec has to survive being sent to a worker process.

CLAUDE.md section 6 requires model objects to be picklable so multiprocessing
and MPI work -- a parameter sweep hands one to every worker. `ChargeSpec` normalises its `targets` to a `mappingproxy` to make the
frozen dataclass genuinely immutable, and a mappingproxy cannot be pickled --
so the two requirements have to be reconciled rather than traded off.
"""
import pickle

import pytest

from eos.general.modes import Conservation, ModeSpec
from eos.mixed import (
    ChargeSpec, Regime, beta_eq_neutrinoless, beta_eq_neutrino_trapped,
    fixed_YC, fixed_YC_YS,
)
from eos.mixed.charges import Locality

MODES = [
    beta_eq_neutrinoless(),
    beta_eq_neutrino_trapped(0.4),
    fixed_YC(0.3, leptons=False),
    fixed_YC(0.3, leptons=True),
    fixed_YC_YS(0.3, 0.1, leptons=True),
]


@pytest.mark.parametrize("spec", MODES, ids=lambda s: f"{s.C.name}-{s.S.name}")
def test_round_trip_preserves_the_mode(spec):
    back = pickle.loads(pickle.dumps(spec))
    assert back == spec
    assert (back.B, back.C, back.S, back.L_e) == (spec.B, spec.C, spec.S,
                                                  spec.L_e)
    assert dict(back.targets) == dict(spec.targets)
    assert back.yc_leptons == spec.yc_leptons


@pytest.mark.parametrize("spec", MODES, ids=lambda s: f"{s.C.name}-{s.S.name}")
def test_immutability_survives_the_round_trip(spec):
    """Picklability must not be bought by dropping the guarantee: an
    unpickled spec whose targets could be mutated would let one worker's
    parameter point silently change another's."""
    back = pickle.loads(pickle.dumps(spec))
    with pytest.raises(TypeError):
        back.targets["Y_C"] = 99.0
    with pytest.raises(Exception):
        back.C = Regime.LOCAL              # frozen dataclass


def test_a_hand_built_spec_pickles_too():
    """The named modes are configurations of one solver, and an unnamed
    combination has to travel just as well."""
    spec = ChargeSpec(ModeSpec(C=Conservation.FIXED,
                               targets={"Y_C": 0.25}),
                      C_locality=Locality.LOCAL)
    back = pickle.loads(pickle.dumps(spec))
    assert back.C is Regime.LOCAL
    assert dict(back.targets) == {"Y_C": 0.25}
