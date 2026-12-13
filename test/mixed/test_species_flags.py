"""The composite engine's own species flags (CLAUDE.md section 4).

  - all six names are carried and all six default to False;
  - `photons` is what decides whether the mixture carries a radiation gas —
    before this flag existed the engine switched it on unconditionally at
    T > 0, which section 4 forbids;
  - the photon term is added ONCE, at the mixture level: switching the flag on
    moves P, eps and s by exactly `photon_thermo(T)`, which is only true if no
    phase carries photons of its own;
  - at T = 0 the flag changes nothing, radiation being a finite-T sector;
  - `thermal_neutrinos` is carried and raises rather than being ignored;
  - a Phase pair takes the engine's flags directly, the role the removed
    `muons=` keyword argument used to play.
"""
import pytest

from eos.dd2 import Parameters, SpeciesFlags as DD2Flags
from eos.general.thermodynamics_leptons import photon_thermo
from eos.mixed.adapters import default_pair
from eos.mixed.api import eos_point
from eos.mixed.solver import solve
from eos.mixed.species import SpeciesFlags, mixture_flags
from eos.mixed import beta_eq_neutrinoless
from eos.vmit.parameters import Parameters as VMITParameters

N_MIX = 0.65
T_HOT = 20.0


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def test_all_six_flags_default_to_off():
    """Ticket 65's rule binds the engine too: no sector is implicitly on."""
    flags = SpeciesFlags()
    for name in ("hyperons", "deltas", "muons", "thermal_mesons",
                 "thermal_neutrinos", "photons"):
        assert getattr(flags, name) is False, name


def test_thermal_neutrinos_raises_rather_than_being_ignored():
    with pytest.raises(NotImplementedError, match="thermal_neutrinos"):
        SpeciesFlags(thermal_neutrinos=True)


def test_mixture_flags_reads_a_models_own_flag_object():
    """Every model carries section 4's six names, so a model's flags serve
    the mixture as well — which is what lets a caller hand one object to
    both a `Phase` and the mixture without translating it."""
    got = mixture_flags(DD2Flags(hyperons=True, muons=True, photons=True))
    assert got == SpeciesFlags(hyperons=True, muons=True, photons=True)
    assert mixture_flags(None) == SpeciesFlags()
    engine = SpeciesFlags(photons=True)
    assert mixture_flags(engine) is engine


def test_photons_flag_adds_exactly_one_photon_gas(par):
    """The mixture's single photon term is the whole of it: every adapter
    solves its phase with `photons=False`, so the difference between
    the flag off and on is `photon_thermo(T)` to round-off, not twice it."""
    pair = default_pair(par, DD2Flags(muons=True))
    off = eos_point(pair, "beta_eq_neutrinoless", SpeciesFlags(muons=True),
                    n_B=N_MIX, T=T_HOT)
    on = eos_point(pair, "beta_eq_neutrinoless",
                   SpeciesFlags(muons=True, photons=True), n_B=N_MIX, T=T_HOT)
    assert off.ok and on.ok
    gas = photon_thermo(T_HOT)
    assert on.point.P - off.point.P == pytest.approx(gas.P, rel=1e-12)
    assert on.point.eps - off.point.eps == pytest.approx(gas.e, rel=1e-12)
    assert on.point.s - off.point.s == pytest.approx(gas.s, rel=1e-12)


def test_photons_flag_is_inert_at_zero_temperature(par):
    pair = default_pair(par, DD2Flags(muons=True))
    cold = [eos_point(pair, "beta_eq_neutrinoless",
                      SpeciesFlags(muons=True, photons=photons),
                      n_B=N_MIX, T=0.0)
            for photons in (False, True)]
    assert all(r.ok for r in cold)
    assert cold[0].point.P == cold[1].point.P
    assert cold[0].point.eps == cold[1].point.eps


def test_a_phase_pair_takes_the_engines_own_flags(par):
    """The pairing carries the parameters; the `species` argument carries the
    mixture's own sectors. There is no model to read them off — which is why
    the four public entry points carry neither a `muons=` keyword nor a
    model's parameter set."""
    pair = default_pair(par, DD2Flags(muons=True), VMITParameters.default())
    spec = beta_eq_neutrinoless()
    with_mu = solve(pair, N_MIX, 0.0, spec, species=SpeciesFlags(muons=True))
    without = solve(pair, N_MIX, 0.0, spec, species=SpeciesFlags())
    assert with_mu.extras["G"].n_mu > 0.0
    assert without.extras["G"].n_mu == 0.0
    # and the engine's flags default to every sector off, muons included
    assert solve(pair, N_MIX, 0.0, spec).extras["G"].n_mu == 0.0
