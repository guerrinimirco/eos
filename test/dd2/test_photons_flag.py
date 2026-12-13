"""
SpeciesFlags.photons is honoured at every public entry point.

CLAUDE.md §4: a sector is never enabled or disabled implicitly, and a flag is
never a silent no-op. `solver.solve` reads the flag directly, and so does every entry point above it,
so a caller cannot get a photon gas it did not ask for.

The check is exact rather than approximate: switching the flag must move P, eps
and s by precisely the mu = 0 photon gas of eos.general — photons carry no
conserved charge, so they enter the totals additively and change nothing the
solver iterates on. Any other difference means the flag is reaching the field
equations, which it must not.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters
from eos.dd2.api import eos_point, eos_table
from eos.dd2.species import SpeciesFlags
from eos.general.thermodynamics_leptons import photon_thermo


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.mark.parametrize("T", [10.0, 30.0])
def test_point_moves_by_exactly_one_photon_gas(par, T):
    on = eos_point(par, "fixed_YC", SpeciesFlags(photons=True),
                   n_B=0.16, T=T, Y_C=0.1, leptons=True)
    off = eos_point(par, "fixed_YC", SpeciesFlags(photons=False),
                    n_B=0.16, T=T, Y_C=0.1, leptons=True)
    assert on.ok and off.ok
    gas = photon_thermo(T)
    assert on.point.P - off.point.P == pytest.approx(gas.P, rel=1e-12)
    assert on.point.eps - off.point.eps == pytest.approx(gas.e, rel=1e-12)
    assert on.point.s - off.point.s == pytest.approx(gas.s, rel=1e-12)


def test_point_flag_is_inert_at_zero_temperature(par):
    """At T = 0 the gas vanishes, so the flag must change nothing at all."""
    states = [eos_point(par, "fixed_YC", SpeciesFlags(photons=ph),
                        n_B=0.16, T=0.0, Y_C=0.1, leptons=True).point
              for ph in (True, False)]
    on, off = states
    assert (on.P, on.eps, on.s) == (off.P, off.eps, off.s)


def test_table_honours_the_flag(par):
    """eos_table dispatches through a different path than eos_point."""
    axes = dict(nB=np.array([0.16, 0.32]), T=np.array([30.0]))
    tables = [eos_table(par, "fixed_YC", SpeciesFlags(photons=ph), axes,
                        fixed=dict(Y_C=0.1), leptons=True)
              for ph in (True, False)]
    gas = photon_thermo(30.0)
    for line_on, line_off in zip(tables[0].points, tables[1].points):
        for p_on, p_off in zip(line_on, line_off):
            assert p_on.P - p_off.P == pytest.approx(gas.P, rel=1e-12)
            assert p_on.eps - p_off.eps == pytest.approx(gas.e, rel=1e-12)
