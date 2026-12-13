"""eos.css: the closed forms, the refusals, and the uniform-API shape."""
import math

import numpy as np
import pytest

from eos.css import Parameters, SpeciesFlags, eos_point, eos_response, eos_table, zero_pressure_point
from eos.css.verify.run_full_check import run_all

MODE = "beta_eq_neutrinoless"


def test_invariants():
    assert run_all()


def test_negative_pressure_below_the_surface():
    par = Parameters.default()
    assert eos_point(par, MODE, n_B=0.5 * par.n0).point.P < 0.0


def test_bodmer_witten_is_mu0():
    stable, unstable = Parameters(mu0=900.0), Parameters(mu0=950.0)
    assert zero_pressure_point(stable).below_iron
    assert not zero_pressure_point(unstable).below_iron
    assert math.isnan(zero_pressure_point(stable).Y_S)


@pytest.mark.parametrize("mode", ["fixed_YC", "fixed_YC_YS", "beta_eq_neutrino_trapped", "cfl"])
def test_other_modes_raise_naming_themselves(mode):
    with pytest.raises(ValueError, match=mode):
        eos_point(Parameters.default(), mode, n_B=0.3)


def test_refusals():
    with pytest.raises(NotImplementedError):
        SpeciesFlags(hyperons=True)
    with pytest.raises(NotImplementedError):
        eos_point(Parameters.default(), MODE, n_B=0.3, T=10.0)
    with pytest.raises(ValueError):
        Parameters(cs2=1.2)


def test_response_and_table_shape():
    par = Parameters(cs2=0.7)
    assert eos_response(par, MODE, n_B=0.5)["cs2_isothermal"] == 0.7
    t = eos_table(par, MODE, axes={"nB": np.linspace(0.3, 1.0, 5), "T": [0.0]})
    assert len(t.points) == 1 and len(t.points[0]) == 5


def test_core_table_reaches_past_the_maximum_and_is_consistent():
    from eos.css.table import build_core_table
    for par in (Parameters(mu0=850.0, eps_star=900.0, cs2=0.2), Parameters(mu0=1100.0, eps_star=150.0, cs2=1.0)):
        t = build_core_table(par)
        assert t.epsilon.max() >= 19.0 * par.eps_star
        assert np.allclose(t.epsilon + t.P, (t.epsilon + t.P) / t.nB * t.nB)
        assert np.allclose(np.diff(t.P) / np.diff(t.epsilon), par.cs2)
        mu = (t.epsilon + t.P) / t.nB
        assert np.allclose(eos_point(par, MODE, n_B=float(t.nB[50])).point.mu_B, mu[50])
