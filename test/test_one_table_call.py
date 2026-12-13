"""One call, every model: the same `eos_table` arguments, the same row keys.

CLAUDE.md section 5 promises that what `eos_table` returns needs no per-model
adapter. This is that promise as a test: a loop a reader could write over the
models, with nothing in it that knows which model it is on.
"""
import importlib

import numpy as np
import pytest

from eos.general.state import EOSTable_for_TOV, PointResult

#: What every row carries, whatever the model.
BASE_COLUMNS = {"n_B", "T", "P", "eps", "s", "S_per_B", "chi", "phase",
                "mu_B", "mu_C", "mu_S", "mu_e"}

#: model -> a density line [fm^-3] on which it describes matter at T = 0.
HADRONIC, QUARK = (0.2, 0.3, 0.4), (0.9, 1.0, 1.1)
MODELS = {"dd2": HADRONIC, "sfho": HADRONIC, "zl": HADRONIC, "did": HADRONIC,
          "vmit": QUARK, "alphabag": QUARK, "css": QUARK, "abpr": QUARK,
          "njl": QUARK, "ccdm": (1.0, 1.1, 1.2)}   # ccdm deconfines at 0.95


def _call(name):
    model = importlib.import_module(f"eos.{name}")
    mode = "cfl" if name == "abpr" else "beta_eq_neutrinoless"
    # njl and ccdm sweep the pairing patterns unless told which one to follow
    extra = {"patterns": ("unpaired",)} if name in ("njl", "ccdm") else {}
    return model, model.Parameters.default(), mode, extra


@pytest.mark.parametrize("name", MODELS)
def test_eos_table_is_the_same_call_in_every_model(name):
    model, par, mode, extra = _call(name)
    rows = model.eos_table(par, mode, axes={"nB": MODELS[name], "T": [0.0]},
                           fixed={}, leptons=None, skip_errors=True,
                           rows=True, verbose=False, **extra)

    assert type(rows) is list and len(rows) == len(MODELS[name])
    for row in rows:
        assert BASE_COLUMNS <= set(row), sorted(BASE_COLUMNS - set(row))
    np.testing.assert_allclose([r["n_B"] for r in rows], MODELS[name],
                               rtol=1e-9)

    table = EOSTable_for_TOV.from_rows(rows)
    np.testing.assert_array_equal(table.P, [r["P"] for r in rows])


@pytest.mark.parametrize("name", MODELS)
def test_eos_point_agrees_with_the_table(name):
    model, par, mode, extra = _call(name)
    n_B = MODELS[name][1]
    result = model.eos_point(par, mode, n_B=n_B, T=0.0)
    assert isinstance(result, PointResult) and result.ok, result.message
    row = model.eos_table(par, mode, axes={"nB": [n_B], "T": [0.0]},
                          rows=True, **extra)[0]
    assert row["P"] == pytest.approx(result.point.P, rel=1e-8)


def test_from_rows_refuses_more_than_one_line():
    from eos.vmit import Parameters, eos_table
    rows = eos_table(Parameters.default(), "beta_eq_neutrinoless",
                     axes={"nB": QUARK, "T": [0.0, 20.0]}, rows=True)
    with pytest.raises(ValueError, match="one line"):
        EOSTable_for_TOV.from_rows(rows)


def test_rows_count_the_meson_gas_in_Y_C():
    """Electric neutrality is the check: the charge the leptons balance is the
    baryons' plus the thermal mesons', so a Y_C counting baryons alone misses
    it."""
    from eos.dd2 import Parameters, SpeciesFlags, eos_table
    row, = eos_table(Parameters.default(), "beta_eq_neutrinoless",
                     SpeciesFlags(thermal_mesons=True),
                     {"nB": [0.08], "T": [60.0]}, rows=True)
    assert row["Y_C"] == pytest.approx(row["Y_e"] + row["Y_mu-"], rel=1e-8)


def test_a_request_the_model_cannot_answer_raises_through_the_table():
    """skip_errors drops densities without a solution. It must not turn "this
    parameter set has no hyperon couplings" into an empty table."""
    from eos.dd2 import Parameters, SpeciesFlags, eos_table
    with pytest.raises(NotImplementedError, match="hyperon"):
        eos_table(Parameters.default(), "beta_eq_neutrinoless",
                  SpeciesFlags(hyperons=True),
                  {"nB": [0.2, 0.3], "T": [10.0]}, rows=True)
