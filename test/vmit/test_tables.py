"""vMIT tables: what a TableSpec accepts, and what a solved table carries.

The sweep itself is `eos.general.tabulate`, tested in test/general. What is
vMIT's own is the mapping from a mode name to a solver, the warm start that
carries a line through the strange quark's onset, and the row layout that lets
a quark table sit next to a hadronic one.
"""
import numpy as np
import pytest

from eos.vmit import (
    Parameters, SpeciesFlags, TableSpec, build_table,
    rows_from_result, solve_beta_eq_neutrinoless,
)


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def test_spec_rejects_a_mode_it_cannot_close(par):
    with pytest.raises(ValueError):
        TableSpec(par, "fixed_YC", axes={"nB": [0.8], "T": [10.0]})
    with pytest.raises(ValueError):
        TableSpec(par, "not_a_mode", axes={"nB": [0.8], "T": [10.0]})
    with pytest.raises(ValueError):
        TableSpec(par, "beta_eq_neutrinoless", axes={"T": [10.0]})


def test_a_fraction_may_arrive_as_an_axis_or_a_scalar(par):
    swept = TableSpec(par, "fixed_YC",
                      axes={"nB": [0.8], "T": [10.0], "Y_C": [0.1, 0.3]})
    scalar = TableSpec(par, "fixed_YC", axes={"nB": [0.8], "T": [10.0]},
                       fixed={"Y_C": 0.3})
    assert len(build_table(swept).points) == 2
    assert len(build_table(scalar).points) == 1


def test_the_entropy_axis_raises_rather_than_being_ignored(par):
    """eos_point takes SnB; the table driver does not yet, and says so."""
    with pytest.raises(NotImplementedError):
        TableSpec(par, "beta_eq_neutrinoless",
                  axes={"nB": [0.8], "SnB": [1.0]})


def test_warm_started_line_matches_point_by_point_solves(par):
    """The warm start is an accelerator, not a different calculation: a swept
    line must agree with the same densities solved cold, to the residual gate
    rather than to a looser tolerance."""
    nB = np.linspace(0.45, 1.30, 8)
    line = build_table(TableSpec(par, "beta_eq_neutrinoless",
                                 axes={"nB": nB, "T": [10.0]},
                                 include=SpeciesFlags(photons=False))).points[0]
    assert len(line) == len(nB)
    for point, n_B in zip(line, nB):
        cold = solve_beta_eq_neutrinoless(par, n_B, 10.0,
                                          SpeciesFlags(photons=False))
        assert point.P == pytest.approx(cold.P, rel=1e-9)
        assert point.n_s == pytest.approx(cold.n_s, rel=1e-9)


def test_rows_carry_the_phase_labels_a_hybrid_table_needs(par):
    """A pure-quark table concatenates with a hadronic one without renaming:
    chi = 1 and phase = 'Q' say the matter is entirely deconfined."""
    result = build_table(TableSpec(par, "fixed_YC",
                                   axes={"nB": [0.8, 1.0], "T": [10.0],
                                         "Y_C": [0.2, 0.4]}))
    rows = rows_from_result(result)
    assert len(rows) == 4
    assert all(row["chi"] == 1.0 and row["phase"] == "Q" for row in rows)
    for row in rows:
        # n_B = (n_u + n_d + n_s)/3 is the density constraint, seen from the
        # fractions: they must sum to three quarks per baryon.
        assert row["Y_u"] + row["Y_d"] + row["Y_s"] == pytest.approx(3.0,
                                                                     rel=1e-8)
    # Y_C in a row is recomputed from the solved densities, not copied from
    # the request; at convergence it reproduces what was asked for.
    assert sorted({round(row["Y_C"], 8) for row in rows}) == [0.2, 0.4]


def test_the_trapped_mode_reports_its_neutrinos(par):
    result = build_table(TableSpec(par, "beta_eq_neutrino_trapped",
                                   axes={"nB": [0.8], "T": [10.0],
                                         "Y_Le": [0.4]}))
    row = rows_from_result(result)[0]
    assert row["Y_nue"] > 0.0
    assert row["Y_e"] + row["Y_nue"] == pytest.approx(0.4, rel=1e-8)


def test_photons_off_is_carried_through_the_table(par):
    hot = {"nB": [0.8], "T": [50.0]}
    on = build_table(TableSpec(par, "beta_eq_neutrinoless", axes=hot,
                               include=SpeciesFlags(photons=True)))
    off = build_table(TableSpec(par, "beta_eq_neutrinoless", axes=hot,
                                include=SpeciesFlags(photons=False)))
    assert on.points[0][0].P > off.points[0][0].P
