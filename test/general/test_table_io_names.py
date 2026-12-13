"""`standard_name` — the automatic file name for a generated table.

The three cases below are the ones the naming convention was settled on: a
finite-T fixed_YC grid, a cold single-temperature run with the leptons off, and
a composite engine carrying an eta. Every choice that changes a number is in
the name, so two tables in one folder cannot collide silently.
"""
import numpy as np

from eos.general.table_io import standard_name, table_path


HADRONIC = dict(hyperons=False, deltas=False, muons=True,
                thermal_mesons=False, thermal_neutrinos=False, photons=True)


def _axes(n_lo, n_hi, n_count, t_grid):
    return {"nB": np.linspace(n_lo, n_hi, n_count), "T": np.asarray(t_grid)}


def test_finite_T_fixed_yc():
    axes = _axes(0.05, 1.2, 64, np.linspace(0.0, 30.0, 4))
    assert (standard_name("dd2", "fixed_YC", {"Y_C": 0.1}, axes, HADRONIC)
            == "dd2_fixed_YC_YC0.100_T0.0-30.0x4_nB0.1-1.2x64_mu+ph.h5")


def test_cold_run_without_leptons():
    axes = _axes(0.1, 1.5, 32, [0.0])
    species = dict(HADRONIC, muons=False)
    assert (standard_name("vmit", "beta_eq_neutrinoless", {}, axes, species,
                          leptons=False)
            == "vmit_beta_eq_neutrinoless_T0.0x1_nB0.1-1.5x32_ph_nolep.h5")


def test_eta_of_a_composite_engine():
    axes = _axes(0.05, 1.2, 64, np.linspace(0.0, 30.0, 4))
    name = standard_name("dd2vmit", "fixed_YC", {"Y_C": 0.1}, axes, HADRONIC,
                         eta=0.3)
    assert "_eta0.30_" in name


def test_no_sector_on_is_named_bare():
    axes = _axes(0.1, 1.0, 8, [0.0])
    off = {flag: False for flag in HADRONIC}
    assert "_bare." in standard_name("zl", "beta_eq_neutrinoless", {}, axes, off)


def test_table_path_creates_the_model_folder(tmp_path):
    path = table_path("dd2", "a.h5", root=str(tmp_path / "tables"))
    assert path.endswith("tables/dd2/a.h5")
    assert (tmp_path / "tables" / "dd2").is_dir()
