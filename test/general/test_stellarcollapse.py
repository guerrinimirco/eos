"""The stellarcollapse writer (`eos.general.stellarcollapse`).

An analytic EoS with a known adiabatic sound speed: a polytrope plus an ideal
gas of baryons, P = K n^G + n T, e = m_u n + K n^G/(G - 1) + 3/2 n T,
s = 5/2 + ln(T^(3/2)/n) per baryon (up to a constant). At fixed s,
T ~ n^(2/3), so (dP/dn)_s = G K n^(G-1) + 5/3 T.

And the published HS(DD2) table of O'Connor (stellarcollapse.org, EOSmaker
from the same HS data) against ours written from the CompOSE table, where
both are on disk.
"""
from pathlib import Path

import numpy as np
import pytest

from eos.general.physics_constants import MEV_FM3_TO_DYNE_CM2, u_MeV
from eos.general.stellarcollapse import (CS2_FLOOR, M_U_G, FM3_CM3,
                                         read_stellarcollapse,
                                         to_stellarcollapse,
                                         write_stellarcollapse)

K, G = 50.0, 2.5


def analytic(nB, T, Y):
    n = nB[:, None, None] * np.ones((1, T.size, Y.size))
    t = T[None, :, None] * np.ones((nB.size, 1, Y.size))
    P = K * n ** G + n * t
    e = u_MeV * n + K * n ** G / (G - 1) + 1.5 * n * t
    s = 2.5 + np.log(t ** 1.5 / n)
    zero = np.zeros_like(n)
    return n, t, P, e, s, zero


def grid():
    return (10.0 ** np.arange(-2.0, 0.0 + 1e-9, 0.005),
            10.0 ** np.arange(0.0, 1.5 + 1e-9, 0.01), np.array([0.1, 0.2, 0.3]))


def test_the_adiabatic_sound_speed_of_an_analytic_eos():
    nB, T, Y = grid()
    n, t, P, e, s, z = analytic(nB, T, Y)
    ds, rep = to_stellarcollapse(nB, T, Y, P, e, s, z + u_MeV, z + u_MeV, z,
                                 z, z, z, z, z, z)
    exact = (G * K * n ** (G - 1) + 5.0 / 3.0 * t) * MEV_FM3_TO_DYNE_CM2 / (
        M_U_G * FM3_CM3)
    inner = (slice(1, -1), slice(1, -1), slice(None))
    assert rep["cs2_floored"] == 0
    assert np.allclose(ds["cs2"][inner], exact[inner], rtol=2e-4)
    assert np.allclose(ds["gamma"][inner] * P[inner] / n[inner],
                       exact[inner] / MEV_FM3_TO_DYNE_CM2 * M_U_G * FM3_CM3,
                       rtol=2e-4)
    # (dP/drho)_eps + P/rho^2 (dP/deps)_rho is the same derivative
    rho = M_U_G * n * FM3_CM3
    press = P * MEV_FM3_TO_DYNE_CM2
    other = ds["dpdrhoe"] + press / rho ** 2 * ds["dpderho"]
    assert np.allclose(other[inner], exact[inner], rtol=2e-4)
    # eps = (e/n - m_u - Y_e m_e)/m_u c^2 and the shift keeps eps + shift > 0
    assert np.all(10 ** ds["logenergy"] > 0)


def test_a_grid_not_uniform_in_log_is_refused():
    nB, T, Y = grid()
    nB = np.sort(np.concatenate([nB, [0.5 * (nB[3] + nB[4])]]))
    n, t, P, e, s, z = analytic(nB, T, Y)
    with pytest.raises(ValueError, match="not uniform"):
        to_stellarcollapse(nB, T, Y, P, e, s, z, z, z, z, z, z, z, z, z)


def test_a_falling_pressure_is_floored_and_counted():
    nB, T, Y = grid()
    n, t, P, e, s, z = analytic(nB, T, Y)
    P = P.copy()
    P[100] = 0.9 * P[100]
    ds, rep = to_stellarcollapse(nB, T, Y, P, e, s, z, z, z, z, z, z, z, z, z)
    assert rep["cs2_floored"] > 0
    assert np.all(ds["cs2"] >= CS2_FLOOR)


def test_written_and_read_back(tmp_path):
    nB, T, Y = grid()
    n, t, P, e, s, z = analytic(nB, T, Y)
    ds, _ = to_stellarcollapse(nB, T, Y, P, e, s, z + 940.0, z + 938.0,
                               z + 1.0, z + 0.7, z + 0.3, z, z, z, z)
    path = tmp_path / "t.h5"
    write_stellarcollapse(path, ds, {"case": "test"}, extra={"Xq": z + 0.5})
    back = read_stellarcollapse(path)
    for name in ("logpress", "logenergy", "entropy", "cs2", "munu", "Xn"):
        assert np.array_equal(back[name], ds[name])
    assert np.array_equal(back["Xq"], z + 0.5)
    assert back["meta"]["case"] == "test"
    assert np.isclose(back["munu"][0, 0, 0], 1.0 + 938.0 - 940.0)
    assert np.isclose(back["mu_n"][0, 0, 0], 940.0 - u_MeV)
    import h5py
    with h5py.File(path) as h5:     # Fortran reads (rho, temp, ye)
        assert h5["logpress"].shape == (Y.size, T.size, nB.size)


COMPOSE = Path.home() / "Desktop/Research/Compose"
PUBLISHED = (Path.home() / "Desktop/Research/gr1d/tables"
             / "Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5")


@pytest.mark.skipif(not (PUBLISHED.exists() and (COMPOSE / "DD2_Compose").exists()),
                    reason="needs the published HS(DD2) stellarcollapse table "
                    "(stellarcollapse.org / ttt.astro.su.se/~eoco/eos.html) and "
                    "the CompOSE HS(DD2) table with electrons")
def test_hs_dd2_against_the_published_table():
    from scipy.interpolate import RegularGridInterpolator
    from eos.general.compose import read_compose_data, read_compose_composition
    tab = read_compose_data(str(COMPOSE / "DD2_Compose"), verbose=False)
    comp = read_compose_composition(str(COMPOSE / "HS_DD2_compo/with_electrons"),
                                    tab.P.shape)
    iN, iT = slice(250, 301), slice(30, 66)    # 1e-2..1 fm^-3, 1..40 MeV

    def tr(a):
        return np.transpose(a[iT, iN, :], (1, 0, 2))
    # CompOSE: mu_e = mu_L - mu_Q (the electron has L = 1, Q = -1)
    mu_B, mu_C, mu_L = tr(tab.mu_B), tr(tab.mu_C), tr(tab.mu_L)
    ds, _ = to_stellarcollapse(
        tab.n_B_values[iN], tab.T_values[iT], tab.Y_C_values, tr(tab.P),
        tr(tab.e), tr(tab.s), mu_B, mu_B + mu_C, mu_L - mu_C, tr(comp.Y_n),
        tr(comp.Y_p), tr(comp.X_alpha), tr(comp.A_heavy * comp.Y_heavy),
        tr(comp.A_heavy), tr(comp.Z_heavy))
    ref = read_stellarcollapse(PUBLISHED)
    pts = np.stack(np.meshgrid(ds["logrho"], ds["logtemp"], ds["ye"],
                               indexing="ij"), -1)

    def theirs(name):
        return RegularGridInterpolator(
            (ref["logrho"], ref["logtemp"], ref["ye"]), ref[name])(pts)
    assert np.median(abs(ds["logpress"] - theirs("logpress"))) < 1e-3
    eps = 10 ** ds["logenergy"] - ds["energy_shift"]
    eps_ref = 10 ** theirs("logenergy") - ref["energy_shift"]
    assert np.median(abs(eps - eps_ref)) < 1e-3 * np.median(abs(eps_ref))
    assert np.median(abs(ds["entropy"] - theirs("entropy"))) < 1e-2
    for name in ("mu_n", "mu_p", "mu_e", "muhat"):
        assert np.median(abs(ds[name] - theirs(name))) < 0.1, name
    assert np.median(abs(ds["cs2"] / theirs("cs2") - 1)) < 0.02
