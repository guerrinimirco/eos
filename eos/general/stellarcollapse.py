"""
general/stellarcollapse.py
==========================
Writing and reading an EoS table in the stellarcollapse.org HDF5 format, the
format of the tables of O'Connor & Ott, CQG 27, 114103 (2010), read by GR1D,
FLASH, Zelmani and NuLib (their `nuc_eos/readtable.F90`).

The table is on a grid UNIFORM in log10(rho), log10(T) and Y_e: the readers
locate a point by `ix = 2 + int((x - x_1) / dx)` with one dx per axis, so a
grid that is not uniform is read wrongly and silently. `write_stellarcollapse`
refuses one.

What a node carries, in the units of the format (cgs, T and mu in MeV):

    logrho      log10(rho / g cm^-3),       rho = m_u n_B
    logpress    log10(P / dyn cm^-2)
    logenergy   log10(eps + energy_shift),
                eps = (e/n_B - m_u - Y_e m_e)/m_u c^2  [erg/g]
    entropy     s per baryon [k_B]
    munu        mu_e + mu_p - mu_n          the nu_e potential in equilibrium
    muhat       mu_n - mu_p
    mu_e        with the electron rest mass
    mu_n, mu_p  minus m_u (the reference mass of rho and eps)
    cs2         (dP/drho) at fixed s and Y_e  [cm^2 s^-2], the readers divide
                by c^2 h, h = 1 + eps/c^2 + P/(rho c^2), for the relativistic
                one
    gamma       (dlnP/dlnrho) at fixed s and Y_e
    dedt        (deps/dT) at fixed rho, Y_e  [erg g^-1 MeV^-1]
    dpdrhoe     (dP/drho) at fixed eps, Y_e  [cm^2 s^-2]
    dpderho     (dP/deps) at fixed rho, Y_e  [g cm^-3]
    Xn Xp Xa Xh mass fractions of free neutrons, protons, alphas, heavy nuclei
    Abar Zbar   the average heavy nucleus

e is the TOTAL energy density, rest masses included, and the table holds
everything a simulation sees: baryons, quarks, electrons and positrons,
photons. The conventions are those of the published tables built by EOSmaker
(github.com/evanoconnor/EOSmaker): the reference mass is the atomic mass unit
(`m_ref = amu_mev`, `baryon_to_gram_conversion = amu_cgs`), the electrons'
rest mass is not in eps (EOSmaker's electron EOS leaves it out; HS(DD2) from
CompOSE written here differs from the published HS(DD2) table by Y_e m_e per
baryon until it is taken out, checked in test/general/test_stellarcollapse.py),
and energy_shift = -1.01 min(eps, 0), so that eps + energy_shift > 0 on every
node.

The second derivatives are taken from the table itself, by centred finite
differences on its grid (one-sided at the edges), with the formulas of
EOSmaker's `derivatives_production.F90`:

    gamma = (rho/P) (dP/drho)_T
            - (T/P) (dP/dT)_rho (ds/dln rho)_T / (ds/dln T)_rho
    cs2   = gamma P / rho
    dedt  = (deps/dT)_rho,   dpderho = (dP/dT)_rho / dedt,
    dpdrhoe = (dP/drho)_T - dpderho (deps/drho)_T

so the derivative columns are those of the tabulated P, eps and s, not of a
model the table was made from: a reader interpolating the table between nodes
sees exactly these. Where the table is not mechanically stable at fixed s (a
node where P falls with rho, or where s does not rise with T) cs2 comes out
<= 0, and the readers need cs2 > 0 for their wave speeds; such nodes get
CS2_FLOOR (the floor of Huang et al., ApJ 979 (2025), h c_s^2 = 1e-50 c^2 is
the same idea), and are counted in the returned report, never hidden.
"""
import numpy as np

from eos.general.physics_constants import (MEV_FM3_TO_DYNE_CM2, c_cgs,
                                           m_electron, u_MeV)

#: MeV in erg.
MEV_ERG = 1.602176634e-6
#: The atomic mass unit in g, m_u c^2 / c^2.
M_U_G = u_MeV * MEV_ERG / c_cgs**2
#: fm^-3 in cm^-3.
FM3_CM3 = 1.0e39
#: cs2 given where the table's own (dP/drho)_s is not positive [cm^2 s^-2].
CS2_FLOOR = 1.0e-50 * c_cgs**2
#: Abar, Zbar where there is no heavy nucleus (EOSmaker's `tiny`).
NO_NUCLEUS = 1.0e-30

COLUMNS = ("logpress", "logenergy", "entropy", "munu", "cs2", "dedt",
           "dpdrhoe", "dpderho", "muhat", "mu_e", "mu_p", "mu_n", "Xa", "Xh",
           "Xn", "Xp", "Abar", "Zbar", "gamma")


def _uniform(name, x):
    step = np.diff(x)
    if x.size < 2 or not np.allclose(step, step[0], rtol=1e-5, atol=0.0):
        raise ValueError(f"{name} is not uniform: the stellarcollapse readers "
                         "assume one step per axis")


def _gradient(f, x, axis):
    """df/dx along axis, centred inside, one-sided at the two edges."""
    return np.gradient(f, x, axis=axis, edge_order=1)


def to_stellarcollapse(n_B, T, Y_e, P, e, s, mu_n, mu_p, mu_e, X_n, X_p, X_a,
                       X_h, A_bar, Z_bar):
    """The datasets of a stellarcollapse table, and a report.

    n_B [fm^-3], T [MeV], Y_e: the axes, uniform in log10(n_B), log10(T) and
    Y_e. Every other argument has shape (len(n_B), len(T), len(Y_e)):
    P and e [MeV fm^-3] (e with rest masses), s per baryon, mu_n, mu_p, mu_e
    [MeV] with rest masses, the mass fractions and the heavy nucleus.

    Returns (datasets, report): datasets maps each name of the format to an
    array indexed [i_nB, i_T, i_Ye] (the writer transposes it for the Fortran
    readers), plus logrho, logtemp, ye and energy_shift; report counts the
    nodes where cs2 was floored or the heavy nucleus set to NO_NUCLEUS.
    """
    n_B, T, Y_e = (np.asarray(a, float) for a in (n_B, T, Y_e))
    _uniform("log10(n_B)", np.log10(n_B))
    _uniform("log10(T)", np.log10(T))
    _uniform("Y_e", Y_e)
    shape = (n_B.size, T.size, Y_e.size)
    P, e, s = (np.asarray(a, float) for a in (P, e, s))
    for name, a in (("P", P), ("e", e), ("s", s)):
        if a.shape != shape:
            raise ValueError(f"{name} has shape {a.shape}, the grid {shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} has {np.sum(~np.isfinite(a))} nodes "
                             "that are not finite: fill them first")
    if np.any(P <= 0.0):
        raise ValueError("P <= 0 on some node: logpress needs P > 0 "
                         "(electrons and photons belong in the table)")

    nb = n_B[:, None, None]
    rho = M_U_G * n_B * FM3_CM3                              # g cm^-3
    ye = Y_e[None, None, :]
    eps = (e / nb - u_MeV - ye * m_electron) / u_MeV * c_cgs**2  # erg g^-1
    press = P * MEV_FM3_TO_DYNE_CM2                          # dyn cm^-2
    energy_shift = -1.01 * min(float(eps.min()), 0.0)

    # first derivatives at fixed Y_e, on the table's own grid
    r3, T3 = rho[:, None, None], T[None, :, None]
    dP_drho = _gradient(press, rho, 0)
    deps_drho = _gradient(eps, rho, 0)
    ds_drho = _gradient(s, rho, 0)
    dP_dT = _gradient(press, T, 1)
    deps_dT = _gradient(eps, T, 1)
    ds_dT = _gradient(s, T, 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = (r3 / press * dP_drho
                 - T3 / press * dP_dT * (r3 * ds_drho) / (T3 * ds_dT))
        cs2 = gamma * press / r3
        dpderho = dP_dT / deps_dT
        dpdrhoe = dP_drho - dpderho * deps_drho
    unstable = ~(np.isfinite(cs2) & (cs2 > 0.0))
    cs2 = np.where(unstable, CS2_FLOOR, cs2)
    gamma = np.where(unstable, CS2_FLOOR * r3 / press, gamma)
    dpderho = np.where(np.isfinite(dpderho), dpderho, 0.0)
    dpdrhoe = np.where(np.isfinite(dpdrhoe), dpdrhoe, cs2)

    X_h = np.asarray(X_h, float)
    no_nucleus = ((X_h < 1.0e-14) | (np.asarray(A_bar) <= 4.0)
                  | (np.asarray(Z_bar) <= 0.0))
    datasets = {
        "logrho": np.log10(rho), "logtemp": np.log10(T), "ye": Y_e,
        "energy_shift": energy_shift,
        "logpress": np.log10(press),
        "logenergy": np.log10(eps + energy_shift),
        "entropy": s,
        "munu": mu_e + mu_p - mu_n,
        "muhat": mu_n - mu_p,
        "mu_e": np.asarray(mu_e, float),
        "mu_p": mu_p - u_MeV,
        "mu_n": mu_n - u_MeV,
        "cs2": cs2, "gamma": gamma, "dedt": deps_dT,
        "dpdrhoe": dpdrhoe, "dpderho": dpderho,
        "Xn": np.asarray(X_n, float), "Xp": np.asarray(X_p, float),
        "Xa": np.asarray(X_a, float), "Xh": np.where(no_nucleus, 0.0, X_h),
        "Abar": np.where(no_nucleus, NO_NUCLEUS, A_bar),
        "Zbar": np.where(no_nucleus, NO_NUCLEUS, Z_bar),
    }
    report = {"nodes": int(np.prod(shape)), "cs2_floored": int(unstable.sum()),
              "no_nucleus": int(no_nucleus.sum())}
    return datasets, report


def write_stellarcollapse(path, datasets, meta=None, extra=None):
    """Write the datasets of `to_stellarcollapse` to an HDF5 file the
    stellarcollapse readers take. The 3-D arrays are stored transposed, so a
    Fortran reader sees them as (rho, temp, ye). `meta` (str -> scalar or str)
    goes into the file attributes: the provenance of the table. `extra` maps
    further names to 3-D arrays on the same grid, stored the same way (the
    readers ignore a dataset they do not ask for)."""
    import h5py
    with h5py.File(path, "w") as h5:
        for name, n in (("pointsrho", datasets["logrho"].size),
                        ("pointstemp", datasets["logtemp"].size),
                        ("pointsye", datasets["ye"].size)):
            h5.create_dataset(name, data=np.array([n], dtype=np.int32))
        for name in ("logrho", "logtemp", "ye"):
            h5.create_dataset(name, data=datasets[name])
        h5.create_dataset("energy_shift",
                          data=np.array([datasets["energy_shift"]]))
        for name, a in [(c, datasets[c]) for c in COLUMNS] + list(
                (extra or {}).items()):
            h5.create_dataset(name, data=np.ascontiguousarray(
                np.transpose(a, (2, 1, 0))))
        for key, value in (meta or {}).items():
            h5.attrs[key] = value


def read_stellarcollapse(path):
    """A stellarcollapse table as a dict: the grid (logrho, logtemp, ye,
    energy_shift), every column of COLUMNS present, indexed
    [i_rho, i_T, i_Ye], and the file attributes under "meta"."""
    import h5py
    out = {}
    with h5py.File(path, "r") as h5:
        for name in ("logrho", "logtemp", "ye"):
            out[name] = np.array(h5[name])
        out["energy_shift"] = float(np.array(h5["energy_shift"]).ravel()[0])
        for name in h5:
            if name not in out and h5[name].ndim == 3:
                out[name] = np.transpose(np.array(h5[name]), (2, 1, 0))
        out["meta"] = dict(h5.attrs)
    return out
