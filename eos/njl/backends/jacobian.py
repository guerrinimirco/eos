"""
backends/jacobian.py
====================
The analytic Jacobian of the NJL rows: the same equations, differentiated once
by hand.

ONE Jacobian, `state_jacobian`, over the full unknown set: the nine field rows
(`eos.njl.thermodynamics.internal_rows` -- masses, gaps, colour neutrality,
vector self-energy) and the three conserved densities (n_B, n_C, n_S),
differentiated with respect to all nine FIELDS and all three POTENTIALS
(`eos.njl.species`). Every solve in the model is a restriction of that set,
so its Jacobian is a selection of rows and columns of this one:

    fixed potentials   the free field rows against the free field columns
                       (`eos.njl.thermodynamics.internal_solve`);
    a fixed-n_B mode   the same, the potential columns it frees, and the
                       mode's own rows, which are linear in (n_B, n_C, n_S)
                       plus the lepton terms (`residual_jacobian`);
    susceptibilities   the implicit-function theorem on the field and
                       potential blocks (`eos.njl.responses`).

Every row is a first derivative of Omega or a linear combination of
densities, so the Jacobian is the SECOND derivatives of the blocks the state
is built from, chained to the unknowns through the linear map from
(mu_B, mu_C, mu_S, mu_3, mu_8, Sigma_V, Sigma_V3, Sigma_V8) to the nine
effective mode potentials. The blocks' second derivatives are

    modes       `backends.kernel_numba.modes_jacobian`, the Fermi integrals
                differentiated under the integral (surface terms at T = 0)
    pairing     `eos.general.pairing.pair_hessian`, second-order perturbation
                theory of the quasiparticle spectrum, under the same RG split
                `thermodynamics.rg_pair_block` applies to the block itself and
                on the SAME rule (the state carries it)
    counterterm closed form, below
    Dirac sea   closed form, below

and the leptons are the one column that is differenced: a JEL fit has no
derivative to write down, it is one call per lepton, and it feeds two rows.

Why it pays: MINPACK's forward-difference Jacobian costs one residual per
unknown per Newton step, and a residual is three quadrature passes with a
12 x 12 diagonalisation at every node. The Hessian is one pass more of the
same eigenvectors.

This module sits BELOW `eos.njl.thermodynamics` -- it reads the evaluated
state it is handed and imports nothing above `species` and `couplings` --
which is what lets the fixed-potential solve take it. `backends/` is
deletable (CLAUDE.md section 5): with this file gone, or with numba absent,
every solve differences its residual instead and every number is the same.
`eos/njl/verify/run_full_check.py` checks this Jacobian against a central
difference of the reference residual.

Parameter order inside: theta = (mu*_0..8, M_u, M_d, M_s, Delta_1, Delta_2,
Delta_3), the 15 quantities the blocks are functions of, in the order
`pair_hessian` uses. Natural units throughout; the density rows are divided by
hc^3, as the fm-based densities of the state are.
"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from eos.general.fermi_integrals import (DEGENERACY, NODES_PER_PANEL,
                                         _gauss_legendre)
from eos.general.modes import electron_potential, muon_potential
from eos.general.pairing import (
    CHARGE, COLOUR_OF_MODE, COOPER_PAIRS, FLAVOUR_LAMBDA_3, FLAVOUR_LAMBDA_8,
    FLAVOUR_OF_MODE, N_MODES,
    RG_PANEL_RATIO, STRANGENESS, VACUUM_NODES_PER_PANEL, active_gaps,
    counterterm_shape, counterterm_shape_derivative,
    counterterm_shape_second_derivative, mode_potentials, pair_hessian,
    pair_nodes,
)
from eos.general.physics_constants import hc3
from eos.general.thermodynamics_leptons import (
    electron_thermo, muon_thermo, neutrino_thermo,
)
from eos.njl.backends.kernel_numba import NUMBA_OK, modes_jacobian
from eos.njl.couplings import vector_self_energy_derivative
from eos.njl.species import DEGENERACY_SEA, FIELDS, POTENTIALS

_PI2 = math.pi ** 2
_GAUSS_X, _GAUSS_W = _gauss_legendre(NODES_PER_PANEL)

#: theta indices
_MU, _M, _DELTA = slice(0, 9), slice(9, 12), slice(12, 15)

#: The columns of `state_jacobian`: every field, then every potential.
COLUMNS = FIELDS + POTENTIALS

#: The counterterm's second Delta-derivative, under the name this module has
#: always offered it by; the closed form lives in `eos.general.pairing`.
_shape_gap_second_derivative = counterterm_shape_second_derivative


# =============================================================================
# THE CLOSED-FORM PIECES
# =============================================================================
def sea_scalar_density_derivative(m, Lambda, g=DEGENERACY_SEA):
    """d rho_s,vac / d m [MeV^2] of `thermodynamics.sea_scalar_density`.

        (g/2 pi^2) [ Lambda R/2 + Lambda m^2/R - (3/2) m^2 arcsinh(Lambda/m) ]

    with R = sqrt(Lambda^2 + m^2). The condensate is phi = -rho_s,vac + ...,
    so this enters the mass rows with the opposite sign.
    """
    if m <= 0.0:
        return 0.0
    R = math.sqrt(Lambda ** 2 + m ** 2)
    return (g / (2.0 * _PI2)) * (0.5 * Lambda * R + Lambda * m ** 2 / R
                                 - 1.5 * m ** 2 * math.asinh(Lambda / m))


def counterterm_jacobian(par, Delta, mu_star):
    """d(n_ct)/d theta (9, 15) and d(gap_ct)/d theta (3, 15) [MeV^2].

    `thermodynamics.counterterm` per pair (eta, i, j) with h = Delta^2 g:

        n_i, n_j  -=  mubar h / pi^2          mubar = (mu*_i + mu*_j)/2
        gap_eta   +=  mubar^2 h' / pi^2

    so d n_i / d mu*_i = d n_i / d mu*_j = -h/(2 pi^2), d n_i / d Delta_eta =
    -mubar h'/pi^2 = -d gap_eta / d mu*_i, and d gap_eta / d Delta_eta =
    mubar^2 h''/pi^2. No mass, no T: nothing else.
    """
    dn = np.zeros((N_MODES, 15))
    dgap = np.zeros((3, 15))
    if not np.any(Delta):
        return dn, dgap
    for eta, i, j in COOPER_PAIRS:
        D = float(Delta[eta])
        if D == 0.0:
            continue
        mubar = 0.5 * (mu_star[i] + mu_star[j])
        h = D ** 2 * counterterm_shape(D, par.Lambda, par.Lambda_medium)
        h1 = counterterm_shape_derivative(D, par.Lambda, par.Lambda_medium)
        h2 = counterterm_shape_second_derivative(D, par.Lambda,
                                                 par.Lambda_medium)
        for row in (i, j):
            dn[row, i] -= 0.5 * h / _PI2
            dn[row, j] -= 0.5 * h / _PI2
            dn[row, 12 + eta] -= mubar * h1 / _PI2
        dgap[eta, i] += mubar * h1 / _PI2
        dgap[eta, j] += mubar * h1 / _PI2
        dgap[eta, 12 + eta] += mubar ** 2 * h2 / _PI2
    return dn, dgap


# =============================================================================
# THE PAIRING HESSIAN UNDER THE RG SPLIT
# =============================================================================
@lru_cache(maxsize=512)
def _vacuum_pair_hessian(M_bytes, Delta_bytes, k_max, nodes_per_panel):
    """`pair_hessian` at mu* = 0, T = 0, memoized on (M, Delta) as
    `thermodynamics._vacuum_pair_block` is.

    The vacuum block is a function of the masses and the gaps alone, so its
    derivatives with respect to the potentials are zero BY CONSTRUCTION, not
    by evaluation: the pass is told to leave them out (`with_mu=False`) and
    returns zero in the mu* columns.
    """
    M = np.frombuffer(M_bytes, dtype=float)
    Delta = np.frombuffer(Delta_bytes, dtype=float)
    zero = np.zeros(N_MODES)
    ph = pair_hessian(M, zero, Delta, 0.0, k_max, nodes_per_panel,
                      quadrature=pair_nodes(M, zero, 0.0, k_max,
                                            nodes_per_panel, RG_PANEL_RATIO),
                      with_mu=False)
    out = tuple(np.ascontiguousarray(block) for block in
                (ph.d_delta_n, ph.d_delta_rho_s, ph.d_gap_kernel))
    for block in out:
        block.flags.writeable = False
    return out


def rg_pair_jacobian(par, M, mu_star, Delta, T, quadrature, crossings):
    """(d delta_n, d delta_rho_s, d gap_kernel) / d theta under the RG split.

    The same three passes as `thermodynamics.rg_pair_block`, differentiated:
    hot(Lambda_UV) - vac(Lambda_UV) + vac(Lambda). The hot pass is taken on
    `quadrature`, the in-medium rule the state's block was integrated on
    (`thermodynamics.rg_pair_rule`), with its Fermi-surface terms at
    `crossings`; the two vacuum passes on `VACUUM_NODES_PER_PANEL`, as the
    block's are. So this is the derivative of the block the residual carries.
    At lambda = 1, or with no gap on, it is the hot pass alone.
    """
    hot = pair_hessian(M, mu_star, Delta, T, par.Lambda_medium,
                       quadrature=quadrature, crossings=crossings)
    if par.lambda_UV == 1.0 or not any(active_gaps(Delta)):
        return hot.d_delta_n, hot.d_delta_rho_s, hot.d_gap_kernel
    M_bytes = np.ascontiguousarray(M, dtype=float).tobytes()
    Delta_bytes = np.ascontiguousarray(Delta, dtype=float).tobytes()
    hi = _vacuum_pair_hessian(M_bytes, Delta_bytes, par.Lambda_medium,
                              VACUUM_NODES_PER_PANEL)
    lo = _vacuum_pair_hessian(M_bytes, Delta_bytes, par.Lambda,
                              VACUUM_NODES_PER_PANEL)
    return tuple(h - a + b for h, a, b in
                 zip((hot.d_delta_n, hot.d_delta_rho_s, hot.d_gap_kernel),
                     hi, lo))


# =============================================================================
# THE JACOBIAN OF ONE STATE
# =============================================================================
@dataclass(frozen=True)
class StateJacobian:
    """The derivatives of one evaluated state against the unknowns `names`.

    fields     (n_f, n) d(field row)/d(unknown), one row per FIELD in
                        `names`, in their order: the mass, gap, colour and
                        vector rows of `thermodynamics.internal_rows`
    dtheta     (15, n)  d(theta)/d(unknown), theta = (mu*_0..8, M, Delta);
                        a name that is not a field or potential of the state
                        (a mode's lepton potential) has a zero column
    dn_theta   (3, 15)  d(n_q/3, n_C, n_S)/d(theta) [MeV^2], natural units

    The conserved densities against the unknowns are `densities`,
    (dn_theta @ dtheta)/hc^3 [fm^-3 per unknown unit].
    """
    fields: np.ndarray
    dtheta: np.ndarray
    dn_theta: np.ndarray

    @property
    def densities(self):
        return (self.dn_theta @ self.dtheta) / hc3


def state_jacobian(par, st, names=COLUMNS):
    """THE analytic Jacobian: the rows of the free fields of the evaluated
    state `st`, and its conserved densities, against the unknowns `names`.

    `names` is the layout of the restriction -- the free fields and whichever
    potentials it frees (every field and potential, `COLUMNS`, by default).
    The derivatives are taken on the 15 block parameters theta first and
    chained through d(theta)/d(unknown) restricted to `names`, so a
    restriction's Jacobian is computed on its own columns rather than cut out
    of a wider product. `st` is an `NJLState`: the masses, gaps, condensates,
    effective potentials and quark density it carries are where the
    derivatives are taken, and its pairing rule is the one they are taken on.
    """
    if not NUMBA_OK:
        raise NotImplementedError("eos.njl's analytic Jacobian needs numba")
    M = np.asarray(st.M, dtype=float)
    Delta = np.asarray(st.Delta, dtype=float)
    mu_star = st.mu_star
    T = st.T
    M_mode = M[FLAVOUR_OF_MODE]
    names = tuple(names)
    column = {name: i for i, name in enumerate(names)}
    n_col = len(names)

    # --- d theta / d x: the 15 block parameters against the unknowns -------
    dtheta = np.zeros((15, n_col))
    for name, args in (("mu_B", (1.0, 0.0, 0.0, 0.0, 0.0)),
                       ("mu_C", (0.0, 1.0, 0.0, 0.0, 0.0)),
                       ("mu_S", (0.0, 0.0, 1.0, 0.0, 0.0)),
                       ("mu_3", (0.0, 0.0, 0.0, 1.0, 0.0)),
                       ("mu_8", (0.0, 0.0, 0.0, 0.0, 1.0))):
        if name in column:
            dtheta[_MU, column[name]] = mode_potentials(*args)
    if "Sigma_V" in column:
        dtheta[_MU, column["Sigma_V"]] = -1.0
    # the octet shifts each flavour by its own generator entry
    if "Sigma_V3" in column:
        dtheta[_MU, column["Sigma_V3"]] = -FLAVOUR_LAMBDA_3[FLAVOUR_OF_MODE]
    if "Sigma_V8" in column:
        dtheta[_MU, column["Sigma_V8"]] = -FLAVOUR_LAMBDA_8[FLAVOUR_OF_MODE]
    for f, name in enumerate(("M_u", "M_d", "M_s")):
        if name in column:
            dtheta[9 + f, column[name]] = 1.0
    for eta in range(3):
        name = f"Delta_{eta + 1}"
        if name in column:
            dtheta[12 + eta, column[name]] = 1.0

    def unit(name):
        e = np.zeros(n_col)
        e[column[name]] = 1.0
        return e

    # --- the blocks' derivatives against theta ----------------------------
    absent = np.array([bool(st.two_flavour and FLAVOUR_OF_MODE[j] == 2)
                       for j in range(N_MODES)])
    ratio = 0.0 if par.lambda_UV == 1.0 else RG_PANEL_RATIO
    K = modes_jacobian(mu_star, M_mode, T, par.Lambda_medium, DEGENERACY,
                       _GAUSS_X, _GAUSS_W, absent, ratio)
    dn = np.zeros((N_MODES, 15))          # d n_j / d theta
    drho = np.zeros((3, 15))              # d rho_s,f / d theta
    for j in range(N_MODES):
        f = FLAVOUR_OF_MODE[j]
        dn[j, j] += K[j, 0]
        dn[j, 9 + f] += K[j, 1]
        drho[f, j] += -K[j, 1]            # d rho_s / d mu = -d n / d M
        drho[f, 9 + f] += K[j, 2]
    pair_n, pair_rho, dkernel = rg_pair_jacobian(
        par, M, mu_star, Delta, T, st.pair_quadrature, st.pair_crossings)
    ct_n, ct_gap = counterterm_jacobian(par, Delta, mu_star)
    dn += pair_n + ct_n
    drho += pair_rho

    # the condensates: phi_f = -rho_s,vac(M_f) + rho_s,f
    dphi = drho.copy()
    for f in range(3):
        dphi[f, 9 + f] -= sea_scalar_density_derivative(M[f], par.Lambda)

    dn_flavour = np.zeros((3, 15))
    for j in range(N_MODES):
        dn_flavour[FLAVOUR_OF_MODE[j]] += dn[j]
    dn_q = dn_flavour.sum(axis=0)

    # --- the field rows, one per free field, in `names` order ---------------
    G_S, Kdet = par.G_S, par.K
    phi = st.phi
    colour = COLOUR_OF_MODE
    c3 = np.where(colour == 0, 1.0, np.where(colour == 1, -1.0, 0.0))
    c8 = np.where(colour == 2, -2.0, 1.0)
    rows = []
    for name in names:
        if name in ("M_u", "M_d", "M_s"):
            # M_f - [m_f - 4 G_S phi_f + 2 K phi_g phi_h]
            f = ("M_u", "M_d", "M_s").index(name)
            g, h = [other for other in range(3) if other != f]
            row = 4.0 * G_S * dphi[f] - 2.0 * Kdet * (phi[h] * dphi[g]
                                                      + phi[g] * dphi[h])
            rows.append(row @ dtheta + unit(name))
        elif name.startswith("Delta_"):
            # Delta_eta/(2 G_D) - kernel_eta + d(omega_ct)/d(Delta_eta)
            eta = int(name[-1]) - 1
            row = -dkernel[eta] + ct_gap[eta]
            rows.append(row @ dtheta + unit(name) / (2.0 * par.G_D))
        elif name == "mu_3":
            rows.append((c3 @ dn) @ dtheta)
        elif name == "mu_8":
            rows.append((c8 @ dn) @ dtheta)
        elif name == "Sigma_V":
            # Sigma_V - dW/dn_q
            rows.append(-vector_self_energy_derivative(par, st.n_q)
                        * (dn_q @ dtheta) + unit(name))
        elif name == "Sigma_V3":
            # Sigma_V3 - 2 G_V8 rho_3,  rho_3 = lambda_3 . n_flavour
            rows.append(-2.0 * par.G_V8
                        * ((FLAVOUR_LAMBDA_3 @ dn_flavour) @ dtheta)
                        + unit(name))
        elif name == "Sigma_V8":
            # Sigma_V8 - 2 G_V8 rho_8,  rho_8 = lambda_8 . n_flavour
            rows.append(-2.0 * par.G_V8
                        * ((FLAVOUR_LAMBDA_8 @ dn_flavour) @ dtheta)
                        + unit(name))

    dn_theta = np.array([dn_q / 3.0, CHARGE @ dn_flavour,
                         STRANGENESS @ dn_flavour])
    return StateJacobian(fields=np.array(rows).reshape(len(rows), n_col),
                         dtheta=dtheta, dn_theta=dn_theta)


def internal_jacobian(par, st, names):
    """The Jacobian of the free field rows against the free fields `names`:
    the fixed-potential restriction, unscaled."""
    return state_jacobian(par, st, names).fields


# =============================================================================
# THE LEPTONS
# =============================================================================
#: Relative central-difference step on the lepton potentials.
_LEPTON_STEP = 1.0e-5


def _dn_dmu(thermo, mu, T):
    """dn/dmu [fm^-3 MeV^-1] of one lepton species, by central difference."""
    h = _LEPTON_STEP * max(abs(mu), T, 1.0)
    return (thermo(mu + h, T).n - thermo(mu - h, T).n) / (2.0 * h)


def lepton_derivatives(mu_C, mu_nue, T, flags):
    """d(n_charged, n_Le)/d(mu_C, mu_nue) of `solver.lepton_block`, as a
    2 x 2 array [[dn_ch/dmu_C, dn_ch/dmu_nue], [dn_Le/dmu_C, dn_Le/dmu_nue]].

    The block is n_charged = n_e(mu_e) + n_mu(mu_mu), n_Le = n_e + n_nu(mu_nue)
    with mu_e = mu_nue - mu_C and mu_mu = mu_e - mu_nue = -mu_C, so every
    entry is one species' dn/dmu times a sign.
    """
    mu_e = electron_potential(mu_C, mu_nue)
    de = _dn_dmu(electron_thermo, mu_e, T)
    dm = (_dn_dmu(muon_thermo, muon_potential(mu_e, mu_nue), T)
          if flags.muons else 0.0)
    dnu = _dn_dmu(neutrino_thermo, mu_nue, T) if mu_nue != 0.0 else 0.0
    return np.array([[-de - dm, de],
                     [-de, de + dnu]])


# =============================================================================
# A FIXED-DENSITY MODE
# =============================================================================
def residual_jacobian(x, names, par, flags, spec, pattern, n_B, T, state):
    """d(residual)/dx of `eos.njl.solver.residual`, columns in `names`.

    `names` is `solver.unknown_slots(par, spec, pattern)` and `state` the
    `NJLState` at x -- a Newton step has just evaluated the residual there.
    The field rows are `state_jacobian`'s on these columns; the mode's rows
    follow in `solver.mode_rows` order: the baryon density, the charge row
    (held Y_C, or neutrality against the leptons), the strangeness row where
    Y_S is held (at T = 0 and Y_S = 0 the threshold row mu*_s = M_s), and the
    electron lepton number where Y_Le is held. Returns the
    (n_rows, n_unknowns) array; the caller divides the rows by their scales.
    """
    x = np.asarray(x, dtype=float)
    names = tuple(names)
    got = dict(zip(names, x))
    mu_C, mu_nue = got["mu_C"], got.get("mu_nue", 0.0)
    sj = state_jacobian(par, state, names)
    dtheta = sj.dtheta
    dn_B, dn_C, dn_S = sj.dn_theta

    def unit(name):
        e = np.zeros(len(names))
        e[names.index(name)] = 1.0
        return e

    rows = list(sj.fields)
    rows.append((dn_B @ dtheta) / hc3)

    lep = None
    if not spec.is_fixed("C") or spec.is_fixed("L_e"):
        lep = lepton_derivatives(mu_C, mu_nue, T, flags)
    if spec.is_fixed("C"):
        rows.append(((dn_C - spec.targets["Y_C"] * dn_B) @ dtheta) / hc3)
    else:
        row = (dn_C @ dtheta) / hc3 - lep[0, 0] * unit("mu_C")
        if "mu_nue" in names:
            row -= lep[0, 1] * unit("mu_nue")
        rows.append(row)
    if spec.is_fixed("S"):
        if T == 0.0 and spec.targets["Y_S"] == 0.0:
            a = int(np.argmax(state.mu_star[6:9]))
            rows.append(dtheta[6 + a] - unit("M_s"))
        else:
            rows.append(((dn_S - spec.targets["Y_S"] * dn_B) @ dtheta) / hc3)
    if spec.is_fixed("L_e"):
        row = -spec.targets["Y_Le"] * (dn_B @ dtheta) / hc3
        row += lep[1, 0] * unit("mu_C") + lep[1, 1] * unit("mu_nue")
        rows.append(row)
    return np.array(rows)
