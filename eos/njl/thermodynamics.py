"""Quantities of the three-flavour NJL model computed FROM the state.

The state is (M_u, M_d, M_s; Delta_1, Delta_2, Delta_3; Sigma_V, Sigma_V3,
Sigma_V8; the mode potentials; T): three constituent masses from the gap
equation, three diquark gaps, the singlet and the two octet vector
self-energies, and the potentials that follow from
(mu_B, mu_C, mu_S, mu_3, mu_8). This module takes that state and returns
everything else -- the medium integrals, the Dirac sea, the condensates,
Omega, eps, s, the conserved-charge sums and the residuals that the state must
satisfy. IT NEVER KNOWS WHICH EQUILIBRIUM MODE IT IS IN; imposing beta
equilibrium or a charge fraction is `eos.njl.solver`.

The one thing it does close on its own is the model's INTERNAL
self-consistency -- masses, gaps, vector self-energy and, when the phase is
paired, the two colour potentials that make it colour-neutral. That is the
phase-adapter contract of CLAUDE.md section 5 seen from inside: colour
neutrality is a structural property of a colour-superconducting phase, not a
condition a caller chooses, so `thermo_from_mu` closes it and `eos.mixed`
never learns that mu_3 and mu_8 exist.

Reading order, which is the physics: the quadrature of one mode as a cut
Fermi gas, the Dirac sea, the condensates and the
masses they determine, the counterterm and the RG split of the pairing block,
the vacuum, the assembly of one state, then the unknowns, the rows and their
scales -- written once for every solve in the model -- and the solve at fixed
potentials.

Three things here are specific to a CUT theory and are the ones that go wrong
quietly:

  * P COMES FROM THE LOGARITHM FORM. The two standard pressure integrals differ
    by a surface term that vanishes only when the integrand does at the upper
    limit -- which is true at T = 0 below the cutoff and false everywhere else.
    The k^4/E form is 10% low at T = 30 MeV and 40% low at T = 50 MeV. Both
    forms and the closed-form difference between them are
    `eos.general.fermi_integrals`, the fourth method in the one home the Fermi
    integrals of this repository have (CLAUDE.md section 7);
  * the medium integral is not a spectator. At T = 0 unpaired it is
    self-limiting at k_F, but at T > 0, and in ANY paired phase, the Fermi
    surface is smeared and the cutoff enters. That is what lambda = Lambda_UV/
    Lambda answers: the Dirac sea keeps Lambda, the medium runs to Lambda_UV,
    and `counterterm` cancels the logarithm a paired medium picks up on the
    way. lambda = 1 makes that counterterm identically zero and is the
    conventional sharp-cutoff model;
  * the paired densities, scalar densities and entropy are NOT the unpaired
    Fermi integrals. Those corrections come from `eos.general.pairing`.

The model is the standard three-flavour NJL of Rehberg, Klevansky and Huefner,
Phys. Rev. C 53, 410 (1996), with the diquark channel of Ruester et al.,
Phys. Rev. D 72, 034004 (2005); `njl.tex` writes out every equation below and
`docs/njl_csc_implementation.md` is the implementation specification this
follows.

Units are natural inside this module: momenta, masses and potentials in MeV,
densities in MeV^3, Omega, P and eps in MeV^4. The fm-based public boundary is
`eos.njl.api`.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np

from eos.general.fermi_integrals import (
    ABSENT, DEGENERACY, NODES_PER_PANEL, TAIL_STEPS, THERMAL_COLLAR,
    ModeThermo, _gauss_legendre, kinetic_thermo, surface_term,
)
from eos.general.pairing import (
    CHARGE, COOPER_PAIRS, FLAVOUR_LAMBDA_3, FLAVOUR_LAMBDA_8, FLAVOUR_OF_MODE,
    N_MODES, RG_PANEL_RATIO, STRANGENESS, VACUUM_NODES_PER_PANEL, active_gaps,
    colour_densities, counterterm_shape, counterterm_shape_derivative,
    gapless_breakpoints, mode_potentials, pair_block, pair_nodes, panel_nodes,
    pattern_mask, pattern_seed, realised_pattern,
)
from eos.general.physics_constants import hc3
from eos.general.solve import (RESIDUAL_TOL, newton_polish, newton_solve,
                               solve_system)
from eos.njl.couplings import (has_octet, has_vector, octet_densities,
                               octet_energy, octet_self_energy, vector_energy,
                               vector_self_energy)
from eos.njl.parameters import Parameters
from eos.njl.species import DEGENERACY_SEA, FIELDS, POTENTIALS

# The counterterm's closed forms and the six Cooper pairs live in
# `eos.general.pairing`, beside the pairing block they regularize; these are
# the names this module has always offered them under.
PAIRS = COOPER_PAIRS
_shape_gap_derivative = counterterm_shape_derivative

# `backends/` is optional: CLAUDE.md section 5 defines it by the property that
# deleting it changes no number, only the time they take. With it gone, or
# with numba absent, `backend="fast"` raises and the reference path below is
# the whole story.
try:
    from eos.njl.backends.kernel_numba import NUMBA_OK, modes_thermo
except ImportError:                       # pragma: no cover - backends/ removed
    NUMBA_OK = False
    modes_thermo = None
# The analytic Jacobian of the field rows, for `backend="fast"`. Same rule:
# without it every fixed-potential solve differences its rows, and every
# number is the same.
try:
    from eos.njl.backends.jacobian import internal_jacobian
except ImportError:                       # pragma: no cover - backends/ removed
    internal_jacobian = None

_PI2 = math.pi ** 2

#: The reference Gauss-Legendre rule handed to the jitted backend. Memoized in
#: `eos.general.fermi_integrals`, so the two flavours quadrature on the same
#: nodes and cannot drift apart in the rule itself.
_GAUSS_X, _GAUSS_W = _gauss_legendre(NODES_PER_PANEL)

#: Damping of the fixed-point iteration on the masses. A root finder on the
#: condensates diverges here -- during development it returned masses that
#: INCREASE with density -- because the gap equation's map is contractive only
#: when it is damped. 0.3 is robust across the whole mu_B range at every
#: vector variant tested.
MASS_DAMPING = 0.3

#: Iteration bound and residual gate of the vacuum fixed point [MeV].
MAX_VACUUM_ITER = 4000
VACUUM_TOL = 1.0e-12


# =============================================================================
# ONE MODE AS A CUT FERMI GAS: THE QUADRATURE
# =============================================================================
def medium_panel_ratio(par):
    """The geometric panel refinement of the medium integrals: none at
    lambda = 1, `RG_PANEL_RATIO` when the medium runs to Lambda_UV."""
    return 0.0 if par.lambda_UV == 1.0 else RG_PANEL_RATIO


def medium_rule(par, mu_star, M, T, nodes_per_panel=NODES_PER_PANEL):
    """(k, w): the quadrature of one mode's cut Fermi integrals [MeV].

    Panels break at the mode's Fermi momentum and, at T > 0, at +- 25 T
    around it (`eos.general.fermi_integrals.panel_nodes`) -- and, when the
    medium runs to Lambda_UV = lambda Lambda with lambda > 1, at the FIXED
    geometric points Lambda_UV/2, Lambda_UV/4, ..., Lambda_UV/2^8.

    WHY THE GEOMETRIC POINTS. A mode below threshold has no Fermi momentum to
    break at, and a heavy mode just above it has one whose +-25 T collar
    spans only ~7 T in energy (k^2/2M): at T > 0 either has a thermal tail a
    few hundred MeV deep that ONE 24-node panel over the rest of
    [0, Lambda_UV = 6023 MeV] undersamples. Measured on the s modes of a 2SC
    state at `rg_njl1`, (mu_B, mu_C, T) = (1500, -240, 10) MeV, 4 MeV below
    threshold: the single panel puts their density 4.5% low; with the
    geometric points it agrees with 128 nodes per panel to 1e-15. It moved
    that state's Delta_3 and M_s by 0.006 and 0.086 MeV, onto the MUSES NJL
    module's, and the Maxwell relation dn_B/dT = ds/dmu_B at (1500, -60, 10)
    from 1e-5 to 5e-7.

    WHY FIXED. The pairing pass places its geometric points down to the
    highest Fermi breakpoint (`pair_nodes(max_panel_ratio=...)`), so the set
    of points changes discretely as that breakpoint moves past one of them.
    For the medium that jump is the quadrature error of a tail e^-7 small,
    about 1e-11 relative, and it is enough: a differenced Jacobian steps
    across it, and seven cold fixed-potential points of the snapshot at
    T = 10 MeV stalled at 1e-9 to 3e-6 on the reference backend. A fixed set
    only ever slides a Fermi edge past a geometric point, which is continuous.
    ONLY AT T > 0, and only at lambda > 1. At T = 0 there is no thermal tail:
    a mode below threshold is absent and one above it is a step cut at k_F, so
    points above k_F integrate zeros and points below it only re-split a
    polynomial -- and doing so moved knife-edge T = 0 solves (the reference
    CFL candidate at the onset of its branch, a mixed-phase point of the
    2SC/CFL pair) onto other roots. At lambda = 1 the cutoff is within a
    factor two of the Fermi scale and nothing is added either.
    `backends/kernel_numba._edges` builds the same panels.
    """
    k_F = math.sqrt(mu_star ** 2 - M ** 2) if abs(mu_star) > abs(M) else 0.0
    if par.lambda_UV == 1.0 or T <= 0.0:
        return panel_nodes([k_F] if k_F > 0.0 else [], T, par.Lambda_medium,
                           nodes_per_panel)
    # Every breakpoint is written out and handed over at T = 0, so that
    # `panel_nodes` adds no collar of its own around the geometric points.
    breaks = [k_F] if k_F > 0.0 else []
    if k_F > 0.0 and T > 0.0:
        breaks += [k_F - THERMAL_COLLAR * T, k_F + THERMAL_COLLAR * T]
    breaks += [par.Lambda_medium / RG_PANEL_RATIO ** n
               for n in range(1, TAIL_STEPS + 1)]
    return panel_nodes(breaks, 0.0, par.Lambda_medium, nodes_per_panel)


# =============================================================================
# THE DIRAC SEA
# =============================================================================
def sea_scalar_density(m, Lambda, g=DEGENERACY_SEA):
    """The vacuum scalar density of one flavour [MeV^3], in closed form.

        (g/2 pi^2) m/2 [ Lambda sqrt(Lambda^2 + m^2)
                       - m^2 arcsinh(Lambda/m) ]

    Degeneracy g = 2 N_c = 6: spin times colour, because the sea is not
    resolved by colour -- the gap matrix is, the vacuum is not.
    """
    if m <= 0.0:
        return 0.0
    R = math.sqrt(Lambda ** 2 + m ** 2)
    return (g / (2.0 * _PI2)) * 0.5 * m * (Lambda * R
                                           - m ** 2 * math.asinh(Lambda / m))


def sea_energy(m, Lambda, g=DEGENERACY_SEA):
    """The vacuum (Dirac sea) energy density of one flavour [MeV^4].

        (g/2 pi^2) (1/8) [ Lambda (2 Lambda^2 + m^2) sqrt(Lambda^2 + m^2)
                         - m^4 arcsinh(Lambda/m) ]

    It enters BOTH Omega and eps with the same sign, which is what makes the
    vacuum constant identical in the two and Euler hold after subtracting it.
    """
    R = math.sqrt(Lambda ** 2 + m ** 2)
    asinh = math.asinh(Lambda / m) if m > 0.0 else 0.0
    return (g / (2.0 * _PI2)) * 0.125 * (Lambda * (2.0 * Lambda ** 2 + m ** 2) * R
                                         - m ** 4 * asinh)


def f_pi(M, Lambda):
    """The pion decay constant from the quark loop [MeV].

        f_pi^2 = 2 M^2 I_2 ,
        I_2 = (N_c/4 pi^2) [ arcsinh(Lambda/M) - Lambda/sqrt(Lambda^2 + M^2) ]

    The vacuum-fit diagnostic: 92.391 MeV at the RKH point against the
    published 92.4.
    """
    R = math.sqrt(Lambda ** 2 + M ** 2)
    I2 = (3.0 / (4.0 * _PI2)) * (math.asinh(Lambda / M) - Lambda / R)
    return math.sqrt(2.0 * M ** 2 * I2)


# =============================================================================
# CONDENSATES, AND THE MASSES THEY DETERMINE
# =============================================================================
def condensates(par, M, medium_rho_s=(0.0, 0.0, 0.0)):
    """phi_f = <qbar_f q_f> [MeV^3] per flavour, negative in the broken phase.

        phi_f = -rho_s,vac(M_f) + sum_a rho_s,med(f, a)

    the Dirac sea's scalar density, which the medium's own occupation
    subtracts from mode by mode. The three colours of one flavour are summed
    here, so the medium sum carries the same degeneracy 2 x 3 as the sea.
    """
    return np.array([-sea_scalar_density(M[i], par.Lambda) + medium_rho_s[i]
                     for i in range(3)])


def masses_from_condensates(par, phi):
    """The gap equation's right-hand side: M_f from the condensates [MeV].

        M_u = m_u - 4 G_S phi_u + 2 K phi_d phi_s        (and cyclic)

    THE DETERMINANT CROSS-TERMS ARE PART OF IT. Dropping the 2 K phi phi piece
    -- or mis-signing it -- is the single most common transcription error in
    this model, and it leaves a mass equation that still converges and still
    looks like NJL. Note that the convenient field-energy identity
    2 G_S sum phi^2 = sum (M - m)^2/(8 G_S) holds ONLY at K = 0, where it is
    exact to 4e-16; with the determinant on it fails by 34%.
    """
    m = par.current_masses
    G_S, K = par.G_S, par.K
    return np.array([
        m[0] - 4.0 * G_S * phi[0] + 2.0 * K * phi[1] * phi[2],
        m[1] - 4.0 * G_S * phi[1] + 2.0 * K * phi[0] * phi[2],
        m[2] - 4.0 * G_S * phi[2] + 2.0 * K * phi[0] * phi[1],
    ])


def condensate_energy(par, phi):
    """C = 2 G_S sum_f phi_f^2 - 4 K phi_u phi_d phi_s [MeV^4].

    The cost of the quark-antiquark condensates. It enters Omega and eps with
    the SAME sign, which is the second half of why the vacuum constant cancels
    out of Euler.
    """
    return (2.0 * par.G_S * float(np.sum(np.asarray(phi) ** 2))
            - 4.0 * par.K * float(phi[0] * phi[1] * phi[2]))


# =============================================================================
# THE RG-CONSISTENT COUNTERTERM
# =============================================================================
# Taking the medium integral to Lambda_UV >> Lambda is what removes the cutoff
# artifacts (Gholami, Hofmann and Buballa, Phys. Rev. D 111, 014021 (2025),
# arXiv:2408.06704), but the medium part of a PAIRED phase then carries a
# logarithmic divergence, -(1/pi^2) sum_pairs mubar_ij^2 Delta_eta^2
# ln Lambda_UV, which the massless counterterm below cancels exactly. Its shape
# g(Delta) (`eos.general.pairing.counterterm_shape`), the six Cooper pairs it is
# summed over and the quadrature rules of the RG split are the pairing sector's
# and live in `eos.general.pairing`, where the scheme choice -- massless,
# the MUSES module's 'analytic' spelling -- is documented; this module supplies
# the two cutoffs and assembles them into Omega, the densities and the gap
# equations. lambda = 1 makes the shape identically zero, which is why
# `lambda_UV` is the regularization switch and there is no second flag beside
# it.


def counterterm(par, Delta, mu_star):
    """The counterterm block: (omega, n, gap).

    `omega` [MeV^4] is its contribution to Omega,

        omega = (1/pi^2) sum_pairs mubar_ij^2 Delta_eta^2 g(Delta_eta)

    with `mubar_ij = (mu*_i + mu*_j)/2` the mean EFFECTIVE potential of the
    pair -- effective because it is the potential that appears in the
    dispersion relations the counterterm was derived from.

    `n` [MeV^3] is the density it carries, n_j = -dOmega/dmu*_j, which every
    conserved charge and both neutrality conditions are then built from; and
    `gap` [MeV^3] is d(omega)/d(Delta_eta), which the gap equation needs. A
    counterterm added to Omega alone would leave Euler violated and the gaps
    solving the wrong equation, and both failures look like a plausible EoS.

    It carries no explicit T and no mass -- the massless scheme sets M = 0 --
    so it contributes to neither the entropy nor the scalar density.
    """
    omega = 0.0
    n = np.zeros(N_MODES)
    gap = np.zeros(3)
    if not np.any(Delta):
        return omega, n, gap

    for eta, i, j in COOPER_PAIRS:
        D = float(Delta[eta])
        if D == 0.0:
            continue
        mubar = 0.5 * (mu_star[i] + mu_star[j])
        g = counterterm_shape(D, par.Lambda, par.Lambda_medium)

        omega += mubar ** 2 * D ** 2 * g / math.pi ** 2
        # -d/dmu*_i and -d/dmu*_j, with d(mubar)/d(mu*) = 1/2 on each
        share = mubar * D ** 2 * g / math.pi ** 2
        n[i] -= share
        n[j] -= share
        gap[eta] += mubar ** 2 * counterterm_shape_derivative(
            D, par.Lambda, par.Lambda_medium) / math.pi ** 2
    return omega, n, gap


@lru_cache(maxsize=512)
def _vacuum_pair_block(M_bytes, Delta_bytes, k_max, nodes_per_panel, backend):
    """The pairing block at mu* = 0, T = 0, memoized on (M, Delta).

    The vacuum half of the RG split depends on the masses and the gaps and on
    NOTHING else -- not the potentials, not mu_3 or mu_8, not Sigma_V, not T.
    A numerically differenced Jacobian perturbs one unknown at a time, so every
    column that moves a potential rather than a mass or a gap asks for a block
    that has just been computed. Measured hit rate on a 250-point 2SC sweep:
    41%, for a 1.26x speedup on the whole table.

    Keyed on the arrays' bytes because a cache key must be hashable, and the
    returned arrays are sealed read-only because the cache hands every caller
    the same object (CLAUDE.md section 6 allows exactly this: a read-only cache
    keyed by immutable parameters).
    """
    M = np.frombuffer(M_bytes, dtype=float)
    Delta = np.frombuffer(Delta_bytes, dtype=float)
    zero = np.zeros(N_MODES)
    block = pair_block(M, zero, Delta, 0.0, k_max, backend=backend,
                       quadrature=pair_nodes(M, zero, 0.0, k_max,
                                             nodes_per_panel,
                                             RG_PANEL_RATIO))
    for name in ("delta_n", "delta_rho_s", "gap_kernel"):
        getattr(block, name).flags.writeable = False
    return block


def rg_pair_rule(par, M, mu_star, Delta, T, nodes_per_panel=NODES_PER_PANEL):
    """(quadrature, crossings) of the in-medium pairing pass [MeV].

    The panel-split Gauss-Legendre rule the pairing block of THIS state is
    integrated on, and the momenta where a quasiparticle branch crosses zero
    (`eos.general.pairing.gapless_breakpoints`), which the rule breaks at.
    Built once per state and carried on it (`NJLState.pair_quadrature`,
    `pair_crossings`), so the analytic Jacobian differentiates the integral on
    the very rule the residual evaluated it on and does not scan for the
    crossings a second time. (None, None) with no gap on: there is no pairing
    pass to integrate.

    Breakpoints at every Fermi momentum k_F,j = sqrt(mu*_j^2 - M_f^2), at the
    crossings -- in a gapless state the T = 0 occupation steps there -- and,
    at T > 0, at the +-25 T thermal collars. At lambda > 1 the panels are
    refined geometrically up to Lambda_UV (`RG_PANEL_RATIO`): Lambda_UV sits a
    decade above every Fermi momentum, so the default layout leaves the whole
    tail in ONE panel and mis-integrates its 1/p decay by 4e-7 relative --
    enough to make a warm-started table and a cold point solve disagree past
    their convergence gate. The geometric panels cost the same node count and
    bring it to 3e-13.
    """
    if not any(active_gaps(Delta)):
        return None, None
    M_mode = np.asarray(M, dtype=float)[FLAVOUR_OF_MODE]
    mu_star = np.asarray(mu_star, dtype=float)
    inside = np.abs(mu_star) > M_mode
    kF = np.sqrt(np.maximum(mu_star[inside] ** 2 - M_mode[inside] ** 2, 0.0))
    crossings = gapless_breakpoints(M, mu_star, Delta, par.Lambda_medium)
    ratio = None if par.lambda_UV == 1.0 else RG_PANEL_RATIO
    rule = panel_nodes(np.concatenate([kF, crossings]), T, par.Lambda_medium,
                       nodes_per_panel, ratio)
    return rule, crossings


def rg_pair_block(par, M, mu_star, Delta, T,
                  nodes_per_panel=NODES_PER_PANEL, quadrature=None,
                  backend="reference"):
    """The pairing block under the RG-consistent split.

    Eq. (42) of Gholami et al. regularizes the VACUUM at Lambda and the medium
    remainder `A - A_vac` at Lambda_UV -- and `A_vac(chi)` is the vacuum at the
    SAME condensates, gaps included. The Delta-dependent Dirac sea is therefore
    a vacuum quantity and keeps the vacuum cutoff; only what is left of the
    pairing correction runs to Lambda_UV:

        block = [ hot(Lambda_UV) - vac(Lambda_UV) ] + vac(Lambda)

    where `vac` is the same block at mu* = 0, T = 0. Omitting it does not cost
    accuracy, it costs the scheme: the remainder then diverges QUADRATICALLY in
    Lambda_UV rather than logarithmically, and no counterterm of the published
    form can cancel that. Measured at (M_s, Delta_3) = (250, 100) MeV, the
    subtraction turns a drift of -5.9e11 MeV^4 between lambda = 5 and 40 into a
    logarithm whose slope agrees with `counterterm` to 0.1%.

    The two vacuum blocks are nested, so their difference is formally one
    integral over the shell [Lambda, Lambda_UV] -- one pass instead of two, and
    96 nodes instead of 384. It is NOT taken that way: measured, the shell form
    agrees to 1.8e-16 in delta_omega and bit for bit in gap_kernel, yet leaves
    the mu_B = 1500 MeV, eta_D = 1 2SC solve stalled at a residual of 9.0e-9
    where the two nested passes reach 7.6e-15. The two rules have the SAME
    delta_rho_s accuracy (1.2e-9 either way), so what the nesting buys is not
    accuracy but a quadrature error that cancels between the two blocks, and
    the mass residual is what notices. Three passes is the price.

    The two vacuum passes are cheaper than the hot one, though: they run on
    `VACUUM_NODES_PER_PANEL` (12) where the hot pass runs on `nodes_per_panel`
    (24 by default), because a mu* = 0, T = 0 integrand has no Fermi surface
    and no thermal collar to resolve. The nesting does not need the three
    passes to share nodes -- measured, the decoupled rule takes the same Newton
    steps and delivers the same rows -- only needs the residual and its
    Jacobian (`backends.jacobian.rg_pair_jacobian`) on the SAME vacuum rule,
    which is why both read the one constant.

    At lambda = 1 the two vacuum blocks are the same integral and the whole
    expression collapses to `hot(Lambda)`, which is returned directly -- so
    conventional sharp-cutoff regularization costs exactly one quadrature pass
    and reproduces its numbers bit for bit.

    `quadrature` is the in-medium rule of `rg_pair_rule`, if the caller holds
    it already; None builds it here.
    """
    if quadrature is None:
        quadrature, _ = rg_pair_rule(par, M, mu_star, Delta, T,
                                     nodes_per_panel)
    if par.lambda_UV == 1.0 or not any(active_gaps(Delta)):
        return pair_block(M, mu_star, Delta, T, par.Lambda_medium,
                          nodes_per_panel=nodes_per_panel,
                          quadrature=quadrature, backend=backend)

    hot = pair_block(M, mu_star, Delta, T, par.Lambda_medium, backend=backend,
                     quadrature=quadrature)
    M_bytes = np.ascontiguousarray(M, dtype=float).tobytes()
    Delta_bytes = np.ascontiguousarray(Delta, dtype=float).tobytes()
    hi = _vacuum_pair_block(M_bytes, Delta_bytes, par.Lambda_medium,
                            VACUUM_NODES_PER_PANEL, backend)
    lo = _vacuum_pair_block(M_bytes, Delta_bytes, par.Lambda,
                            VACUUM_NODES_PER_PANEL, backend)
    return replace(
        hot,
        delta_omega=hot.delta_omega - hi.delta_omega + lo.delta_omega,
        delta_n=hot.delta_n - hi.delta_n + lo.delta_n,
        delta_rho_s=hot.delta_rho_s - hi.delta_rho_s + lo.delta_rho_s,
        delta_s=hot.delta_s - hi.delta_s + lo.delta_s,
        gap_kernel=hot.gap_kernel - hi.gap_kernel + lo.gap_kernel,
    )


# =============================================================================
# THE VACUUM
# =============================================================================
@dataclass(frozen=True)
class Vacuum:
    """The vacuum solution: the constants every state is measured against.

    `Omega` and `eps` must be EQUAL -- the same combination of the sea and the
    condensate cost, with no medium, no pairing and no vector term to
    distinguish them. `vacuum_solution` asserts it, because three assembly
    bugs found during development of this model all showed up first as those
    two numbers drifting apart.
    """
    M: np.ndarray                # constituent masses [MeV]
    phi: np.ndarray              # condensates [MeV^3]
    Omega: float                 # [MeV^4]
    eps: float                   # [MeV^4]
    f_pi: float                  # [MeV]


def vacuum_solution(par, M0=(350.0, 350.0, 550.0)):
    """The chirally broken vacuum, by a DAMPED FIXED POINT on the masses.

        M <- M + lambda (M_new[phi(M)] - M) ,   lambda = 0.3

    and not a root finder on the condensates: `fsolve` on phi diverged during
    development, returning masses that increase with density. At the RKH set
    this reproduces the published vacuum with no fitting at all --
    M_u = 367.648 (published 367.7), M_s = 549.479 (549.5),
    (-phi_u)^(1/3) = 241.946 (241.9), (-phi_s)^(1/3) = 257.688 (257.7) and
    f_pi = 92.391 MeV (92.4).

    MEMOIZED on the six numbers it depends on -- Lambda, G_S Lambda^2,
    K Lambda^5 and the three current masses -- and on M0. The vacuum is a pure
    function of those: no medium, no mode, no temperature, and no diquark or
    vector coupling, which do not act at mu = T = 0. Keying on them alone,
    rather than on the whole set, is what lets an inference run that varies
    eta_D or the vector sector reuse one vacuum; `solve` asks for it once per
    solved point, and at 1.475 ms it is 4.5 times one `state_at` and 12.8% of
    an unpaired table. The key is a frozen `Parameters` carrying those six
    fields, so this is the read-only cache keyed by immutable parameters that
    CLAUDE.md section 6 allows, and it returns the SAME object rather than an
    equal one: the arrays are therefore made read-only, as `_gauss_legendre`
    does with its rule, so no caller can poison a vacuum every later point
    will read.
    """
    vacuum_par = Parameters(Lambda=par.Lambda, GS_Lambda2=par.GS_Lambda2,
                            K_Lambda5=par.K_Lambda5, m_u=par.m_u, m_d=par.m_d,
                            m_s=par.m_s)
    return _vacuum_solution(vacuum_par, tuple(float(m) for m in M0))


@lru_cache(maxsize=32)
def _vacuum_solution(par, M0):
    """`vacuum_solution`'s cached core; `M0` is a tuple so it can be a key.

    The bound is what keeps an inference run -- which varies `par` every call
    and therefore misses every time -- from growing a cache it never reads.
    """
    M = np.array(M0, dtype=float)
    for _ in range(MAX_VACUUM_ITER):
        phi = condensates(par, M)
        M_new = masses_from_condensates(par, phi)
        step = M_new - M
        M = M + MASS_DAMPING * step
        if np.max(np.abs(step)) < VACUUM_TOL:
            break
    else:
        raise RuntimeError("the NJL vacuum fixed point did not converge in "
                           f"{MAX_VACUUM_ITER} iterations")

    phi = condensates(par, M)
    sea = sum(sea_energy(M[i], par.Lambda) for i in range(3))
    C = condensate_energy(par, phi)
    Omega = -sea + C
    # The cache hands the SAME object to every caller, so the arrays are
    # sealed: an in-place write would otherwise reach every point solved after
    # it. Same protection, and same reason, as `_gauss_legendre`'s rule.
    M.flags.writeable = False
    phi.flags.writeable = False
    return Vacuum(M=M, phi=phi, Omega=Omega, eps=Omega, f_pi=f_pi(M[0], par.Lambda))


def bag_constant(par, vac=None):
    """The FULLY RESTORED bag [MeV^4]: Omega at the current masses minus Omega
    at the broken-phase ones.

    Omega at fixed masses, evaluated at the CURRENT (restored) masses minus at
    the broken-phase ones. It is a DERIVED quantity here, not an input the way
    a bag constant is in a bag model, and it is reported because the
    colour-dielectric companion model quotes its own B_g + B_chi against it:
    (228.93 MeV)^4 = 357.49 MeV/fm^3 at the RKH set. It is the quantity Kojo,
    Powell, Song and Baym call B_q^NJL, Phys. Rev. D 91, 045003 (2015)
    [arXiv:1412.1108] Eq. (28), who get 284 MeV/fm^3 = (219 MeV)^4 for the HK
    set by the same formula.

    THIS IS NOT THE `B_eff` OF THE NJL LITERATURE, and the names collide.
    There, B_eff = B_0 - B(n) is DENSITY DEPENDENT: B_0 is the constant this
    model subtracts at every point (`Vacuum.Omega`, up to sign) and B(n) is the
    same combination of sea and condensate energies evaluated at the IN-MEDIUM
    masses -- Logoteta, Bombaci, Providencia and Vidana, Phys. Rev. D 85,
    023003 (2012) [arXiv:1203.4159] Eqs. (20)-(21). For THIS parameter set
    their B_eff runs 90-195 MeV/fm^3 over the pressures a star reaches (their
    Fig. 3), against the 357.49 MeV/fm^3 here, because at those densities the
    strange condensate is still largely intact while this function melts all
    three down to the current masses. Comparing a surface energy against the
    number below rather than against theirs overstates the bag by a factor of
    two to four. Same disease, and the same fix, as `chi_diel` in
    `eos.ccdm`: two quantities, one name, so the name says which.
    """
    if vac is None:
        vac = vacuum_solution(par)
    m = np.array(par.current_masses, dtype=float)
    phi_restored = condensates(par, m)
    Omega_restored = (-sum(sea_energy(m[i], par.Lambda) for i in range(3))
                      + condensate_energy(par, phi_restored))
    return Omega_restored - vac.Omega


# =============================================================================
# ONE SOLVED STATE
# =============================================================================
@dataclass(frozen=True)
class NJLState:
    """Everything one state of NJL matter is, in natural units.

    MATTER ONLY: no leptons, no photons. Those are shared by the system rather
    than owned by the phase, and `eos.njl.solver` adds them.

    The three residual arrays are what a solve drives to zero, carried on the
    state so that a caller can see how well the state it was handed is
    actually solved:

        mass_residual   M_f - [m_f - 4 G_S phi_f + 2 K phi_g phi_h]
        gap_residual    Delta_eta/(2 G_D) - kernel_eta, on the FREE gaps
        vector_residual Sigma_V - dW/dn_q
        octet_residual  (Sigma_V3 - 2 G_V8 rho_3, Sigma_V8 - 2 G_V8 rho_8)

    `n_3` and `n_8` are the colour densities that colour neutrality sets to
    zero. In an unpaired region both vanish identically at mu_3 = mu_8 = 0, so
    they are not solved for there -- letting a root finder hunt for mu_8 in an
    unpaired phase is a documented way to lose an afternoon.
    """
    T: float
    M: np.ndarray                       # [MeV]
    Delta: np.ndarray                   # [MeV]
    Sigma_V: float                      # [MeV]
    mu_B: float
    mu_C: float
    mu_S: float
    mu_3: float
    mu_8: float
    mu_modes: np.ndarray                # physical mode potentials [MeV]
    mu_star: np.ndarray                 # mu_modes - vector shift [MeV]
    phi: np.ndarray                     # condensates [MeV^3]
    n_modes: np.ndarray                 # [MeV^3]
    n_flavour: np.ndarray               # [MeV^3]
    n_q: float
    n_B_nat: float
    n_C_nat: float
    n_S_nat: float
    n_3: float
    n_8: float
    Omega: float                        # vacuum-subtracted [MeV^4]
    P_nat: float                        # = -Omega [MeV^4]
    eps_nat: float                      # vacuum-subtracted [MeV^4]
    s_nat: float                        # [MeV^3]
    mu_dot_n: float                     # sum_j mu_j n_j [MeV^4]
    mass_residual: np.ndarray
    gap_residual: np.ndarray
    vector_residual: float
    pattern: str
    gapless: bool
    delta_omega: float                  # the pairing correction alone [MeV^4]
    pair_cost: float                    # sum_eta Delta^2/(4 G_D) [MeV^4]
    #: The in-medium pairing rule this state was integrated on and the
    #: zero-crossing momenta it breaks at [MeV] (`rg_pair_rule`); None with
    #: no gap on. Carried so the analytic Jacobian differentiates the SAME
    #: integral the rows were evaluated on.
    pair_quadrature: tuple = None
    pair_crossings: np.ndarray = None
    #: Whether the strange Fermi sea was emptied (`SpeciesFlags.two_flavour`).
    two_flavour: bool = False
    #: The octet vector self-energies [MeV] on the flavour lambda_3 and
    #: lambda_8 densities, and their rows; zero without an octet coupling.
    Sigma_V3: float = 0.0
    Sigma_V8: float = 0.0
    octet_residual: tuple = (0.0, 0.0)

    @property
    def Sigma_flavour(self):
        """The total vector shift of each flavour [MeV], (u, d, s):

            Sigma_f = Sigma_V + (lambda_3)_ff Sigma_V3 + (lambda_8)_ff Sigma_V8

        so mu*_(f,a) = mu_(f,a) - Sigma_f. It is what a per-flavour effective
        potential needs, and without an octet coupling every entry is Sigma_V.
        """
        return (self.Sigma_V + FLAVOUR_LAMBDA_3 * self.Sigma_V3
                + FLAVOUR_LAMBDA_8 * self.Sigma_V8)

    # --- the fm-based boundary ---------------------------------------------
    # The convention, and it is CLAUDE.md section 2's: a quantity that crosses
    # the fm-based boundary of section 5 carries the BARE name and is fm-based
    # (fm^-3, MeV/fm^3); its natural-units twin carries `_nat` (MeV^n). The
    # `_nat` suffix marks a TWIN, so a natural-units field with no fm partner
    # -- `n_q`, `n_3`, `n_8`, `Omega`, `mu_dot_n`, the mode and flavour arrays
    # -- keeps its bare name and its unit comment. That is not an exception:
    # this whole record is INTERNAL (the point holds it as `_state`), so what
    # is being named here is which quantities a caller reading through the
    # boundary would get, not a promise about every field.
    @property
    def n_B(self):
        return self.n_B_nat / hc3

    @property
    def P(self):
        return self.P_nat / hc3

    @property
    def eps(self):
        return self.eps_nat / hc3

    @property
    def s(self):
        return self.s_nat / hc3

    @property
    def n_C(self):
        return self.n_C_nat / hc3

    @property
    def n_S(self):
        return self.n_S_nat / hc3

    def euler_residual(self):
        """(eps + P - T s - sum_j mu_j n_j)/eps, the identity of section 8."""
        if self.eps_nat == 0.0:
            return 0.0
        return ((self.eps_nat + self.P_nat - self.T * self.s_nat
                 - self.mu_dot_n) / self.eps_nat)


def state_at(par, M, Delta, Sigma_V, mu_B, mu_C, mu_S, mu_3, mu_8, T,
             vac=None, pattern="unpaired", pair_nodes_per_panel=None,
             two_flavour=False, backend="reference", Sigma_V3=0.0,
             Sigma_V8=0.0):
    """One state, evaluated. No equilibrium condition is imposed here.

    The assembly, in the order it is written (section 6.1 of the
    specification), is

        C     = 2 G_S sum_f phi_f^2 - 4 K phi_u phi_d phi_s
        D     = sum_eta Delta_eta^2/(4 G_D)
        W     = G_V(n_q) n_q^2 ,   Sigma_V = dW/dn_q
        W_8   = G_V8 (rho_3^2 + rho_8^2) ,  (Sigma_V3, Sigma_V8) = 2 G_V8 (rho_3, rho_8)
        mu*_(f,a) = mu_(f,a) - Sigma_V - (lambda_3)_ff Sigma_V3
                    - (lambda_8)_ff Sigma_V8

        Omega = -sum_j P_med,j - sum_f eps_sea,f + C - (Sigma_V n_q - W)
                - (Sigma_V3 rho_3 + Sigma_V8 rho_8 - W_8)
                + delta_omega_pair + D
        eps   =  sum_j eps_med,j - sum_f eps_sea,f + C + W + W_8 + eps_pair
        eps_pair = delta_omega_pair + D + T s_pair + sum_j mu*_j delta_n_j

    with the vacuum constant subtracted from Omega and eps alike. The lepton
    sector is NOT in either: a phase does not own the leptons.

    Auditing that assembly at every solved point is what catches assembly
    bugs, and each of the three found during development produced a plausible
    EoS: a sign error in eps (Euler off by O(1)); the pairing cost and
    delta_omega dropped from both Omega and eps (Euler off by 8e-3, small
    enough to pass for quadrature); and s_pair dropped, which fails only at
    T > 0.
    """
    M = np.asarray(M, dtype=float)
    Delta = np.asarray(Delta, dtype=float)
    if vac is None:
        vac = vacuum_solution(par)
    if two_flavour and (pattern_mask(pattern)[0] or pattern_mask(pattern)[1]):
        raise NotImplementedError(
            f"eos.njl: pattern {pattern!r} condenses a diquark containing an "
            f"s quark (Delta_1 pairs d-s, Delta_2 pairs u-s), which is not a "
            f"state two-flavour matter has -- with the strange sector off "
            f"there is no s quark to pair. The patterns that survive "
            f"two_flavour=True are 'unpaired' and '2SC', the u-d condensate; "
            f"the flag keeps both its values there and is a statement about "
            f"the phase in the flavour-locked ones, exactly as "
            f"eos.alphabag.SpeciesFlags.gluons is")

    mu_modes = mode_potentials(mu_B, mu_C, mu_S, mu_3, mu_8)
    mu_star = mu_modes - Sigma_V
    # The octet shifts each flavour by its own amount. Skipped entirely when
    # it is off, so the singlet-only model is reproduced to the last bit.
    octet = has_octet(par) or Sigma_V3 != 0.0 or Sigma_V8 != 0.0
    if octet:
        octet_shift = FLAVOUR_LAMBDA_3 * Sigma_V3 + FLAVOUR_LAMBDA_8 * Sigma_V8
        mu_star = mu_star - octet_shift[FLAVOUR_OF_MODE]
    M_mode = M[FLAVOUR_OF_MODE]

    # --- the nine modes as cut Fermi gases -------------------------------
    # WITH THE STRANGE SECTOR OFF THE THREE s MODES CARRY NO MEDIUM, and only
    # the medium: the DIRAC SEA of the s quark stays, and so does phi_s and
    # the gap equation that determines M_s. That is the physics of two-flavour
    # quark matter -- the s Fermi sea is empty, the s condensate of the QCD
    # vacuum is not -- and it is why the flag does not touch
    # `masses_from_condensates`. Dropping phi_s from the 't Hooft determinant
    # instead would move M_u and M_d and the subtracted vacuum constant, which
    # would change the MODEL rather than the matter content it is asked about.
    if backend == "fast":
        # The SAME nine integrals, compiled: `backends/kernel_numba` writes out
        # the quadrature `kinetic_thermo` performs, and verify/ checks the two
        # against each other. It is opt-in rather than the default because the
        # two flavours sum the modes in different orders and so agree to
        # round-off rather than bit for bit, and a pattern enumeration decided
        # by a free-energy comparison can be knife-edge: at n_B = 1.2 fm^-3 the
        # CFL and 2SC candidates are close enough that a 1e-16 difference
        # selects the other one. That is a property of the physics at a
        # near-degenerate boundary, not of either flavour, and it is why
        # `test/baseline` is frozen against the reference (CLAUDE.md section 9:
        # the reference is what correctness is judged against and is never
        # bypassed).
        if not NUMBA_OK:
            raise NotImplementedError(
                "eos.njl backend='fast' needs eos/njl/backends/kernel_numba "
                "and numba; neither is required for the model, and "
                "backend='reference' computes the same numbers more slowly")
        absent = np.array([bool(two_flavour and FLAVOUR_OF_MODE[j] == 2)
                           for j in range(N_MODES)])
        block = modes_thermo(mu_star, M_mode, T, par.Lambda_medium,
                             DEGENERACY, _GAUSS_X, _GAUSS_W, absent,
                             medium_panel_ratio(par))
        n_med = block[:, 0]
        P_med = float(np.sum(block[:, 3]))
        eps_med = float(np.sum(block[:, 2]))
        s_med = float(np.sum(block[:, 4]))
        rho_s_med = np.array([float(np.sum(block[FLAVOUR_OF_MODE == i, 1]))
                              for i in range(3)])
    elif backend != "reference":
        raise ValueError(f"unknown backend {backend!r}; eos.njl has "
                         f"'reference' and 'fast'")
    else:
        modes = [(ABSENT if two_flavour and FLAVOUR_OF_MODE[j] == 2
                  else kinetic_thermo(mu_star[j], M_mode[j], T,
                                      par.Lambda_medium,
                                      quadrature=medium_rule(
                                          par, mu_star[j], M_mode[j], T)))
                 for j in range(N_MODES)]
        n_med = np.array([m.n for m in modes])
        P_med = sum(m.P for m in modes)
        eps_med = sum(m.eps for m in modes)
        s_med = sum(m.s for m in modes)
        rho_s_med = np.array([sum(modes[j].rho_s
                                  for j in range(N_MODES)
                                  if FLAVOUR_OF_MODE[j] == i)
                              for i in range(3)])

    # --- the pairing correction ------------------------------------------
    nodes = (NODES_PER_PANEL if pair_nodes_per_panel is None
             else pair_nodes_per_panel)
    quadrature, crossings = rg_pair_rule(par, M, mu_star, Delta, T, nodes)
    block = rg_pair_block(par, M, mu_star, Delta, T, nodes_per_panel=nodes,
                          quadrature=quadrature, backend=backend)
    ct_omega, ct_n, ct_gap = counterterm(par, Delta, mu_star)
    n_modes = n_med + block.delta_n + ct_n
    rho_s = rho_s_med + block.delta_rho_s
    s = s_med + block.delta_s

    # --- condensates, and the sums ---------------------------------------
    phi = condensates(par, M, rho_s)
    C = condensate_energy(par, phi)
    D = float(np.sum(Delta ** 2)) / (4.0 * par.G_D)
    sea = sum(sea_energy(M[i], par.Lambda) for i in range(3))

    n_flavour = np.array([float(np.sum(n_modes[FLAVOUR_OF_MODE == i]))
                          for i in range(3)])
    n_q = float(np.sum(n_flavour))
    W = vector_energy(par, n_q)
    Sigma_V_new = vector_self_energy(par, n_q)

    eps_pair = (block.delta_omega + D + T * block.delta_s
                + float(np.dot(mu_star, block.delta_n)))
    # The counterterm enters eps by the same route as the pairing block --
    # eps = Omega + T s + sum_i mu*_i n_i, term by term -- but with no T of
    # its own, so it brings its Omega and the density it carries and nothing
    # else. Dropping either half leaves Euler violated at the 1e-3 level,
    # which is small enough to read as quadrature error.
    eps_ct = ct_omega + float(np.dot(mu_star, ct_n))
    Omega = (-P_med - sea + C - (Sigma_V * n_q - W)
             + block.delta_omega + D + ct_omega - vac.Omega)
    eps = eps_med - sea + C + W + eps_pair + eps_ct - vac.eps
    octet_residual = (0.0, 0.0)
    if octet:
        rho_3, rho_8 = octet_densities(n_flavour)
        W_8 = octet_energy(par, n_flavour)
        Sigma_V3_new, Sigma_V8_new = octet_self_energy(par, n_flavour)
        Omega -= Sigma_V3 * rho_3 + Sigma_V8 * rho_8 - W_8
        eps += W_8
        octet_residual = (Sigma_V3 - Sigma_V3_new, Sigma_V8 - Sigma_V8_new)

    n_3, n_8 = colour_densities(n_modes)
    return NJLState(
        T=T, M=M, Delta=Delta, Sigma_V=Sigma_V,
        mu_B=mu_B, mu_C=mu_C, mu_S=mu_S, mu_3=mu_3, mu_8=mu_8,
        mu_modes=mu_modes, mu_star=mu_star, phi=phi,
        n_modes=n_modes, n_flavour=n_flavour, n_q=n_q, n_B_nat=n_q / 3.0,
        n_C_nat=float(np.dot(CHARGE, n_flavour)),
        n_S_nat=float(np.dot(STRANGENESS, n_flavour)), n_3=n_3, n_8=n_8,
        Omega=Omega, P_nat=-Omega, eps_nat=eps, s_nat=s,
        mu_dot_n=float(np.dot(mu_modes, n_modes)),
        mass_residual=M - masses_from_condensates(par, phi),
        gap_residual=Delta / (2.0 * par.G_D) - block.gap_kernel + ct_gap,
        vector_residual=Sigma_V - Sigma_V_new,
        pattern=pattern, gapless=block.gapless,
        delta_omega=block.delta_omega, pair_cost=D,
        pair_quadrature=quadrature, pair_crossings=crossings,
        two_flavour=bool(two_flavour), Sigma_V3=float(Sigma_V3),
        Sigma_V8=float(Sigma_V8), octet_residual=octet_residual)


def singlet_vector_terms(par, n_B):
    """(P_V, eps_V) [MeV/fm^3]: what the singlet vector coupling of `par`
    adds to P and eps at fixed baryon densities n_B [fm^-3].

    The singlet self-energy Sigma_V = dW/dn_q shifts every quark potential
    alike, mu*_(f,a) = mu_(f,a) - Sigma_V, and depends on n_q = 3 n_B alone.
    So at fixed n_B (and T) it cancels from every condition that compares
    two potentials -- beta equilibrium, neutrality, colour neutrality -- and
    from the gap equations, which read mu* only: the masses, the gaps and
    the composition are those of the same state without it. The assembly of
    `state_at` then changes by exactly

        P_V   = Sigma_V n_q - W ,     eps_V = W ,     W = G_V(n_q) n_q^2 ,

    which for constant G_V is P_V = eps_V = G_V n_q^2. A line solved with
    eta_V = 0 therefore becomes the line of any eta_V (and any density-
    dependent G_V form) by adding these, with every other parameter -- eta_D
    and the octet eta_V8 among them -- the same; the octet term is not
    touched, because its densities rho_3, rho_8 are part of the composition.
    The leptons do not see Sigma_V. A pattern's own branch keeps its own
    composition, so the shift applies branch by branch.
    """
    n_B = np.atleast_1d(np.asarray(n_B, dtype=float))
    P_V = np.zeros_like(n_B)
    eps_V = np.zeros_like(n_B)
    if not has_vector(par):
        return P_V, eps_V
    for i, n in enumerate(n_B):
        n_q = 3.0 * n * hc3                                # MeV^3
        W = vector_energy(par, n_q)                        # MeV^4
        P_V[i] = (vector_self_energy(par, n_q) * n_q - W) / hc3
        eps_V[i] = W / hc3
    return P_V, eps_V


# =============================================================================
# THE UNKNOWNS, THE ROWS AND THEIR SCALES
# =============================================================================
# One state is specified by the nine FIELDS (`eos.njl.species.FIELDS`) and the
# three conserved-charge POTENTIALS. Every solve in this model is a
# RESTRICTION of that one set: some unknowns are free, the rest are held at
# given values, and there is ONE ROW PER FREE UNKNOWN -- the row that
# determines it:
#
#     M_f       the mass gap equation of flavour f
#     Delta_eta the gap equation of gap eta
#     mu_3/mu_8 colour neutrality, n_3 = 0 / n_8 = 0
#     Sigma_V   the vector self-energy, Sigma_V = dW/dn_q
#     Sigma_V3  the octet self-energies, Sigma_V3 = 2 G_V8 rho_3 and
#     Sigma_V8  Sigma_V8 = 2 G_V8 rho_8
#
# and, in a fixed-density mode (`eos.njl.solver`), mu_B with the baryon
# density, mu_C with the charge row, mu_S with the strangeness row and mu_nue
# with the lepton-number row. At fixed potentials (`internal_solve`) the three
# potentials are held and the free fields are those of `internal_unknowns`. So
# the layout, the unpacking, the rows and their scales below are written once
# and read by both kinds of solve; which unknowns are free is the only thing a
# restriction declares.
def internal_unknowns(par, pattern):
    """The fields a solve at fixed potentials closes, in FIELDS order.

    Always the three masses. The free gaps of the pattern, and with them the
    two colour potentials, only where the pattern pairs: in an unpaired region
    n_3 and n_8 vanish identically at mu_3 = mu_8 = 0, so they are PINNED
    rather than solved. Sigma_V only where there is a vector coupling to carry,
    and Sigma_V3, Sigma_V8 only where there is an octet one.
    """
    mask = pattern_mask(pattern)
    names = ["M_u", "M_d", "M_s"]
    names += [f"Delta_{eta + 1}" for eta in range(3) if mask[eta]]
    if any(mask):
        names += ["mu_3", "mu_8"]
    if has_vector(par):
        names.append("Sigma_V")
    if has_octet(par):
        names += ["Sigma_V3", "Sigma_V8"]
    return tuple(names)


def unpack(x, names, held=None):
    """Every field and potential, as {name: value}, from an unknown vector.

    `names` lays out `x`; `held` gives the values of unknowns that are not
    free (the potentials of a fixed-potential solve); everything else is zero,
    which is what a field the restriction does not solve for IS -- a gap the
    pattern does not open, a colour potential of an unpaired phase, the
    self-energy of a model with no vector coupling. A name outside FIELDS and
    POTENTIALS (a mode's lepton potential) is carried through.
    """
    values = dict.fromkeys(FIELDS + POTENTIALS, 0.0)
    if held:
        values.update(held)
    for name, value in zip(names, x):
        values[name] = float(value)
    return values


def pack(values, names):
    """The unknown vector laid out by `names`, from {name: value}."""
    return np.array([values[name] for name in names], dtype=float)


def state_values(st):
    """The fields and potentials of an evaluated state, as `unpack` gives them."""
    return {"M_u": st.M[0], "M_d": st.M[1], "M_s": st.M[2],
            "Delta_1": st.Delta[0], "Delta_2": st.Delta[1],
            "Delta_3": st.Delta[2], "mu_3": st.mu_3, "mu_8": st.mu_8,
            "Sigma_V": st.Sigma_V, "Sigma_V3": st.Sigma_V3,
            "Sigma_V8": st.Sigma_V8, "mu_B": st.mu_B, "mu_C": st.mu_C,
            "mu_S": st.mu_S}


def state_from(par, values, T, vac=None, pattern="unpaired", two_flavour=False,
               backend="reference", pair_nodes_per_panel=None):
    """`state_at` at the fields and potentials `unpack` returned."""
    M = np.array([values["M_u"], values["M_d"], values["M_s"]])
    Delta = np.array([values["Delta_1"], values["Delta_2"], values["Delta_3"]])
    return state_at(par, M, Delta, values["Sigma_V"], values["mu_B"],
                    values["mu_C"], values["mu_S"], values["mu_3"],
                    values["mu_8"], T, vac=vac, pattern=pattern,
                    pair_nodes_per_panel=pair_nodes_per_panel,
                    two_flavour=two_flavour, backend=backend,
                    Sigma_V3=values["Sigma_V3"], Sigma_V8=values["Sigma_V8"])


def gap_seed_scale(mu_q):
    """The cold-start size of a diquark gap [MeV], from the quark potential.

        gap_scale = max(0.35 mu_q, 50)

    One rule, read by every cold start in the model, because a seed is only
    ever wrong in one direction here: the gap equation has a trivial root at
    Delta = 0 as well as the physical one, the residual between them is nearly
    FLAT, and a Newton step off a flat residual overshoots and falls back onto
    zero. A gap that is silently zero reads as an unpaired phase rather than as
    a failure, so the seed is set above the physical gap rather than below it.

    0.35 was measured, not chosen: over eta_D in (0.75, 1.0, 1.45), lambda in
    (1, 10), mu_B in (1100, 1400, 1800) MeV and both the 2SC and CFL patterns,
    the old 0.1 mu_q collapsed or failed on 20 of 36 cold starts and 0.35 mu_q
    on 3. RG-consistent gaps run well above sharp-cutoff ones -- 199 MeV
    against 151 at eta_D = 1, mu_B = 1400 -- which is what moved the rule.
    """
    return max(0.35 * mu_q, 50.0)


def default_fields(par, pattern, mu_q, vac):
    """The cold start of the fields at quark potential mu_q [MeV], as {name: value}.

    The masses interpolate from the broken vacuum towards the current masses
    as mu_q rises to 400 MeV, which is the direction the physics moves; the
    gaps take the pattern's own seed (`eos.general.pairing.PATTERNS`) at
    `gap_seed_scale`; mu_8 starts at -0.02 mu_q, the sign and rough size a
    paired phase needs; mu_3 and the three vector self-energies start at zero.
    The ONE cold-start rule
    of the fields: the fixed-potential solve reads it at mu_q = mu_B/3, the
    fixed-density modes at the free-gas mu_q of their density.
    """
    x = min(max(mu_q / 400.0, 0.0), 1.0)
    M = vac.M * (1.0 - x) + np.array(par.current_masses, dtype=float) * x
    seed = pattern_seed(pattern, gap_seed_scale(mu_q))
    return {"M_u": M[0], "M_d": M[1], "M_s": M[2],
            "Delta_1": seed[0], "Delta_2": seed[1], "Delta_3": seed[2],
            "mu_3": 0.0, "mu_8": -0.02 * mu_q, "Sigma_V": 0.0,
            "Sigma_V3": 0.0, "Sigma_V8": 0.0}


def default_internal_guess(par, pattern, mu_B, T, vac=None):
    """The cold start of `internal_solve`: `default_fields` at mu_q = mu_B/3."""
    if vac is None:
        vac = vacuum_solution(par)
    return pack(default_fields(par, pattern, mu_B / 3.0, vac),
                internal_unknowns(par, pattern))


def internal_rows(st, names):
    """The rows of the free FIELDS in `names`, in their order.

        M_f        M_f - [m_f - 4 G_S phi_f + 2 K phi_g phi_h]
        Delta_eta  Delta_eta/(2 G_D) - kernel_eta + d(omega_ct)/d(Delta_eta)
        mu_3, mu_8 n_3, n_8
        Sigma_V    Sigma_V - dW/dn_q
        Sigma_V3   Sigma_V3 - 2 G_V8 rho_3
        Sigma_V8   Sigma_V8 - 2 G_V8 rho_8

    A name that is not a field (a potential of a fixed-density mode) has its
    row in `eos.njl.solver.mode_rows`.
    """
    rows = {"M_u": st.mass_residual[0], "M_d": st.mass_residual[1],
            "M_s": st.mass_residual[2], "Delta_1": st.gap_residual[0],
            "Delta_2": st.gap_residual[1], "Delta_3": st.gap_residual[2],
            "mu_3": st.n_3, "mu_8": st.n_8, "Sigma_V": st.vector_residual,
            "Sigma_V3": st.octet_residual[0],
            "Sigma_V8": st.octet_residual[1]}
    return [rows[name] for name in names if name in rows]


def internal_scales(names, mu_B, potential_scale):
    """The scale each field row balances, so one tolerance means one thing.

    A mass row and the vector rows are potentials and are judged against
    `potential_scale` [MeV], which the restriction declares: mu_B/3 at fixed
    potentials, mu_B in a fixed-density mode (both floored at 1 MeV). A GAP row
    is not a potential: Delta_eta/(2 G_D) has units of MeV^3, since G_D
    carries MeV^-2, so it is a density and is judged against the quark-density
    scale max((mu_B/3)^3/pi^2, 1) -- as are the two colour rows. Judging a gap
    row against a potential instead is four orders of magnitude too strict and
    makes a perfectly converged solve report a residual of 1e-8.
    """
    density_scale = max((abs(mu_B) / 3.0) ** 3 / _PI2, 1.0)
    kind = {"M_u": potential_scale, "M_d": potential_scale,
            "M_s": potential_scale, "Delta_1": density_scale,
            "Delta_2": density_scale, "Delta_3": density_scale,
            "mu_3": density_scale, "mu_8": density_scale,
            "Sigma_V": potential_scale, "Sigma_V3": potential_scale,
            "Sigma_V8": potential_scale}
    return [kind[name] for name in names if name in kind]


# =============================================================================
# THE SOLVE
# =============================================================================
#: The root finder's own termination tolerance on the SCALED rows. MINPACK's
#: default leaves the residual around 1e-9, above the 1e-10 gate
#: (`eos.general.solve.RESIDUAL_TOL`) every solve here is judged on.
ROOT_TOL = 1.0e-13

#: A newton_only solve that stops above the gate but with its residual below
#: this is a root the Newton step could not finish, and is polished
#: (`newton_polish`, as `eos.mixed.solver` does with its own stalls); above
#: it the branch has gone, which is the answer newton_only asks for. Measured:
#: a 2SC seed carrying the colour potential mu_3 = -4.8e-9 MeV from an
#: earlier solve (the gap leaves mu_3 all but undetermined, and the step
#: drops that direction at `NEWTON_RCOND`) stalls at 1.2e-10, and one polish
#: step takes it to 2e-13; a pattern that has collapsed misses by 1e-1.
POLISH_BELOW = 1.0e-6


#: The rotated electric charge of the colour-flavour-locked phase, as the
#: direction it moves the potentials: d mu_C = t, d mu_3 = -t, d mu_8 = -t/2
#: shifts mode (f, a) by t (q_f - q_a), with the colour a read as the flavour
#: it locks to (r-u, g-d, b-s) and T_3, T_8 normalised as in
#: `eos.general.pairing`. Every CFL Cooper pair is neutral under it -- (u_g,
#: d_r) and (u_b, s_r) carry +1 and -1, the rest zero -- which is why the
#: gapped phase is an insulator for this charge (Rajagopal and Wilczek, PRL 86,
#: 3492 (2001)).
ROTATED_CHARGE = {"mu_C": 1.0, "mu_3": -1.0, "mu_8": -0.5}


#: How far below its target a warm CFL step from the band that stalled at
#: the gapless onset detours into the gapless family [MeV], to be solved back
#: from there. Measured at (eta_D, eta_V) = (1.475, 0.75), mu_B = 1361.5 MeV,
#: onset at mu_C = -195.89: from the band, a step landing 0.45 MeV past the
#: onset oscillates across it (no crossing on one side, four on the other)
#: and one landing 0.65 MeV past converges.
CFL_DETOUR = 1.0

#: How far below the onset of its band [MeV] a warm CFL step that failed is
#: still detoured; further down one from the band converged without (10 MeV
#: past the onset from 2 to 10 MeV above it).
CFL_ONSET_REACH = 5.0

#: The stall test of the gapless-held repeat of `internal_solve`: steps in a
#: row gaining less than a factor 2. Without one a run whose family has ended
#: took its 40 steps every time -- 78 of the 102 s of a failing H+CFL point of
#: (eta_D, eta_V) = (0.5, 0.05) at n_B = 1.30 fm^-3.
CFL_HELD_STALL = 16

def plateau_seed(x0, names, mu_C):
    """A CFL vector solved at another mu_C, moved along `ROTATED_CHARGE` to
    `mu_C`.

    A gapped CFL state does not respond to the rotated charge (§12.5): a root
    at one mu_C is a root at any other in the band once mu_3 and mu_8 are
    moved by -t and -t/2, t the change of mu_C, and nothing else moves. On
    that plateau mu_3 = -mu_C (the r-u and g-d locked pairs balanced;
    measured to the 1e-8 of the solve at three couplings and mu_B from 1300
    to 1800 MeV), so the vector's own mu_C is -mu_3 and t = mu_C + mu_3. A
    Newton run started from the unmoved vector instead converges only
    linearly at the root (the rows turn on along Q~ with a different slope on
    either side of it), halving its residual per step and stopping at
    1e-10 to 1e-9 against the 1e-10 gate.
    """
    x = np.array(x0, dtype=float)
    t = mu_C + x[names.index("mu_3")]
    for name, weight in ROTATED_CHARGE.items():
        if name != "mu_C":
            x[names.index(name)] += weight * t
    return x


class ScaledRows:
    """The rows of one restriction divided by their scales, and the state
    they were evaluated on.

    Evaluating the state is the whole cost of a residual, and the analytic
    Jacobian needs the state at exactly the x the residual was last evaluated
    at, which is where a Newton step asks for it. So the last state is kept and
    both read it. `n_residual` counts the states evaluated and `n_jacobian`
    the Jacobians taken, which is what a solve's cost is measured in.

    `state_of(x)` evaluates the state, `rows_of(state, x)` its raw rows,
    `scales_of(x)` their scales, and `jacobian_of(x, state, raw)`, if given,
    the Jacobian of the SCALED rows.
    """

    def __init__(self, state_of, rows_of, scales_of, jacobian_of=None):
        self.state_of = state_of
        self.rows_of = rows_of
        self.scales_of = scales_of
        self.jacobian_of = jacobian_of
        self.n_residual = 0
        self.n_jacobian = 0
        self._key = None
        self._state = None
        self._raw = None

    def raw(self, x):
        """The unscaled rows at x, evaluating the state only if x is new."""
        key = np.asarray(x, dtype=float).tobytes()
        if key != self._key:
            self._state = self.state_of(x)
            self._raw = np.asarray(self.rows_of(self._state, x))
            self._key = key
            self.n_residual += 1
        return self._raw

    def state(self, x):
        self.raw(x)
        return self._state

    def rows(self, x):
        return [r / s for r, s in zip(self.raw(x), self.scales_of(x))]

    def jac(self, x):
        raw = self.raw(x)
        self.n_jacobian += 1
        return self.jacobian_of(x, self._state, raw)


def solve_ladder(system, seed, methods=("hybr", "lm"), newton_only=False,
                 fd_fallback=False, layout_held=None, reinflate=None,
                 accepted=None, fd_methods=("hybr", "lm")):
    """The one root-finder sequence of this model, rungs declared by the caller.

    `system` is a `ScaledRows`; with a `jacobian_of` it hands the analytic
    Jacobian to `eos.general.solve.solve_system`, which then runs a damped
    Newton attempt first and falls back to MINPACK's hybrid and
    Levenberg-Marquardt methods (`methods`) with the same Jacobian. Without one,
    MINPACK differences the rows itself and nothing below applies.

    With a Jacobian, the caller declares which rescues it is owed:

      newton_only   one damped-Newton run from the seed and no hunt -- "is the
                    root still HERE", asked of a branch one step on; a run
                    that stalls with its residual below `POLISH_BELOW` is
                    finished by `newton_polish` from where it stopped, still
                    no hunt;
      layout_held   a predicate on x: a solve that converged but let a free
                    gap go is re-seeded by `reinflate(x)` and solved again,
                    and the re-solve is taken if it holds the layout;
      fd_fallback   a solve that failed is repeated from the same seed with
                    MINPACK's differenced Jacobian (`fd_methods`), the
                    reference path, and taken if that one converges -- so the
                    Jacobian can only add converged points, never lose one
                    the reference finds;
      accepted      a predicate on a converged x: a root it rejects is
                    repeated the same way, and the differenced root is taken
                    if it converges AND is accepted. The fixed-potential solve
                    rejects a barrier root (`stable_in_gaps` False), which a
                    Newton step can land on from a seed MINPACK takes to the
                    physical root.

    Returns (x, scaled residual, converged).
    """
    rows = system.rows
    jac = system.jac if system.jacobian_of is not None else None

    def unit_scales(x):
        return [1.0] * len(x)

    if newton_only and jac is not None:
        x, err, ok = newton_solve(rows, jac, seed, unit_scales)
        if not ok and err < POLISH_BELOW:
            x, err = newton_polish(rows, x, unit_scales, err)
            ok = err <= RESIDUAL_TOL
        return x, err, ok
    x, err, ok = solve_system(rows, seed, unit_scales, tol=ROOT_TOL, jac=jac,
                              methods=methods)
    if jac is None:
        return x, err, ok
    if ok and layout_held is not None and not layout_held(x):
        x_re, err_re, ok_re = solve_system(rows, reinflate(x), unit_scales,
                                           tol=ROOT_TOL, jac=jac)
        if ok_re and layout_held(x_re):
            x, err, ok = x_re, err_re, ok_re
    elif fd_fallback and (not ok or (accepted is not None
                                     and not accepted(x))):
        x_fd, err_fd, ok_fd = solve_system(rows, seed, unit_scales,
                                           tol=ROOT_TOL, methods=fd_methods)
        if ok_fd and (not ok or accepted(x_fd)):
            x, err, ok = x_fd, err_fd, ok_fd
    return x, err, ok


#: Below this temperature [MeV] the gap curvature of a state with exactly TWO
#: gaps open (uSC, dSC, sSC) is not judged. At T = 0 such states carry a
#: quasiparticle branch of the (u_r, d_g, s_b) 12 x 12 block that TOUCHES zero
#: without crossing it -- min |lambda| ~ 1e-3 MeV on a 0.005 MeV momentum
#: scan, and no sign change for `gapless_breakpoints` to place a crossing at
#: -- so the pairing Hessian's +-partner term peaks over ~1e-2 MeV of momentum,
#: which no Gauss panel resolves. Measured against a central difference of the
#: reference rows at `rg_njl1`, (mu_B, mu_C) = (1800, -60) MeV: the analytic
#: Jacobian is off by 0.43 (uSC) and 0.48 (dSC) at T = 0, 8e-3 and 1e-6 at
#: T = 0.2 MeV, and 4e-7 and 6e-7 at T = 1 MeV. A fix -- resolving the peak
#: analytically about the minimum -- is not attempted; the solve does not
#: depend on it (a Newton run that stalls falls back to the differenced path).
TOUCHING_BELOW_T = 1.0


def stable_in_gaps(par, st, pattern):
    """Is this solved state a local MINIMUM of Omega in its gaps?

    The rows of the gaps are dOmega/dDelta_eta at fixed masses, colour
    potentials and vector self-energies, and every one of those is itself a
    stationary point of Omega (the mass and vector rows are its field
    equations, the colour rows are -dOmega/dmu_3,8 = 0). So the curvature of
    Omega along the gaps with the other fields relaxed onto their own
    solution is the Schur complement of the analytic Jacobian,

        K = J_gg - J_go J_oo^-1 J_og ,

    g the gaps the state realises and o every other free field, and the state
    is stable in its gaps where K is positive definite. A barrier root -- the
    middle one of the gap equation's three roots at a Fermi-surface mismatch
    (`eos.general.pairing.gap_roots`) -- is a maximum there. Gaps the layout
    frees but the state does not open are relaxed with the rest: the pairing
    block is not built for a closed gap, so its curvature there is not the
    physical one.

    Returns (stable, K's smallest eigenvalue [MeV^2]); (None, nan) where
    nothing is judged: no realised gap, no analytic Jacobian (`backends/` or
    numba absent), or a two-gap state below `TOUCHING_BELOW_T`.
    """
    names = internal_unknowns(par, pattern)
    realised = pattern_mask(realised_pattern(st.Delta))
    gaps = [i for i, name in enumerate(names)
            if name.startswith("Delta_") and realised[int(name[-1]) - 1]]
    if (not gaps or internal_jacobian is None or not NUMBA_OK
            or (sum(realised) == 2 and st.T < TOUCHING_BELOW_T)):
        return None, float("nan")
    others = [i for i in range(len(names)) if i not in gaps]
    J = internal_jacobian(par, st, names)
    K = J[np.ix_(gaps, gaps)]
    if others:
        K = K - J[np.ix_(gaps, others)] @ np.linalg.solve(
            J[np.ix_(others, others)], J[np.ix_(others, gaps)])
    lowest = float(np.min(np.linalg.eigvalsh(0.5 * (K + K.T))))
    return lowest > 0.0, lowest


@dataclass(frozen=True)
class InternalSolution:
    """One solve at fixed potentials: the state and what reaching it cost.

    `x` is the free-field vector in `internal_unknowns` order -- what a warm
    start is. `n_residual` states were evaluated and `n_jacobian` analytic
    Jacobians taken, those of the stability judgement included.
    `stable_in_gaps` is that judgement on the returned state (`stable_in_gaps`
    above; None where it is not made). When `converged` is False the state is
    the best iterate reached, not a physical state.
    """
    state: NJLState
    converged: bool
    error: float
    x: np.ndarray
    n_residual: int
    n_jacobian: int
    stable_in_gaps: object = None


def internal_solve(par, pattern, mu_B, mu_C=0.0, mu_S=0.0, T=0.0, x0=None,
                   vac=None, backend="reference", methods=("hybr", "lm"),
                   two_flavour=False, pair_nodes_per_panel=None, rescue=True,
                   _detour=True):
    """The state at given conserved-charge potentials, self-consistently.

    The fixed-potential restriction of the system: mu_B, mu_C and mu_S are
    held, the fields of `internal_unknowns(par, pattern)` are free, and their
    rows -- masses, free gaps, colour neutrality where the pattern pairs, the
    vector self-energy -- are driven to zero, each scaled by `internal_scales`
    at the quark-potential scale mu_B/3. Colour neutrality is closed here
    because it is a structural property of a colour-superconducting phase, not
    a condition a caller chooses.

    NON-CONVERGENCE IS A RETURN VALUE, not an exception: `converged` says
    whether to believe the state. `methods` are the MINPACK rungs the caller
    will pay for (`eos.general.solve.solve_system`); ('hybr',) declines
    Levenberg-Marquardt, for a caller to whom a candidate that fails is an
    ordinary answer. `two_flavour` empties the strange Fermi sea
    (`SpeciesFlags.two_flavour`).

    With backend='fast' the analytic Jacobian of the field rows
    (`eos.njl.backends.jacobian.internal_jacobian`) goes to the root finder:
    Newton first, then MINPACK's hybrid and Levenberg-Marquardt methods with
    the same Jacobian; and a solve that still fails is repeated from the same
    seed with the differenced Jacobian of the reference path
    (`solve_ladder(fd_fallback=True)`), so the Jacobian can add converged
    points but never lose one. A converged root is judged by `stable_in_gaps`
    and a BARRIER root -- a maximum of Omega in the gaps, which Newton can
    reach from a seed MINPACK takes to the physical root -- is repeated the
    same way and replaced if the differenced solve finds a stable one.
    Measured at `rg_njl1`, uSC, (1800, -60, 10) MeV from the cold seed: Newton
    reaches P = 524.061 MeV/fm^3 with K's lowest eigenvalue negative, the
    differenced solve P = 525.300 and stable. No re-seed and no cold retry: at
    fixed potentials the caller owns the seed, and a candidate whose free gaps
    go to zero has found a state of another pattern, which the comparison of
    `eos.njl.api.point_from_mu` reads under its realised name.

    `rescue=False` asks for ONE damped-Newton run from `x0` and nothing else
    (the analytic Jacobian is required, so backend='fast'): not "find this
    root, trying everything" but "is this family still HERE, one step from
    where it was". It is what a continuation over a grid of potentials wants,
    because there a failure is an ordinary answer -- the family ended at a
    fold -- and the full ladder spends seconds proving it (about 3.5 s per
    point past the upper edge of the CFL insulating band of `rg_njl1` at
    mu_B = 1400 MeV, against 0.03 s for a converged step).
    """
    if vac is None:
        vac = vacuum_solution(par)
    names = internal_unknowns(par, pattern)
    held = {"mu_B": mu_B, "mu_C": mu_C, "mu_S": mu_S}
    warm = x0 is not None
    if not warm:
        x0 = default_internal_guess(par, pattern, mu_B, T, vac)
    scales = internal_scales(names, mu_B, max(abs(mu_B) / 3.0, 1.0))

    def state_of(x):
        return state_from(par, unpack(x, names, held), T, vac, pattern,
                          two_flavour, backend, pair_nodes_per_panel)

    jacobian_of = None
    if backend == "fast" and internal_jacobian is not None and NUMBA_OK:
        # The scales are fixed -- every one reads the held mu_B -- so the
        # Jacobian of the scaled rows is the analytic one, row-scaled.
        column = np.asarray(scales)[:, None]

        def jacobian_of(x, st, raw):
            return internal_jacobian(par, st, names) / column

    system = ScaledRows(state_of, lambda st, x: internal_rows(st, names),
                        lambda x: scales, jacobian_of)
    verdicts = {}

    def verdict(x):
        key = np.asarray(x, dtype=float).tobytes()
        if key not in verdicts:
            verdicts[key] = stable_in_gaps(par, system.state(x), pattern)[0]
            if verdicts[key] is not None:
                system.n_jacobian += 1
        return verdicts[key]

    accepted = None
    if jacobian_of is not None:
        def accepted(x):
            return verdict(x) is not False

    def crossing(x):
        found = system.state(x).pair_crossings
        return found is not None and len(found) > 0

    if not rescue and jacobian_of is None:
        raise ValueError("internal_solve(rescue=False) is a Newton step on the "
                         "analytic Jacobian: it needs backend='fast' and "
                         "eos/njl/backends")
    seed = np.asarray(x0, dtype=float)
    if warm and pattern == "CFL":
        # a gapped seed is carried along the rotated charge to this mu_C; a
        # gapless one is off the plateau, and the smaller residual decides
        moved = plateau_seed(seed, names, mu_C)
        if (np.max(np.abs(system.rows(moved)))
                < np.max(np.abs(system.rows(seed)))):
            seed = moved
    x, err, ok = solve_ladder(system, seed,
                              methods=methods, newton_only=not rescue,
                              fd_fallback=True, accepted=accepted,
                              fd_methods=methods)
    if not ok and warm and pattern == "CFL":
        # a run that stalled next to the plateau root is put on it
        projected = plateau_seed(x, names, mu_C)
        err_p = float(np.max(np.abs(system.rows(projected))))
        if err_p <= RESIDUAL_TOL and accepted is not None and accepted(
                projected):
            x, err, ok = projected, err_p, True
    cfl_zero = (warm and pattern == "CFL" and T == 0.0
                and accepted is not None)
    # the onset of the seed's band, mu_C = -Delta_3 on the plateau (see the
    # detour below); from a gapless seed it lies above the true onset
    onset = -x0[names.index("Delta_3")] if cfl_zero else np.nan
    if not ok and mu_C < onset and crossing(x0):
        # eps below the onset the blocking branch dips below zero by only
        # ~eps^2, so the crossing terms of the Jacobian grow like 1/eps and an
        # iterate that steps across the onset loses them, and with them the
        # way back. From a gapless seed the run is repeated with every
        # iterate held gapless, and a longer stall test: it closes in on the
        # root linearly before Newton takes over.
        x_g, err_g, ok_g = newton_solve(system.rows, system.jac, x0,
                                        lambda x: [1.0] * len(x),
                                        admissible=crossing,
                                        stall_steps=CFL_HELD_STALL)
        if ok_g and accepted(x_g):
            x, err, ok = x_g, err_g, ok_g
    if not ok and _detour and 0.0 < onset - mu_C <= CFL_ONSET_REACH:
        # a step past the lower edge of the band, where the gapless family
        # starts: on the plateau mu_3 = -mu_C, and the onset is at mu_3 =
        # Delta_3 (to the 4e-7 MeV of a bisection at (eta_D, eta_V) = (1.475,
        # 0.75), mu_B = 1364.85). The root is reached from deeper in the
        # gapless family. The seed is first carried along the plateau to just
        # above the onset: a gapped one is still a root there, and a gapless
        # one (whose Delta_3 places the onset 0.06 to 11 MeV too high at 1e-3
        # to 1 MeV past it) is a start no worse: started where it was, a
        # 2SC+CFL mixture at (eta_D, eta_V) = (1.475, 0.75), Y_C = 0.01,
        # eta = 1, n_B = 0.56 fm^-3 failed.
        def at(m, seed):
            return internal_solve(par, pattern, mu_B, m, mu_S, T, x0=seed,
                                  vac=vac, backend=backend, methods=methods,
                                  two_flavour=two_flavour,
                                  pair_nodes_per_panel=pair_nodes_per_panel,
                                  rescue=rescue, _detour=False)
        start = plateau_seed(x0, names, onset + 0.5 * CFL_DETOUR)
        step = at(mu_C - CFL_DETOUR, start)
        if step.converged:
            step = at(mu_C, step.x)
        if step.converged:
            return step
    stable = verdict(x) if (ok and jacobian_of is not None) else None
    return InternalSolution(state=system.state(x), converged=ok, error=err,
                            x=x, n_residual=system.n_residual,
                            n_jacobian=system.n_jacobian,
                            stable_in_gaps=stable)


def thermo_from_mu(par, mu_B, mu_C=0.0, mu_S=0.0, T=0.0, pattern="unpaired",
                   x0=None, vac=None, return_state=False,
                   backend="reference", methods=("hybr", "lm")):
    """The state at given conserved-charge potentials: `internal_solve`.

    The surface `eos.mixed` consumes: the engine hands over three potentials
    and a temperature and gets the state back, and never learns that mu_3 and
    mu_8 exist. Returns (state, converged, error), and with
    `return_state=True` the free-field vector beside them, (state, converged,
    error, x), which is what a warm start is.
    """
    sol = internal_solve(par, pattern, mu_B, mu_C, mu_S, T, x0=x0, vac=vac,
                         backend=backend, methods=methods)
    if return_state:
        return sol.state, sol.converged, sol.error, sol.x
    return sol.state, sol.converged, sol.error
