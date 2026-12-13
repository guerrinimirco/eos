"""
mixed/adapters.py
=================
The phase-adapter contract: the ONE surface through which this engine touches
a bulk equation of state. Everything the mixed-phase solve knows about DD2 and
about vMIT enters here and nowhere else, so pairing a different hadronic or
quark model is writing an adapter, not editing the solver.

An adapter is a function

    adapter(<the phase's conserved-charge potentials>, T, ...) -> PhaseThermo

that solves that phase's OWN internal self-consistency — meson fields for a
relativistic mean field, flavor densities for a vector bag — at the given
potentials, and reports the block in `PhaseThermo`: the species densities, the
conserved-charge densities n_B, n_C, n_S, the bulk P, eps and s, and the
conserved-charge potentials mu_B, mu_C, mu_S.

Both adapters report the SAME conserved-charge decomposition,

    mu_i = B_i mu_B + C_i mu_C + S_i mu_S

so the mixed-phase solver can match potentials across phases without knowing
which engine produced them. There is deliberately NO eta, NO mixing and NO
charge neutrality here: those are conditions on the *pair* of phases and belong
to the mixed residual. An adapter is a description of one phase in isolation.

An adapter must be a *deterministic function of its arguments*: the same
potentials must give the same block, to the last digit, however the point was
reached. The mixed residual is differentiated by finite differences, so an
adapter that remembers the previous trial point would corrupt the Jacobian.
This is why the optional warm start `x0` is an explicit argument rather than
hidden state.

Units on the boundary are fm-based (fm^-3, MeV/fm^3, MeV). The hadronic side
converts DD2's internal natural units through hc3; the quark side is already
fm-based.

Warm starting matters here more than anywhere else in the engine. The outer
Newton iteration calls these adapters once per residual evaluation, so a cold
seed — in particular re-running a full beta-equilibrium solve just to get a
starting field configuration — dominates the cost. Both adapters accept an
`x0`, and `MixedCtx` caches the converged internal state between calls.
"""
from dataclasses import dataclass, replace
import numpy as np

from eos.general.physics_constants import hc, hc3
from eos.general.basis import quark_charges, quark_potentials
from eos.general.state import PhaseThermo
from eos.dd2.species import SpeciesFlags as DD2SpeciesFlags
from eos.dd2.thermodynamics import thermo_from_mu as _dd2_at_mu
from eos.dd2.solver import solve_beta_eq_neutrinoless, solve, sweep
from eos.mixed.charges import Regime
from eos.vmit.parameters import Parameters as VMITParameters
from eos.vmit.species import SpeciesFlags as VMITFlags
from eos.vmit.thermodynamics import (
    thermo_from_mu as _vmit_from_mu, thermo_from_n as _vmit_from_n,
    thermo_from_mu_n as _vmit_from_mu_n,
)

#: Post-solve residual gate for a phase-internal solve. Matches the tolerance
#: eos/dd2/solver.py accepts its own equilibrium solves at.
RESIDUAL_TOL = 1.0e-10

#: The flags a vMIT COLD START is made with. It reads potentials and discards
#: P, eps and s outright, so the radiation would be dead weight; `dd2_phase`
#: strips it from its own cold start for the same reason. A WING is a
#: different matter and follows the caller (`eos.mixed.species`).
_VMIT_MATTER_ONLY = VMITFlags(photons=False)


@dataclass(frozen=True)
class Phase:
    """One phase of a pairing, as the solver consumes it.

    A `Phase` bundles the adapter callable with everything the engine must
    KNOW about it but must not ASSUME: which flavour of baryon potential its
    slot carries, how it may be seeded, and which optional capabilities it
    provides. Each factory below closes over its model's parameters, so
    parameters remain arguments (CLAUDE.md section 6) and the engine never
    sees a model type.

    The engine labels the two phases of a pair POSITIONALLY as H and Q — the
    historical hadronic/quark roles, generally the low- and high-density
    phase — in its slot names, result fields (`th_H`, `th_Q`) and lepton
    domains. `name` is the human label used in messages and reported branch
    labels; for a same-model pairing (two NJL pairing patterns) it is what
    tells the two apart.

    thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None, return_state=False)
        The phase's block at given conserved-charge potentials, as a shared
        `PhaseThermo`. `mu` is the slot potential — kinetic or physical per
        `potential_kind`. `n_B_guess` and `x0` are seeding hints an adapter
        may ignore; with `return_state=True` it returns `(block, state)`,
        where `state` is an opaque internal vector (or None) that a Jacobian
        may differentiate without re-solving.
    potential_kind : "kinetic" | "physical"
        What the baryon slot carries. DD2 wants the kinetic
        mu_tilde_B = mu_B - Sigma^R because its rearrangement term depends on
        the density it helps determine; models that have no such term (SFHo, vMIT) take the physical
        potential. The residual's baryon-matching row reads the
        PHYSICAL potential from either kind, so the two may be mixed freely.
    seed(T, n_B_guess) -> x0
        The adapter-internal starting configuration, a pure function of its
        arguments. `seed_cacheable=False` forbids the solver's per-solve
        memoization: for a branch-declared adapter the seed CHOOSES THE ROOT,
        so caching would change physics, not speed.
    cold_start(n_B, T) -> (mu_slot, mu_e, mu_B_physical)
        A physical starting point for the mixed unknown vector, from the
        phase's own equilibrium at density n_B. May raise; the solver then
        falls back to the partner phase's physical values. None means the
        phase cannot cold-start and a warm start must be supplied.
    supports_S : bool
        False for a strangeness-free model (ZL): a spec that conserves S
        globally, or any nonzero mu_S, raises before a solve.
    max_T : float or None
        Highest temperature the adapter supports; None is unlimited. With 0.0
        any T > 0 raises before a solve.
    wing_sweep(spec, n_B_grid, T) -> [(n_B, P, eps), ...]
        The PURE phase swept at the spec's own equilibrium, for the hybrid
        table's wings. None: `hybrid_table` raises naming the phase.
    branch_rows(spec, n_B_grid, T) -> [row, ...]
        The same pure phase as full rows, for a phase that is ONE BRANCH of
        a model with several (`eos.mixed.branches`): ascending in n_B, every
        density solved, and only where the state IS this branch. Each row is
        a dict carrying at least n_B, T, P, eps, s (totals: matter, the
        mode's leptons, the caller's photons), the physical mu_B, `mu_slot`
        (what this phase's baryon slot carries, per `potential_kind`), mu_C,
        mu_S, mu_e and mu_nue; anything else passes through to the table.
        A row MAY carry `_seed`, the phase's own `thermo` warm start at that
        state, which the construction hands the engine as this phase's seed
        (`eos.mixed.branches`); underscored keys never reach a delivered row.
        None: `branch_table` raises naming the phase.
    self_neutral : bool
        The phase neutralizes WITHOUT leptons where it is used: a
        colour-flavour-locked insulator at T = 0 has n_C = 0 at every mu_C
        inside its gap. Its local electron potential is then pinned at zero
        and its local neutrality row dropped, because that row's root is a
        TRIPLE one (n_e grows as mu_e^3): the Jacobian is singular there and
        a Newton step crawls towards it, stalling the mixed solve a few gate
        widths short. The solved state is checked to carry no charge, so a
        wrong declaration fails loudly rather than returning a charged phase
        as a neutral one. A declaration about a USE, not about a model --
        `eos.mixed.branches` sets it per window from the branch rows.
    frozen_thermo(th, scale, T) -> (P, eps)
        This phase compressed by `scale` at frozen composition — the
        responses capability (see `eos.mixed.responses` for the convention).
        None: `sound_speed_frozen` raises naming the phase.
    jacobian_block(mu, mu_C, mu_S, T, state, th) -> ndarray
        Analytic d(n_B, n_C, n_S, P[, mu_B])/d(mu, mu_C, mu_S) block, rows
        [n_B, n_C, n_S, P] plus a fifth mu_B row for a kinetic-kind phase.
        Optional by design (the handoff rule): absent means the solver uses
        its numeric Jacobian, which is the reference path anyway.
    """
    name: str
    thermo: object
    potential_kind: str
    seed: object = None
    seed_cacheable: bool = True
    cold_start: object = None
    supports_S: bool = True
    max_T: float = None
    wing_sweep: object = None
    frozen_thermo: object = None
    jacobian_block: object = None
    branch_rows: object = None
    self_neutral: bool = False

    def __post_init__(self):
        if self.potential_kind not in ("kinetic", "physical"):
            raise ValueError(f"potential_kind must be 'kinetic' or "
                             f"'physical', got {self.potential_kind!r}")

    def slot(self, position):
        """This phase's baryon-potential slot name at positional label
        `position` ('H' or 'Q'): the prefix says what the slot carries."""
        prefix = "mu_tilde_B_" if self.potential_kind == "kinetic" else "mu_B_"
        return f"{prefix}{position}"


# =============================================================================
# QUARK PHASE  (vMIT)
# =============================================================================
def quark_phase(mu_u, mu_d, mu_s, T=0.0, params=None):
    """vMIT quark phase at fixed physical quark chemical potentials.

    The vMIT vector interaction makes mu_eff = mu - V(n) density-dependent, so
    the flavor densities are found by a small root solve
    (`eos.vmit.thermodynamics.thermo_from_mu`) before the full block is
    assembled.
    Quark sector only: no leptons, no photons.

    Charge decomposition (vMIT's convention, shared with the hadronic side):
    mu_B = mu_u + 2 mu_d, mu_C = mu_u - mu_d, mu_S = mu_s - mu_d.

    # ponytail: no warm start. The quark solve is ~7% of a mixed-point solve
    # (three unknowns, seeded at the free-gas limit and converging in a few
    # steps), and adding one would mean reaching into the frozen eos/vmit
    # engine. Revisit only if a profile says the quark side has become hot.
    """
    if params is None:
        params = VMITParameters.default()
    n_u, n_d, n_s, _P, _e, _s, _nB = _vmit_from_mu(mu_u, mu_d, mu_s, T,
                                                   params)
    th = _vmit_from_mu_n(mu_u, mu_d, mu_s, n_u, n_d, n_s, T, params)
    # The single universal vector shift V = a hc (n_u + n_d + n_s); it is what
    # separates the physical potentials from the effective ones.
    V = params.a * hc * (th.n_u + th.n_d + th.n_s)
    return PhaseThermo(
        T=T,
        densities={"u": th.n_u, "d": th.n_d, "s": th.n_s},
        fields={"V": V},
        n_B=th.n_B, n_C=th.n_C, n_S=th.n_S,
        P=th.P, eps=th.e, s=th.s,
        mu_B=th.mu_B, mu_C=th.mu_C, mu_S=th.mu_S,
        mu_i={"u": mu_u, "d": mu_d, "s": mu_s},
        mu_eff_i={"u": mu_u - V, "d": mu_d - V, "s": mu_s - V},
        m_eff_i={"u": params.m_u, "d": params.m_d, "s": params.m_s},
        mu_dot_n=mu_u * th.n_u + mu_d * th.n_d + mu_s * th.n_s,
)


# =============================================================================
# HADRONIC PHASE  (DD2)
# =============================================================================
def hadronic_seed(par, flags, T, n_B_guess):
    """Starting field configuration for the phase-internal solve: the fields of
    a charge-neutral beta-equilibrium DD2 solve at `n_B_guess`.

    Expensive (a full DD2 solve) but guaranteed physical, m* > 0, which a
    linearized estimate is not at high density.

    Note what this does *not* depend on: the charge potentials. Within one
    mixed-phase solve, where only those potentials vary, the seed is a
    constant — so compute it once and pass it back in through `hadronic_phase`'s
    `x0` rather than rebuilding it on every residual evaluation. Doing so is
    what makes the mixed solve affordable, and because the seed is identical
    every time, it changes no converged number.

    The thermal meson gas is switched OFF for the seed, and must be. The gas
    sources none of the four field equations -- it rides on them -- so it
    changes nothing this function returns except whether it can return at all:
    `eos.dd2` REFUSES a Bose-condensed gas by raising, and in beta equilibrium
    the gas is condensed above n_B ~ 0.3 fm^-3 at these temperatures, so a
    seed built with the flags passed through simply raised. That made the
    hadronic adapter unusable with the gas on, and it hid the condensation
    check downstream, which never got the chance to run.

    Returns [sigma, omega0, rho0, (phi0), (sigma_star), nB_nat]; the density
    is in natural units, the rest in MeV.
    """
    fields_only = replace(flags, thermal_mesons=False,
                          thermal_vectors=False, photons=False)
    base = solve_beta_eq_neutrinoless(par, n_B_guess, fields_only, T=T,
                               check_consistency=False)
    fields = base.matter.fields
    x = [fields["sigma"], fields["omega0"], fields["rho0"]]
    if flags.hyperons and par.has_phi_coupling:
        x.append(fields["phi0"] if fields["phi0"] != 0.0 else -1.0e-3)
    if flags.hyperons and par.has_sigma_star_coupling:
        x.append(fields["sigma_star"] if fields["sigma_star"] != 0.0 else 1.0e-3)
    x.append(n_B_guess * hc3)
    return x


def hadronic_phase(par, flags, mu_tilde_B, mu_C, mu_S=0.0, T=0.0,
                   n_B_guess=0.2, x0=None, return_state=False):
    """DD2 hadronic phase at fixed kinetic charge potentials.

    Inputs are the KINETIC baryon potential `mu_tilde_B = mu_B - Sigma^R` (which
    keeps the rearrangement self-energy and its density circularity out of the
    iteration — see CLAUDE.md §2), the non-leptonic charge potential `mu_C`
    (= mu_C) and the strangeness potential `mu_S`.

    A thin call to `eos.dd2.thermodynamics.thermo_from_mu`, which solves
    the DD-RMF meson fields and the phase's own baryon density
    self-consistently. dd2 owns that solve, because it is dd2's own
    self-consistency and nothing about it depends on a mode; this adapter's job
    is only to present the result on the phase-adapter contract. Until that
    commit the residual, its seed and its gate lived here as a SECOND
    implementation of dd2's field equations, free to drift from the first.
    Returns an fm-based `PhaseThermo` with the physical
    `mu_B = mu_tilde_B + Sigma^R` restored at assembly.

    If the species flags enable a thermal meson gas, it is added at the
    converged potentials and fields exactly as `eos/dd2/solver.solve`
    does: an additive ideal Bose gas contributing P, eps, s and its own
    mu*_j n_j to the chemical-potential sum.

    The gas is NOT a spectator to the charge bookkeeping. A thermal pi/K gas
    carries net electric charge and strangeness, so it enters n_C and n_S --
    and hence neutrality, the fixed-Y_C condition and the mixed-phase charge
    residuals -- not only eps, P and s. At T = 40 MeV the pion gas carries about
    15% of the non-leptonic charge, so treating it as a spectator is not a
    small error.

    `x0` is the starting field configuration; pass the (constant, per-solve)
    result of `hadronic_seed` rather than letting this rebuild it every call.
    It must be a *deterministic* function of the caller's fixed inputs — seeding
    from the previous trial point's converged state instead makes this function
    non-reproducible at a given set of potentials, which in turn corrupts any
    finite-difference Jacobian taken of the mixed residual.

    `return_state=True` also returns the converged internal vector, so the
    Jacobian can differentiate the phase without re-solving it.
    """
    # dd2 seeds itself from its own field equations, which keeps a mode out of
    # its thermodynamics but is weaker than a solved starting point. Here the
    # stronger seed is available and this is the hot path, so supply it: a
    # charge-neutral beta-equilibrium solve at n_B_guess, which is physical by
    # construction and independent of the charge potentials.
    state, internal = _dd2_at_mu(
        par, flags, mu_tilde_B, mu_C, mu_S, T=T, n_B_guess=n_B_guess,
        x0=x0,
        x0_fallback=lambda: hadronic_seed(par, flags, T, n_B_guess),
        return_state=True)
    # dd2's thermodynamics already returns the shared eos.general.state
    # record, so present it as-is: same floats, no re-packaging.
    return (state, internal) if return_state else state


def _dd2_wing_kwargs(spec, flags):
    """`sweep` mode arguments for the DD2 wing, from the spec.

    The dispatch reads the spec's regimes, not a mode name, so any regime
    combination the window can solve gets a consistent wing. Beta equilibrium
    reduces to exactly the call `sweep` makes.
    """
    if spec.C is Regime.NOT_CONSERVED:                  # beta equilibrium
        kw = dict(charge_mode="neutral")
        if spec.L_e is Regime.GLOBAL:                   # trapped neutrinos
            if not flags.neutrinos:
                raise ValueError(
                    "a trapped-neutrino hybrid needs "
                    "SpeciesFlags(neutrinos=True): the hadronic wing solves "
                    "at fixed Y_Le and must carry the neutrino population")
            kw.update(lepton_mode="trapped", Y_Le=spec.targets["Y_Le"])
        return kw
    kw = dict(charge_mode="fixed", Y_C=spec.targets["Y_C"],
              yc_leptons=spec.yc_leptons)
    if spec.S is Regime.GLOBAL:
        kw.update(strange_mode="fixed", Y_S=spec.targets["Y_S"])
    return kw


def _vmit_wing_solve(spec, n_B, T, params, flags):
    """One pure vMIT point at the spec's equilibrium.

    There is no naming difference left to absorb: vmit names the condition
    Y_Le, as the engine and CLAUDE.md section 5 do. Each point cold-starts
    from vmit's own default guess
    — those solves are cheap and robust, and a cold start keeps every wing
    row exactly reproducible by the pure model's own call at the same
    conditions, which is what test/mixed/test_hybrid_modes.py asserts.

    `flags` is vMIT's own `SpeciesFlags`, the caller's: a wing row is stitched
    into the hybrid table as it stands, so it carries the same radiation the
    window does (`eos.mixed.species`).
    """
    from eos.vmit.solver import (
        solve_beta_eq_neutrinoless as _vmit_beta,
        solve_fixed_yc as _vmit_yc,
        solve_fixed_yc_ys as _vmit_yc_ys,
        solve_beta_eq_neutrino_trapped as _vmit_trapped,
    )
    if spec.C is Regime.NOT_CONSERVED:                  # beta equilibrium
        if spec.L_e is Regime.GLOBAL:
            return _vmit_trapped(params, n_B, spec.targets["Y_Le"], T,
                                 flags)
        return _vmit_beta(params, n_B, T, flags)
    if spec.S is Regime.GLOBAL:
        return _vmit_yc_ys(params, n_B, spec.targets["Y_C"],
                           spec.targets["Y_S"], T, flags,
                           leptons=spec.yc_leptons)
    return _vmit_yc(params, n_B, spec.targets["Y_C"], T, flags,
                    leptons=spec.yc_leptons)



def _dd2_frozen_block(par, flags, n_B, Y_C, Y_S, T, x0=None):
    """(P, eps, n_C) of DD2 matter at `n_B` with Y_C and Y_S held.

    Matter only: no leptons, no photons. `x0` is the octet unknown vector to
    start from and is what keeps this solvable deep in a mixed phase.
    """
    # strange_mode='fixed' only when strangeness can actually vary; for
    # nucleonic matter it would add an inert unknown to the solve.
    strange = "fixed" if flags.has_strange_baryons else "eq"
    p = solve(par, n_B, replace(flags, photons=False), T=T, x0=x0,
                    charge_mode="fixed", Y_C=Y_C,
                    strange_mode=strange, Y_S=Y_S, yc_leptons=False,
                    check_consistency=False)
    return p.P, p.eps, Y_C * n_B


def _vmit_frozen_block(params, n_u, n_d, n_s, T):
    """(P, eps, n_C) of vMIT matter at the given flavour densities.

    Rescaling the flavour densities freezes the quark composition exactly — no
    re-solve, and no chance of the solve drifting to another root.
    """
    _mu_u, _mu_d, _mu_s, P, eps, _s, _n_B = _vmit_from_n(n_u, n_d, n_s, T,
                                                         params)
    return P, eps, quark_charges(n_u, n_d, n_s)[1]


# =============================================================================
# THE SHIPPED PAIRINGS
# =============================================================================
# Each factory closes over one model's parameters and returns a `Phase`.
# A pairing is any two of them, and every one of them is written the same
# way; `default_pair` names the DD2 + vMIT one for convenience only.

def dd2_phase(par, flags):
    """The DD2 hadronic phase as a `Phase` (kinetic potential slot)."""
    if getattr(flags, "sigma_star", False):
        raise NotImplementedError(
            "SpeciesFlags.sigma_star (hidden-strange scalar) is not wired in "
            "the hadronic phase")

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        return hadronic_phase(par, flags, mu, mu_C, mu_S, T=T,
                              n_B_guess=(0.2 if n_B_guess is None
                                         else n_B_guess),
                              x0=x0, return_state=return_state)

    def seed(T, n_B_guess):
        return hadronic_seed(par, flags, T, n_B_guess)

    def cold_start(n_B, T):
        # A charge-neutral beta-equilibrium solve: physical by construction
        # and independent of the charge potentials. The meson gas is switched
        # off for the same reason `hadronic_seed` switches it off.
        seed_flags = replace(flags, thermal_mesons=False,
                             thermal_vectors=False, photons=False)
        base = solve_beta_eq_neutrinoless(par, n_B, seed_flags, T=T,
                                   check_consistency=False)
        m = base.matter
        return m.mu_B - m.Sigma_R, base.leptons.mu_e, m.mu_B

    def wing_sweep(spec, n_B_grid, T):
        # The pure DD2 wing at the spec's own equilibrium, warm-started with
        # dd2's own continuation; a point past the scalar-collapse boundary
        # ends the sweep rather than raising.
        kw = _dd2_wing_kwargs(spec, flags)
        return [(p.n_B, p.P, p.eps)
                for p in sweep(par, n_B_grid, flags, T=T,
                                     stop_at_boundary=True, **kw)]

    def branch_rows(spec, n_B_grid, T):
        # The same wing as full rows, for `eos.mixed.branches`: the slot
        # potential is the KINETIC one, mu_B - Sigma^R, as `thermo` takes it.
        from eos.dd2.table import hadronic_row
        kw = _dd2_wing_kwargs(spec, flags)
        grid = np.sort(np.asarray(n_B_grid, dtype=float))
        if grid.size == 0:
            return []
        rows = []
        for p in sweep(par, grid, flags, T=T, stop_at_boundary=True, **kw):
            m = p.matter
            row = hadronic_row(p)
            row.update(branch="DD2", mu_slot=m.mu_B - m.Sigma_R)
            rows.append(row)
        return rows

    def frozen_thermo(th, scale, T, mu_slot=None):
        # This phase compressed by `scale` with its own Y_C and Y_S held (the
        # frozen convention of eos.mixed.responses). The octet solve is
        # seeded from the phase's state at its own slot potential; without
        # that the fallback seeds from nucleonic beta equilibrium, which a
        # mixed phase's hadronic component is nowhere near, and roughly one
        # point in six comes back nan. The seed is deterministic, so both
        # stencil points of a derivative receive the same vector.
        x0 = None
        if mu_slot is not None and th.n_B > 0.0:
            try:
                _th, state = hadronic_phase(par, flags, mu_slot, th.mu_C,
                                            th.mu_S, T=T, n_B_guess=th.n_B,
                                            return_state=True)
                x0 = list(state["x_phase"][:-1]) + [mu_slot, th.mu_C]
                if flags.has_strange_baryons:
                    x0.append(th.mu_S)
            except RuntimeError:
                x0 = None
        return _dd2_frozen_block(par, flags, th.n_B * scale,
                                 th.n_C / th.n_B, th.n_S / th.n_B, T, x0=x0)

    try:                       # backends/ is deletable; absent means numeric
        from eos.mixed.backends.jacobian import _hadronic_block
        jac = (lambda mu, mu_C, mu_S, T, state, th:
               _hadronic_block(par, flags, mu, mu_C, mu_S, T, state))
    except ImportError:
        jac = None

    return Phase(name="DD2", thermo=thermo, potential_kind="kinetic",
                 seed=seed, cold_start=cold_start, wing_sweep=wing_sweep,
                 frozen_thermo=frozen_thermo, jacobian_block=jac,
                 branch_rows=branch_rows)


def vmit_phase(params=None, flags=None):
    """The vMIT quark phase as a `Phase` (physical potential slot).

    The (mu_B, mu_C, mu_S) -> (mu_u, mu_d, mu_s) rotation happens HERE, so
    the engine hands every adapter the same conserved-charge potentials and
    no flavour basis leaks past this closure.

    `flags` is vMIT's own `SpeciesFlags`; omitted, every sector is off. The
    wing follows it, exactly as `dd2_phase`'s does, so that a hybrid table's
    wings and window agree about the phase-common radiation at T > 0
    (`eos.mixed.species`).
    """
    if params is None:
        params = VMITParameters.default()
    if flags is None:
        flags = VMITFlags()
    if flags.two_flavour:
        raise NotImplementedError(
            "SpeciesFlags.two_flavour is not wired in the vMIT phase: the "
            "phase-internal surface `thermo` and the analytic quark Jacobian "
            "block (eos/mixed/backends/jacobian.py) are both written for "
            "three flavours, so honouring it in the wing alone would give a "
            "hybrid table whose wings and window describe different matter")

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        mu_u, mu_d, mu_s = quark_potentials(mu, mu_C, mu_S)
        th = quark_phase(mu_u, mu_d, mu_s, T=T, params=params)
        return (th, None) if return_state else th

    def cold_start(n_B, T):
        from eos.vmit.solver import solve_beta_eq_neutrinoless as _vmit_beta
        # Potentials only: P, eps and s are discarded, so the photon gas
        # would be dead weight even if the mixture did not count it itself.
        q = _vmit_beta(params, n_B, T, _VMIT_MATTER_ONLY)
        return q.mu_B, q.mu_e, q.mu_B

    def wing_sweep(spec, n_B_grid, T):
        # The pure vMIT wing at the spec's own equilibrium. A point that
        # fails or does not converge is a hole, matching the window sweep.
        out = []
        for n in n_B_grid:
            try:
                q = _vmit_wing_solve(spec, float(n), T, params, flags)
            except Exception:
                continue
            if not q.converged:
                continue
            out.append((q.n_B, q.P, q.eps))
        return out

    def frozen_thermo(th, scale, T, mu_slot=None):
        # Rescaling the flavour densities freezes the composition exactly.
        return _vmit_frozen_block(params, th.densities["u"] * scale,
                                  th.densities["d"] * scale,
                                  th.densities["s"] * scale, T)

    try:
        from eos.mixed.backends.jacobian import _quark_block
        jac = (lambda mu, mu_C, mu_S, T, state, th:
               _quark_block(mu, mu_C, mu_S, T, params, th))
    except ImportError:
        jac = None

    return Phase(name="vMIT", thermo=thermo, potential_kind="physical",
                 cold_start=cold_start, wing_sweep=wing_sweep,
                 frozen_thermo=frozen_thermo, jacobian_block=jac)


def default_pair(par, flags=None, vmit_params=None):
    """The DD2 + vMIT pairing, as a `Phase` pair.

    A named convenience for ONE pairing, and nothing more: it occupies no
    position in any signature that `(sfho_phase(...), njl_phase(...))` cannot
    occupy equally, which is the whole of what makes DD2 and vMIT ordinary
    here. `flags` is DD2's own `SpeciesFlags` (the hadronic phase's per-model
    sectors); the mixture's phase-common ones are the engine's `species=`
    argument, not this.
    """
    flags = DD2SpeciesFlags() if flags is None else flags
    # Photons are phase-common: the mixture counts them once, and both wings
    # must carry whatever it carries. One flags object in, one answer out.
    return dd2_phase(par, flags), \
           vmit_phase(vmit_params, VMITFlags(photons=flags.photons))


def sfho_phase(par, flags):
    """The SFHo hadronic phase as a `Phase` (physical potential slot).

    SFHo's couplings are constants — no rearrangement term — so the slot
    carries the physical mu_B and its adapter surface is
    `eos.sfho.thermodynamics.thermo_from_mu` (four meson fields solved,
    the densities following outright from the potentials and fields).
    """
    from eos.sfho.solver import (
        solve_beta_eq_neutrinoless as _sfho_beta,
        solve_beta_eq_neutrino_trapped as _sfho_trapped,
        solve_fixed_yc as _sfho_yc,
        solve_fixed_yc_ys as _sfho_yc_ys,
    )
    from eos.sfho.thermodynamics import thermo_from_mu as _sfho_at_mu

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        return _sfho_at_mu(par, flags, mu, mu_C, mu_S, T=T,
                           n_B_guess=(0.2 if n_B_guess is None
                                      else n_B_guess),
                           x0=x0, return_state=return_state)

    def cold_start(n_B, T):
        p = _sfho_beta(par, n_B, flags, T=T)
        if not p.converged:
            raise RuntimeError(f"sfho cold start failed at n_B={n_B}")
        return p.matter.mu_B, p.leptons.mu_e, p.matter.mu_B

    def _wing_point(spec, n_B, T):
        # ponytail: cold start per point; sfho's density-scaled default guess
        # converges on wing-like states. Warm-start via sfho's own
        # warm_start(point, spec) if a wing ever shows holes.
        if spec.C is Regime.NOT_CONSERVED:
            if spec.L_e is Regime.GLOBAL:
                return _sfho_trapped(par, n_B, spec.targets["Y_Le"], flags,
                                     T=T)
            return _sfho_beta(par, n_B, flags, T=T)
        if spec.S is Regime.GLOBAL:
            return _sfho_yc_ys(par, n_B, spec.targets["Y_C"],
                               spec.targets["Y_S"], flags, T=T,
                               leptons=spec.yc_leptons)
        return _sfho_yc(par, n_B, spec.targets["Y_C"], flags, T=T,
                        leptons=spec.yc_leptons)

    def wing_sweep(spec, n_B_grid, T):
        out = []
        for n in n_B_grid:
            try:
                p = _wing_point(spec, float(n), T)
            except Exception:
                continue
            if not p.converged:
                continue
            out.append((p.n_B, p.P, p.eps))
        return out

    def frozen_thermo(th, scale, T, mu_slot=None):
        # Y_C and Y_S held while the species re-equilibrate within them,
        # matter only — the same convention as the DD2 block.
        n = th.n_B * scale
        # Matter only: this block's P and eps ARE the frozen sound speed, so
        # a photon gas in it is not a seed's dead weight but a wrong number.
        # `_dd2_frozen_block` strips them the same way.
        matter = replace(flags, photons=False)
        if flags.hyperons:
            p = _sfho_yc_ys(par, n, th.n_C / th.n_B, th.n_S / th.n_B, matter,
                            T=T, leptons=False)
        else:
            p = _sfho_yc(par, n, th.n_C / th.n_B, matter, T=T, leptons=False)
        if not p.converged:
            raise RuntimeError(f"sfho frozen block failed at n_B={n}")
        return p.P, p.eps, (th.n_C / th.n_B) * n

    return Phase(name="SFHo", thermo=thermo, potential_kind="physical",
                 cold_start=cold_start, wing_sweep=wing_sweep,
                 frozen_thermo=frozen_thermo)


def did_seed(par, flags, T, n_B_guess):
    """Starting state for the DID phase-internal solve: a solved beta-equilibrium
    point at `n_B_guess`, in the layout `did.thermodynamics` iterates on.

    Expensive (a full DID solve) but guaranteed physical, and -- this is the
    point -- INDEPENDENT of the charge potentials, which are the only thing
    that varies within one mixed-phase solve. So it is computed once and
    passed back through `x0`, and because it is identical every time it
    changes no converged number.

    The thermal meson gas is switched off for the seed, as it is for DD2: the
    gas sources none of the field equations, so it changes nothing here except
    whether the seed can be built at all.
    """
    from eos.did.solver import solve_beta_eq_neutrinoless as _did_beta

    seed_flags = replace(flags, thermal_mesons=False)
    point = _did_beta(par, n_B_guess, seed_flags, T=T)
    if not point.converged:
        raise RuntimeError(
            f"DID seed failed at n_B={n_B_guess}, T={T} "
            f"(residual {point.error:.2e})")
    return [point.sigma, point.omega, point.rho, point.phi, point.beta,
            point.Sigma_t, point.n_B]


def did_phase(par, flags):
    """The DID hadronic phase as a `Phase` (kinetic potential slot).

    DID's couplings depend on the density AND on the isospin asymmetry, so its
    phase-internal solve closes seven equations rather than four: the meson
    fields, the phase's own density, its asymmetry beta and the isospin
    rearrangement self-energy Sigma^t. All of that is `eos.did`'s own business
    and stays inside `eos.did.thermodynamics.thermo_from_mu`; what
    reaches the engine is the same `PhaseThermo` every other adapter returns.

    The slot carries the KINETIC potential mu~_B = mu_B - Sigma^r, as DD2's
    does and for the same reason: the density rearrangement term is a function
    of the density this solve is finding. The SECOND rearrangement term is not
    absorbed that way -- it is weighted by (tau_3i - beta) and so differs per
    species -- and stays inside the phase, which is exactly what the adapter
    contract allows a phase to keep to itself.
    """
    from eos.did.solver import (
        solve_beta_eq_neutrinoless as _did_beta,
        solve_beta_eq_neutrino_trapped as _did_trapped,
        solve_fixed_yc as _did_yc,
        solve_fixed_yc_ys as _did_yc_ys,
    )
    from eos.did.thermodynamics import thermo_from_mu as _did_at_mu

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        return _did_at_mu(par, flags, mu, mu_C, mu_S, T=T,
                          n_B_guess=(0.2 if n_B_guess is None else n_B_guess),
                          x0=x0,
                          x0_fallback=lambda: did_seed(par, flags, T,
                                                       0.2 if n_B_guess is None
                                                       else n_B_guess),
                          return_state=return_state)

    def seed(T, n_B_guess):
        return did_seed(par, flags, T, n_B_guess)

    def cold_start(n_B, T):
        point = _did_beta(par, n_B, flags, T=T)
        if not point.converged:
            raise RuntimeError(f"DID cold start failed at n_B={n_B}, T={T}")
        return point.mu_B - point.Sigma_r, point.mu_e, point.mu_B

    def _wing_point(spec, n_B, T, x0=None):
        if spec.C is Regime.NOT_CONSERVED:
            if spec.L_e is Regime.GLOBAL:
                return _did_trapped(par, n_B, spec.targets["Y_Le"], flags, T=T,
                                    x0=x0)
            return _did_beta(par, n_B, flags, T=T, x0=x0)
        if spec.S is Regime.GLOBAL:
            return _did_yc_ys(par, n_B, spec.targets["Y_C"],
                              spec.targets["Y_S"], flags, T=T,
                              leptons=spec.yc_leptons, x0=x0)
        return _did_yc(par, n_B, spec.targets["Y_C"], flags, T=T,
                       leptons=spec.yc_leptons, x0=x0)

    def wing_sweep(spec, n_B_grid, T):
        # The pure DID wing at the spec's own equilibrium. Warm-started along
        # the grid, because the wing runs through the hyperon onsets, where a
        # cold start at one density lands on the branch below the threshold.
        out, x0 = [], None
        for n in n_B_grid:
            try:
                point = _wing_point(spec, float(n), T, x0=x0)
            except (RuntimeError, ValueError):
                x0 = None
                continue
            if not point.converged:
                x0 = None
                continue
            out.append((point.n_B, point.P, point.eps))
            x0 = _did_warm(point, spec, flags)
        return out

    def frozen_thermo(th, scale, T, mu_slot=None):
        # This phase compressed by `scale` with its own Y_C and Y_S held (the
        # frozen convention of eos.mixed.responses), matter only. Seeded from
        # the phase's own state so the two stencil points of a derivative
        # start from the same deterministic vector.
        n_B = th.n_B * scale
        Y_C, Y_S = th.n_C / th.n_B, th.n_S / th.n_B
        matter = replace(flags, photons=False)     # see `sfho_phase`
        if flags.hyperons:
            point = _did_yc_ys(par, n_B, Y_C, Y_S, matter, T=T, leptons=False)
        else:
            point = _did_yc(par, n_B, Y_C, matter, T=T, leptons=False)
        if not point.converged:
            raise RuntimeError(f"DID frozen block failed at n_B={n_B}")
        return point.P, point.eps, Y_C * n_B

    return Phase(name="DID", thermo=thermo, potential_kind="kinetic",
                 seed=seed, cold_start=cold_start, wing_sweep=wing_sweep,
                 frozen_thermo=frozen_thermo)


def _did_warm(point, spec, flags):
    """The DID warm start for a wing sweep, in the mode the spec declares."""
    from eos.did.solver import warm_start as _warm
    from eos.general.modes import (
        beta_eq_neutrinoless, beta_eq_neutrino_trapped, fixed_YC, fixed_YC_YS,
    )
    if spec.C is Regime.NOT_CONSERVED:
        mode = (beta_eq_neutrino_trapped(spec.targets["Y_Le"])
                if spec.L_e is Regime.GLOBAL else beta_eq_neutrinoless())
    elif spec.S is Regime.GLOBAL:
        mode = fixed_YC_YS(spec.targets["Y_C"], spec.targets["Y_S"],
                           leptons=spec.yc_leptons)
    else:
        mode = fixed_YC(spec.targets["Y_C"], leptons=spec.yc_leptons)
    return _warm(point, mode)


def zl_phase(params=None, flags=None):
    """The ZL nucleonic phase as a `Phase` (physical potential slot).

    The species-basis rotation happens here — mu_p = mu_B + mu_C,
    mu_n = mu_B — and ZL carries no strangeness: `supports_S=False`, so any
    modes that conserves S globally raises before a solve, and mu_S never
    reaches the model.

    `flags` is ZL's own `SpeciesFlags`; omitted, every sector is off. The wing
    follows it, so a hybrid table's wings and window agree about the
    phase-common radiation at T > 0 (`eos.mixed.species`).
    """
    from eos.zl.parameters import Parameters as ZLParameters
    from eos.zl.species import SpeciesFlags as ZLFlags
    from eos.zl.thermodynamics import thermo_from_mu as _zl_from_mu
    from eos.zl.thermodynamics import thermo_from_n as _zl_from_n
    from eos.zl.solver import (
        solve_beta_eq_neutrinoless as _zl_beta,
        solve_beta_eq_neutrino_trapped as _zl_trapped,
        solve_fixed_yc as _zl_yc,
    )
    if params is None:
        params = ZLParameters.default()
    if flags is None:
        flags = ZLFlags()
    # The cold start reads potentials and discards P, eps and s, so the
    # radiation would be dead weight; `dd2_phase` strips it for the same
    # reason. The wing keeps it -- see the docstring.
    cold_flags = replace(flags, photons=False)

    def _as_record(m, mu_p, mu_n, T):
        return PhaseThermo(
            T=T, mu_B=m.mu_B, mu_C=m.mu_C, mu_S=0.0,
            # ZL's interaction potentials are functions of (n_p, n_n) and are
            # not carried on its MatterThermo; nothing downstream reads them.
            fields={},
            densities={"p": m.n_p, "n": m.n_n},
            mu_i={"p": mu_p, "n": mu_n},
            mu_eff_i={}, m_eff_i={},
            n_B=m.n_B, n_C=m.n_C, n_S=0.0,
            P=m.P, eps=m.e, s=m.s,
            mu_dot_n=mu_p * m.n_p + mu_n * m.n_n)

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        mu_p, mu_n = mu + mu_C, mu
        m = _zl_from_mu(mu_p, mu_n, T, params=params)
        th = _as_record(m, mu_p, mu_n, T)
        return (th, None) if return_state else th

    def cold_start(n_B, T):
        p = _zl_beta(params, n_B, cold_flags, T)
        if not p.converged:
            raise RuntimeError(f"zl cold start failed at n_B={n_B}")
        return p.mu_B, p.mu_e, p.mu_B

    def _wing_point(spec, n_B, T):
        if spec.C is Regime.NOT_CONSERVED:
            if spec.L_e is Regime.GLOBAL:
                return _zl_trapped(params, n_B, spec.targets["Y_Le"],
                                   flags, T)
            return _zl_beta(params, n_B, flags, T)
        return _zl_yc(params, n_B, spec.targets["Y_C"], flags, T,
                      leptons=spec.yc_leptons)

    def wing_sweep(spec, n_B_grid, T):
        out = []
        for n in n_B_grid:
            try:
                p = _wing_point(spec, float(n), T)
            except Exception:
                continue
            if not p.converged:
                continue
            out.append((p.n_B, p.P, p.eps))
        return out

    def frozen_thermo(th, scale, T, mu_slot=None):
        # Two species: holding Y_C freezes the composition exactly, and the
        # inverse direction needs no fixed point at all.
        Y_C = th.n_C / th.n_B
        n_B = th.n_B * scale
        m = _zl_from_n((1.0 - Y_C) * n_B, Y_C * n_B, T, params=params)
        return m.P, m.e, Y_C * n_B

    return Phase(name="ZL", thermo=thermo, potential_kind="physical",
                 cold_start=cold_start, supports_S=False,
                 wing_sweep=wing_sweep, frozen_thermo=frozen_thermo)


def alphabag_phase(params=None, flags=None):
    """The alphaBag quark phase as a `Phase` (physical potential slot).

    `eos.alphabag.thermodynamics.thermo_from_mu` is a pure evaluation — the
    perturbative-QCD-corrected couplings are explicit in mu, so there is no
    internal solve at all. The flavour rotation happens here, as in
    `vmit_phase`. No `frozen_thermo`: alphabag exposes no
    thermo-at-given-densities surface, so the frozen-composition responses
    raise for a pairing that includes it (docs/DEFERRED.md).

    `flags` is alphaBag's own `SpeciesFlags`; omitted, every sector is off.
    The wing follows it, so a hybrid table's wings and window agree about the
    phase-common radiation at T > 0 (`eos.mixed.species`). Three of the
    model's sectors have no counterpart in the window and RAISE rather than
    becoming a wing-only gas: see below.
    """
    from eos.alphabag.parameters import Parameters as ABParameters
    from eos.alphabag.species import SpeciesFlags as ABFlags
    from eos.alphabag.thermodynamics import thermo_from_mu as _ab_from_mu
    from eos.alphabag.solver import (
        solve_beta_eq_neutrinoless as _ab_beta,
        solve_beta_eq_neutrino_trapped as _ab_trapped,
        solve_fixed_yc as _ab_yc,
        solve_fixed_yc_ys as _ab_yc_ys,
    )
    if params is None:
        params = ABParameters.default()
    if flags is None:
        flags = ABFlags()
    # Three sectors the wing could solve and the mixture could not match, so
    # each would become a gas present in the wing rows and absent from the
    # window rows -- the kink this adapter's `photons` handling exists to
    # prevent. CLAUDE.md section 4: an unimplemented flag raises, never a
    # silent no-op.
    if flags.gluons:
        raise NotImplementedError(
            "SpeciesFlags.gluons is not wired in the alphaBag phase: the "
            "phase-internal surface `thermo` adds no gluon gas, so the "
            "sector would reach a hybrid table's wing rows and not its "
            "window rows")
    if flags.thermal_neutrinos:
        raise NotImplementedError(
            "SpeciesFlags.thermal_neutrinos is not wired in the alphaBag "
            "phase, and eos.mixed.species.SpeciesFlags refuses it at the "
            "mixture level too")
    if flags.two_flavour:
        raise NotImplementedError(
            "SpeciesFlags.two_flavour is not wired in the alphaBag phase: "
            "`thermo` is written for three flavours, so honouring it in the "
            "wing alone would give a hybrid table whose wings and window "
            "describe different matter")
    # The cold start reads potentials and discards P, eps and s, so the
    # radiation would be dead weight; `dd2_phase` strips it for the same
    # reason. The wing keeps it -- see the docstring.
    cold_flags = replace(flags, photons=False)

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        mu_u, mu_d, mu_s = quark_potentials(mu, mu_C, mu_S)
        m = _ab_from_mu(mu_u, mu_d, mu_s, T, params)
        th = PhaseThermo(
            T=T, mu_B=m.mu_B, mu_C=m.mu_C, mu_S=m.mu_S,
            fields={},                     # couplings explicit in mu: no field
            densities={"u": m.n_u, "d": m.n_d, "s": m.n_s},
            mu_i={"u": mu_u, "d": mu_d, "s": mu_s},
            mu_eff_i={}, m_eff_i={},
            n_B=m.n_B, n_C=m.n_C, n_S=m.n_S,
            P=m.P, eps=m.e, s=m.s,
            mu_dot_n=mu_u * m.n_u + mu_d * m.n_d + mu_s * m.n_s)
        return (th, None) if return_state else th

    def cold_start(n_B, T):
        p = _ab_beta(params, n_B, T, cold_flags)
        if not p.converged:
            raise RuntimeError(f"alphabag cold start failed at n_B={n_B}")
        return p.mu_B, p.mu_e, p.mu_B

    def _wing_point(spec, n_B, T):
        if spec.C is Regime.NOT_CONSERVED:
            if spec.L_e is Regime.GLOBAL:
                return _ab_trapped(params, n_B, spec.targets["Y_Le"], T,
                                   flags)
            return _ab_beta(params, n_B, T, flags)
        if spec.S is Regime.GLOBAL:
            return _ab_yc_ys(params, n_B, spec.targets["Y_C"],
                             spec.targets["Y_S"], T, flags,
                             leptons=spec.yc_leptons)
        return _ab_yc(params, n_B, spec.targets["Y_C"], T, flags,
                      leptons=spec.yc_leptons)

    def wing_sweep(spec, n_B_grid, T):
        out = []
        for n in n_B_grid:
            try:
                p = _wing_point(spec, float(n), T)
            except Exception:
                continue
            if not p.converged:
                continue
            out.append((p.n_B, p.P, p.eps))
        return out

    return Phase(name="alphaBag", thermo=thermo, potential_kind="physical",
                 cold_start=cold_start, wing_sweep=wing_sweep)


def _model_mode(spec):
    """(mode, fractions, leptons) of a model's own solver, from a ChargeSpec.

    The inverse of `eos.mixed.table.make_charge_spec`, read off the regimes
    rather than off a mode name, so any regime combination the window can
    solve gets the matching pure branch. `leptons` is the fixed-fraction flag
    and None in beta equilibrium, where the leptons are the mode's own.
    """
    if spec.C is Regime.NOT_CONSERVED:
        if spec.L_e is Regime.GLOBAL:
            return ("beta_eq_neutrino_trapped",
                    {"Y_Le": spec.targets["Y_Le"]}, None)
        return "beta_eq_neutrinoless", {}, None
    if spec.S is Regime.GLOBAL:
        return ("fixed_YC_YS", {"Y_C": spec.targets["Y_C"],
                                "Y_S": spec.targets["Y_S"]}, spec.yc_leptons)
    return "fixed_YC", {"Y_C": spec.targets["Y_C"]}, spec.yc_leptons


def njl_phase(par, flags=None, patterns=None, backend="reference"):
    """ONE pairing pattern of three-flavour NJL as a `Phase`: a branch
    (physical potential slot).

    COLOUR NEUTRALITY IS CLOSED INSIDE IT. A colour-superconducting phase must
    carry mu_3 and mu_8 to be colour neutral, and those are not conserved
    charges of the mixed system -- no other phase has them, and there is
    nothing across the interface for them to equilibrate with. So they are
    solved within the phase, by `eos.njl.thermodynamics.thermo_from_mu`, and
    the engine never learns they exist. That is exactly what the phase-adapter
    contract asks for: "solving the phase's own internal self-consistency at
    those fixed potentials".

    A PHASE IS ONE PATTERN. `patterns` names exactly one, `("2SC",)`; None
    means `("unpaired",)` with the colour-superconducting sector off and
    raises with it on. Choosing BETWEEN patterns is not something a phase
    does: a phase that re-picks the largest-pressure pattern at every call has
    a step in mu_B where the winner changes, and the engine's differenced
    Newton step cannot cross it (measured: the mixed residual stalls at
    7e-2). The patterns of one parameter set are N branches, built by
    `njl_branches`, and the transitions between them -- with each window
    filled by the eta-mixed phase -- are `eos.mixed.branches.branch_table`'s.
    `name` is the pattern, which is how that driver labels the branch.

    THE SEED IS THE ROOT CHOICE, so there is none. The gap equation has three
    roots at any Fermi-surface mismatch and a solve reaches the one it starts
    near; with nothing to compare against, where it starts IS which root is
    reported. So there is no seed, and
    `seed_cacheable=False`. A solve whose free gaps close returns the state it
    found -- a 'CFL' layout can realise 2SC -- as the engine has always been
    handed it.

    `branch_rows` is the pure branch at a mode's own equilibrium, every
    density solved exactly and WALKED DOWN the grid
    (`eos.njl.table.branch_ladder`): a paired branch exists at the top of a
    range and ends below it, so walking down seeds each density from the root
    one step away and stops where the pattern stops -- the first density that
    fails, or comes back in another pattern's state. A branch that does not
    reach the top of the grid is therefore not found (docs/DEFERRED.md).
    `wing_sweep` is the same rows reduced to (n_B, P, eps).

    `frozen_thermo` is absent: NJL exposes no thermo-at-given-densities
    surface, so the frozen-composition responses raise for a pairing that
    includes it (docs/DEFERRED.md).

    `backend` is `eos.njl`'s own argument, passed through: 'reference' (the
    default, and what correctness is judged against) or 'fast', the jitted
    kernel and analytic Jacobian of `eos.njl.backends`. The two agree to
    round-off rather than bit for bit (CLAUDE.md section 9).
    """
    from eos.general.pairing import realised_pattern
    from eos.njl.parameters import Parameters as NJLParameters
    from eos.njl.species import SpeciesFlags as NJLFlags
    from eos.njl.thermodynamics import (internal_unknowns, thermo_from_mu,
                                        vacuum_solution)
    from eos.njl.solver import solve_beta_eq_neutrinoless as _njl_beta
    from eos.njl.table import (TableSpec as NJLTableSpec, branch_ladder,
                               quark_row)
    if par is None:
        par = NJLParameters.default()
    if flags is None:
        flags = NJLFlags()
    if patterns is None:
        if flags.csc:
            raise ValueError(
                "njl_phase: with SpeciesFlags(csc=True) name the ONE pattern "
                "this phase is, e.g. patterns=('2SC',). Every pattern of a "
                "parameter set is `njl_branches(par, flags)`, and the stable "
                "equation of state across them is "
                "`eos.mixed.branches.branch_table`")
        patterns = ("unpaired",)
    patterns = tuple(patterns)
    if len(patterns) != 1:
        raise ValueError(
            f"njl_phase holds ONE pattern, got {patterns}: a phase that "
            f"re-picks the largest-pressure pattern at every call has a step "
            f"where the winner changes. Build the branches with "
            f"`njl_branches(par, flags, patterns={patterns})` and construct "
            f"the transitions between them with "
            f"`eos.mixed.branches.branch_table`")
    pattern = patterns[0]
    vac = vacuum_solution(par)

    def _block(st):
        n = st.n_flavour / hc3
        mu_u, mu_d, mu_s = quark_potentials(st.mu_B, st.mu_C, st.mu_S)
        fields = {"M_u": st.M[0], "M_d": st.M[1], "M_s": st.M[2],
                  "Delta_1": st.Delta[0], "Delta_2": st.Delta[1],
                  "Delta_3": st.Delta[2], "mu_3": st.mu_3, "mu_8": st.mu_8,
                  "Sigma_V": st.Sigma_V, "Sigma_V3": st.Sigma_V3,
                  "Sigma_V8": st.Sigma_V8}
        # the singlet shifts every flavour alike, the octet each by its own
        # generator entry: `NJLState.Sigma_flavour` is the sum
        shift = st.Sigma_flavour
        return PhaseThermo(
            T=st.T, mu_B=st.mu_B, mu_C=st.mu_C, mu_S=st.mu_S, fields=fields,
            densities={"u": n[0], "d": n[1], "s": n[2]},
            mu_i={"u": mu_u, "d": mu_d, "s": mu_s},
            mu_eff_i={"u": mu_u - shift[0], "d": mu_d - shift[1],
                      "s": mu_s - shift[2]},
            m_eff_i={"u": st.M[0], "d": st.M[1], "s": st.M[2]},
            n_B=st.n_B, n_C=st.n_C, n_S=st.n_S,
            P=st.P, eps=st.eps, s=st.s,
            mu_dot_n=st.mu_dot_n / hc3)

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        st, ok, _ = thermo_from_mu(par, mu, mu_C, mu_S, T, pattern=pattern,
                                   x0=x0, vac=vac, backend=backend,
                                   methods=("hybr", "lm"))
        if not ok:
            raise RuntimeError(
                f"eos.njl: pattern {pattern!r} did not converge at "
                f"mu_B={mu:g}, mu_C={mu_C:g}, mu_S={mu_S:g}, T={T:g} MeV")
        th = _block(st)
        if not return_state:
            return th
        # The internal vector only where the state held its own layout: one
        # that collapsed onto another pattern's root is no seed for this one.
        held = realised_pattern(st.Delta) == pattern
        return th, (_internal_vector(st, par, pattern) if held else None)

    def cold_start(n_B, T):
        p = _njl_beta(par, n_B, T, flags=flags, patterns=(pattern,),
                      backend=backend)
        if not p.converged:
            raise RuntimeError(f"eos.njl cold start failed at n_B={n_B}")
        return p.mu_B, p.mu_e, p.mu_B

    def branch_rows(spec, n_B_grid, T):
        mode, fractions, leptons = _model_mode(spec)
        grid = np.sort(np.asarray(n_B_grid, dtype=float))
        # Built even for an empty grid: the TableSpec is where a mode, a
        # fraction or a pattern these flags forbid raises, which is what
        # `validate_wings` and `branch_table` call this for before any solve.
        line = NJLTableSpec(par=par, mode=mode,
                            axes={"nB": grid, "T": [float(T)]},
                            include=flags, fixed=fractions, leptons=leptons,
                            backend=backend, patterns=(pattern,))
        if grid.size == 0:
            return []
        n_fields = len(internal_unknowns(par, pattern))
        rows = []
        for point in branch_ladder(line, pattern, grid, float(T), fractions):
            row = quark_row(point)
            # `_seed` is this branch's own field vector at this state: the
            # fixed-density unknowns START with the fixed-potential ones
            # (`eos.njl.solver.unknown_slots`), so it is the prefix.
            row.update(branch=pattern, mu_slot=point.mu_B,
                       mu_nue=point.mu_nu,
                       _seed=np.array(point.x[:n_fields], dtype=float))
            rows.append(row)
        return rows

    def wing_sweep(spec, n_B_grid, T):
        return [(r["n_B"], r["P"], r["eps"])
                for r in branch_rows(spec, n_B_grid, T)]

    return Phase(name=pattern, thermo=thermo, potential_kind="physical",
                 seed=None, seed_cacheable=False, cold_start=cold_start,
                 wing_sweep=wing_sweep, branch_rows=branch_rows)


def njl_branches(par, flags=None, patterns=None, backend="fast"):
    """Every pairing pattern of one NJL parameter set, one `Phase` each.

    The branches `eos.mixed.branches.branch_table` constructs the stable
    equation of state across. `patterns` defaults to the model's own
    enumeration (`eos.njl.solver.patterns_for`: unpaired, 2SC and CFL with the
    colour-superconducting sector on, unpaired alone with it off, and the
    strange patterns dropped for two-flavour matter); a named pattern the
    flags forbid raises there. 'free' is refused: its layout is free to
    collapse, which is what it is for, so it names no branch.

    `backend` defaults to 'fast' because a construction solves every branch
    at every density and the window through the engine on top; pass
    'reference' for the path correctness is judged against.
    """
    from eos.njl.solver import patterns_for
    from eos.njl.species import SpeciesFlags as NJLFlags
    flags = NJLFlags() if flags is None else flags
    names = patterns_for(flags, patterns)
    if "free" in names:
        raise ValueError("pattern 'free' names no branch -- its layout is "
                         "free to collapse -- so it cannot be one of "
                         "njl_branches")
    return tuple(njl_phase(par, flags, patterns=(name,), backend=backend)
                 for name in names)


def _internal_vector(st, par, pattern):
    """The internal unknown vector of a solved NJL state, for a warm start.

    The layout is `eos.njl.thermodynamics.internal_unknowns`, rebuilt from the
    state rather than carried out of the solve, so the adapter stays a pure
    function of its arguments -- the mixed residual is finite-differenced, and
    an adapter that remembered its previous trial point would corrupt the
    Jacobian.
    """
    from eos.njl.thermodynamics import internal_unknowns, pack, state_values
    return pack(state_values(st), internal_unknowns(par, pattern))


def ccdm_phase(par, flags=None, branches=None, patterns=None):
    """ONE (chiral branch, pairing pattern) of the chiral colour-dielectric
    model as a `Phase`: a branch (physical slot).

    A PHASE IS ONE CANDIDATE. This model chooses a chiral/dielectric branch as
    well as a pairing pattern, and which pattern survives depends on the
    strange quark's effective mass, a property of the branch -- so its
    candidates are the PRODUCT of the two, and each is one `Phase`:
    `branches=("restored",)` with `patterns=("2SC",)`. Choosing between them
    is not something a phase does: a phase that re-picks the largest-pressure
    candidate at every call has a step where the winner changes, which the
    engine's differenced Newton step cannot cross. The candidates of one
    parameter set are `ccdm_branches`, and the transitions between them are
    `eos.mixed.branches.branch_table`'s. `patterns=None` means
    `("unpaired",)` with the colour-superconducting sector off and raises
    with it on; `branches` must always name one. `name` is
    "<branch>/<pattern>".

    THE CONFINED BRANCH is available by name. Its pressure is exactly zero --
    the dielectric has closed and there are no quarks -- so it is what a
    deconfined branch has to beat, and the crossing is the deconfinement
    onset. It has no density sweep (n_B = 0 identically), so it carries no
    `branch_rows` and no wing.

    COLOUR NEUTRALITY IS CLOSED INSIDE IT, exactly as in `njl_phase`: mu_3 and
    mu_8 are not conserved charges of the mixed system, so
    `eos.ccdm.thermodynamics.thermo_from_mu` solves them within the pattern
    and the engine never learns they exist.

    THE SEED CHOOSES THE ROOT, so there is none and `seed_cacheable=False`:
    a seed picks the chiral branch as well
    as the gap root.

    `branch_rows` is the pure candidate at a mode's own equilibrium, every
    density solved by `eos.ccdm.solver.solve_candidate`, WALKED DOWN the grid
    from its top and stopped at the first density that fails or comes back in
    another pattern's state, as `njl_phase` does. `wing_sweep` is the same
    rows reduced to (n_B, P, eps).

    `frozen_thermo` is absent: CCDM exposes no thermo-at-given-densities
    surface, so the frozen-composition responses raise for a pairing that
    includes it (docs/DEFERRED.md).
    """
    from eos.general.pairing import realised_pattern
    from eos.ccdm.parameters import Parameters as CCDMParameters
    from eos.ccdm.species import SpeciesFlags as CCDMFlags
    from eos.ccdm.thermodynamics import thermo_from_mu
    from eos.ccdm.solver import (
        solve_beta_eq_neutrinoless as _ccdm_beta, solve_candidate,
    )
    from eos.ccdm.table import quark_row
    if par is None:
        par = CCDMParameters.default()
    if flags is None:
        flags = CCDMFlags()
    if branches is None:
        raise ValueError(
            "ccdm_phase: name the ONE chiral branch this phase is, e.g. "
            "branches=('restored',). Every candidate of a parameter set is "
            "`ccdm_branches(par, flags)`, and the stable equation of state "
            "across them is `eos.mixed.branches.branch_table`")
    if patterns is None:
        if flags.csc:
            raise ValueError(
                "ccdm_phase: with SpeciesFlags(csc=True) name the ONE pattern "
                "this phase is, e.g. patterns=('2SC',)")
        patterns = ("unpaired",)
    branches, patterns = tuple(branches), tuple(patterns)
    if len(branches) != 1 or len(patterns) != 1:
        raise ValueError(
            f"ccdm_phase holds ONE (branch, pattern), got {branches} x "
            f"{patterns}: build the candidates with `ccdm_branches` and "
            f"construct the transitions between them with "
            f"`eos.mixed.branches.branch_table`")
    branch, pattern = branches[0], patterns[0]
    name = f"{branch}/{pattern}"

    def _block(st):
        n = st.n_flavour / hc3
        mu_u, mu_d, mu_s = quark_potentials(st.mu_B, st.mu_C, st.mu_S)
        fields = {"branch": st.branch, "pattern": st.pattern,
                  "phi_bar": st.phi_bar, "chi_diel": st.chi,
                  "sigma": st.sigma, "zeta": st.zeta, "omega_0": st.omega_0,
                  "Sigma_R": st.Sigma_R, "Sigma_V": st.Sigma_V,
                  "M_u": st.M_star[0], "M_d": st.M_star[1],
                  "M_s": st.M_star[2],
                  # reported as magnitudes: the sign of each gap is a gauge
                  # (see `eos.ccdm.solver.point_from_state`)
                  "Delta_1": abs(st.Delta[0]), "Delta_2": abs(st.Delta[1]),
                  "Delta_3": abs(st.Delta[2]),
                  "mu_3": st.mu_3, "mu_8": st.mu_8}
        return PhaseThermo(
            T=st.T, mu_B=st.mu_B, mu_C=st.mu_C, mu_S=st.mu_S, fields=fields,
            densities={"u": n[0], "d": n[1], "s": n[2]},
            mu_i={"u": mu_u, "d": mu_d, "s": mu_s},
            mu_eff_i={"u": mu_u - st.Sigma_V, "d": mu_d - st.Sigma_V,
                      "s": mu_s - st.Sigma_V},
            m_eff_i={"u": st.M_star[0], "d": st.M_star[1],
                     "s": st.M_star[2]},
            n_B=st.n_B, n_C=st.n_C, n_S=st.n_S,
            P=st.P, eps=st.eps, s=st.s,
            mu_dot_n=st.mu_dot_n / hc3)

    def thermo(mu, mu_C, mu_S, T, n_B_guess=None, x0=None,
               return_state=False):
        st, ok, _ = thermo_from_mu(par, mu, mu_C, mu_S, T, branch=branch,
                                   pattern=pattern, x0=x0)
        if not ok:
            raise RuntimeError(
                f"eos.ccdm: {name} did not converge at mu_B={mu:g}, "
                f"mu_C={mu_C:g}, mu_S={mu_S:g}, T={T:g} MeV")
        th = _block(st)
        if not return_state:
            return th
        return th, _ccdm_internal_vector(st, par, pattern)

    def cold_start(n_B, T):
        p = _ccdm_beta(par, n_B, T, flags=flags, branches=(branch,),
                       patterns=(pattern,))
        if not p.converged:
            raise RuntimeError(f"eos.ccdm cold start failed at n_B={n_B}")
        return p.mu_B, p.mu_e, p.mu_B

    def branch_rows(spec, n_B_grid, T):
        mode, fractions, leptons = _model_mode(spec)
        if leptons is not None:
            fractions = dict(fractions, leptons=leptons)
        rows, seed = [], None
        for n_B in sorted(np.asarray(n_B_grid, dtype=float), reverse=True):
            try:
                point = solve_candidate(par, mode, float(n_B), float(T),
                                        flags, branch, pattern, x0=seed,
                                        **dict(fractions))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                break
            if not (point.converged
                    and realised_pattern(point.Delta) == pattern):
                break
            row = quark_row(point)
            row.update(branch=name, mu_slot=point.mu_B,
                       mu_nue=point.mu_nu)
            rows.append(row)
            seed = np.array(point.x, dtype=float)
        rows.reverse()
        return rows

    def wing_sweep(spec, n_B_grid, T):
        return [(r["n_B"], r["P"], r["eps"])
                for r in branch_rows(spec, n_B_grid, T)]

    density = branch != "confined"
    return Phase(name=name, thermo=thermo, potential_kind="physical",
                 seed_cacheable=False, cold_start=cold_start,
                 wing_sweep=wing_sweep if density else None,
                 branch_rows=branch_rows if density else None)


def ccdm_branches(par, flags=None, branches=None, patterns=None):
    """Every (chiral branch, pairing pattern) candidate of one CCDM parameter
    set, one `Phase` each -- the product `eos.ccdm.solver.candidates_for`
    enumerates at fixed density, so the density branches only (the confined
    one has no density sweep)."""
    from eos.ccdm.solver import candidates_for
    from eos.ccdm.species import SpeciesFlags as CCDMFlags
    flags = CCDMFlags() if flags is None else flags
    return tuple(ccdm_phase(par, flags, branches=(b,), patterns=(p,))
                 for b, p in candidates_for(flags, branches, patterns))


def _ccdm_internal_vector(st, par, pattern):
    """The internal unknown vector of a solved CCDM state, for a warm start.

    The layout is `eos.ccdm.thermodynamics.internal_unknowns`, rebuilt from
    the state rather than carried out of the solve, so the adapter stays a
    pure function of its arguments -- the mixed residual is finite-differenced,
    and an adapter that remembered its previous trial point would corrupt the
    Jacobian.
    """
    from eos.ccdm.couplings import has_vector
    from eos.ccdm.species import pattern_mask
    mask = pattern_mask(pattern)
    vector = [st.Phi, st.sigma, st.zeta]
    if has_vector(par):
        vector.append(st.Sigma_V)
    vector += [st.Delta[eta] for eta in range(3) if mask[eta]]
    if any(mask):
        vector += [st.mu_3, st.mu_8]
    return np.array(vector, dtype=float)
