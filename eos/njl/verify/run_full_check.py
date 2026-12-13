"""Physics invariants of the NJL model, checked in one place.

These are the statements the implementation has to satisfy whatever parameters
it is given, plus the published numbers the shipped parameter set must
reproduce. They are the fastest way to catch a wrong change, and every check
returns a structured pass/fail with the largest error it saw, so the suite
reports rather than prints.

  1. Base integrals     N = dP/dmu, Rs = -dP/dM, S = dP/dT and the per-mode
                        Euler relation, at five (M, mu, T, cutoff) points
                        spanning T = 0.5-50 MeV, cut and uncut.
  2. Surface term       P_log - P_k4 against its closed form. It is 0.1% of P
                        at (100, 500, 20) MeV and 39.9% at (140, 700, 50), so
                        a model that used the k^4/E form when cut would be
                        wrong by tens of percent at finite T and right at
                        T = 0, which is the way that error hides.
  3. RKH vacuum         M_u = 367.648, M_s = 549.479, (-phi_u)^(1/3) = 241.946,
                        (-phi_s)^(1/3) = 257.688, f_pi = 92.391 MeV, all
                        against the published fit with no fitting here; and
                        Omega_vac = eps_vac exactly, which is what makes the
                        vacuum constant cancel out of Euler.
  4. Bag constant       B_eff = (228.93 MeV)^4 = 357.49 MeV/fm^3, the derived
                        vacuum pressure difference across chiral restoration.
  5. Field energy       2 G_S sum phi^2 = sum (M - m)^2/(8 G_S) at K = 0,
                        exactly -- AND its failure by 34% with the determinant
                        term on, because a suite that only checked the K = 0
                        case would pass for an implementation that had dropped
                        the determinant.
  6. Euler              eps + P = T s + sum_j mu_j n_j at every solved point,
                        in every mode, paired and unpaired. Three assembly
                        bugs were caught by this during development, each of
                        which produced a plausible-looking equation of state.
  7. Free energy        f = eps - T s and f = -P + sum_j mu_j n_j.
  8. n = -dOmega/dmu    n_B against a finite difference of P along the neutral
                        solution. This is the check that distinguishes a
                        thermodynamically consistent gap equation from one
                        whose scalar densities are merely plausible: the
                        paired scalar density enters the mass equation, and
                        with its sign flipped this identity fails by 2.6e-4
                        where it otherwise holds to the finite-difference
                        floor.
  9. Solved anchor      the unpaired and 2SC neutral points at mu_B = 1500 MeV,
                        T = 0, eta_D = 0.75 (section 6 of the specification).
 10. Colour neutrality  n_3 and n_8 vanish identically in an unpaired phase at
                        mu_3 = mu_8 = 0, and are driven to zero by the two
                        colour potentials in a paired one.
 11. Pairing limit      the csc sector switches itself off: at Delta = 0 every
                        pairing correction is exactly zero and the paired code
                        path reproduces the unpaired state to the last bit.
 12. Paired entropy     the entropy of a gapped phase is exponentially
                        suppressed, s_paired/s_unpaired ~ 2e-4 at T = 5 MeV.
                        A merger simulation that used the unpaired entropy in
                        a gapped phase would not be approximately wrong.
 13. Pattern labels     a pattern-restricted solve reports the state it
                        REACHED and not the one it was asked for. A free gap
                        may come out zero, so 'CFL' can converge on 2SC, and
                        a warm-started sweep can carry that root across a
                        whole density range with every point mislabelled.
 14. Mode closures      each mode's own conditions hold at its solution.
 14. Charge basis       n_B, n_C and n_S agree with `eos.general.basis` -- no
                        local copy of the map.
 15. Residual gate      every state solved here is inside the tolerance the
                        model claims to accept at.
 16. Saturation         the sharp cutoff freezes n_B at Lambda^3/pi^2 =
                        2.881 fm^-3. That ceiling is the regularization's, not
                        the solver's, and it is why the conformal asymptotics
                        of section 9 cannot be exhibited at lambda = 1 at all.
 17. Sound speed        0 <= c_s^2 <= 1 along a cold beta-equilibrium
                        sequence, rising towards 1/3 from above. Both off by
                        default (a density sweep with re-solved derivatives);
                        `--sound` switches them on.
 18. Fixed potentials   the analytic Jacobian of the fixed-potential
                        restriction against a central difference of the
                        REFERENCE rows; the fast backend against the reference
                        one at fixed potentials; the winner of `point_from_mu`
                        is the valid candidate of largest P and every
                        candidate satisfies Euler; the Hessian of P is
                        symmetric (Maxwell).
 19. Octet vector       with eta_V8 on: Euler in every mode, n_B = dP/dmu_B
                        and n_C = dP/dmu_C at fixed potentials, the octet
                        self-energies equal to 2 G_V8 (rho_3, rho_8) at the
                        root, gapped CFL at fixed n_B identical to the
                        singlet-only model (its octet densities vanish), and
                        the singlet eta_V still an exact shift at fixed n_B.
 20. CFL plateau        gapped CFL is an insulator for the rotated charge:
                        a T = 0 root carried along it (`plateau_seed`) is the
                        root at the new mu_C, with the same P and n_C = 0.
                        The warm CFL solves in the band are seeded this way.

The colour-pairing machinery itself -- gap-matrix multiplicities, the BdG
structure identities, the 2SC closed form, the BCS logarithm, the gap-kernel
sign structure and the Clogston limit -- belongs to `eos.general.pairing`,
which is shared with the colour-dielectric model, and is checked in
`test/general/test_pairing.py` where every other `eos.general` module is
checked.

Run as `python -m eos.njl.verify.run_full_check`.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from eos.general.basis import quark_charges
from eos.general.pairing import colour_densities, pair_block
from eos.general.physics_constants import hc3
from eos.general.solve import RESIDUAL_TOL
from eos.njl import (
    zero_pressure_point, Parameters, SpeciesFlags, bag_constant, eos_point,
    eos_response, eos_table, kinetic_thermo, solve, solve_beta_eq_neutrinoless,
    solve_beta_eq_neutrino_trapped, solve_fixed_yc, solve_fixed_yc_ys,
    singlet_vector_terms, state_at, surface_term, vacuum_solution,
)
from eos.njl.solver import (_state, default_guess, mode_spec, residual,
                            solve_pattern, stable_in_gaps_at_n, unknown_slots)
from eos.njl.species import realised_pattern
from eos.njl.api import TIE_RTOL, point_from_mu
from eos.njl.thermodynamics import (NUMBA_OK, internal_rows, internal_scales,
                                    internal_solve, internal_unknowns,
                                    plateau_seed, stable_in_gaps, state_from,
                                    thermo_from_mu, unpack)

try:
    from eos.njl.backends.jacobian import internal_jacobian, residual_jacobian
except ImportError:                       # pragma: no cover - backends/ removed
    internal_jacobian = residual_jacobian = None

#: The published vacuum outputs of the RKH fit (Rehberg, Klevansky, Huefner,
#: Phys. Rev. C 53, 410 (1996)), as reproduced in section 4 of
#: docs/njl_csc_implementation.md.
RKH_VACUUM = {"M_u": 367.648, "M_s": 549.479, "phi_u_cbrt": 241.946,
              "phi_s_cbrt": 257.688, "f_pi": 92.391}

#: B_eff^(1/4) [MeV] -- a derived quantity here, not an input.
B_EFF_QUARTER = 228.93

#: The solved neutral points at mu_B = 1500 MeV, T = 0, eta_D = 0.75, no
#: vector coupling (section 6 of the specification). M_u and M_d of the 2SC
#: row are NOT gated: see `check_anchor`.
ANCHOR_UNPAIRED = {"M_u": 9.84, "M_d": 8.55, "M_s": 265.59, "mu_C": -34.20,
                   "n_B": 1.4319, "P": 302.12}
ANCHOR_2SC = {"M_s": 243.13, "mu_C": -62.27, "mu_8": -2.46, "Delta_3": 95.50,
              "n_B": 1.4887, "P": 324.75}


@dataclass
class CheckResult:
    name: str
    passed: bool
    max_error: float
    detail: str = ""


@dataclass
class FullCheckReport:
    results: list = field(default_factory=list)

    @property
    def all_passed(self):
        return all(r.passed for r in self.results)

    def __str__(self):
        lines = [f"NJL run_full_check: "
                 f"{'PASS' if self.all_passed else 'FAIL'}"]
        for r in self.results:
            tag = "ok " if r.passed else "FAIL"
            lines.append(f"  [{tag}] {r.name:22s} max_err={r.max_error:.2e}"
                         f"  {r.detail}")
        return "\n".join(lines)


def _states(par, include_csc=True):
    """One converged point per mode, cold and hot, unpaired and (optionally)
    with the pairing sector on."""
    plain = SpeciesFlags(csc=False)
    out = []
    for T in (0.0, 25.0):
        out.append(("beta", plain, T,
                    solve_beta_eq_neutrinoless(par, 1.0, T, plain)))
        out.append(("yc_lep", plain, T,
                    solve_fixed_yc(par, 1.0, 0.1, T, plain, leptons=True)))
        out.append(("yc_nolep", plain, T,
                    solve_fixed_yc(par, 1.0, 0.1, T, plain, leptons=False)))
    out.append(("trapped", plain, 25.0,
                solve_beta_eq_neutrino_trapped(par, 1.0, 0.2, 25.0, plain)))
    out.append(("yc_ys", plain, 25.0,
                solve_fixed_yc_ys(par, 1.0, 0.0, 0.3, 25.0, plain,
                                  leptons=True)))
    if include_csc:
        paired = SpeciesFlags(csc=True)
        out.append(("beta_2SC", paired, 0.0,
                    solve(par, "beta_eq_neutrinoless", 1.4887, 0.0, paired,
                          patterns=("2SC",))))
        out.append(("beta_2SC_hot", paired, 20.0,
                    solve(par, "beta_eq_neutrinoless", 1.4, 20.0, paired,
                          patterns=("2SC",))))
    return out


# =============================================================================
# 1-2. THE BASE INTEGRALS
# =============================================================================
_INTEGRAL_CASES = ((100.0, 500.0, 20.0, 602.3), (40.0, 590.0, 30.0, 602.3),
                   (140.0, 700.0, 5.0, 602.3), (140.0, 700.0, 50.0, 602.3),
                   (300.0, 400.0, 10.0, 1.0e6))


def check_base_integrals(tol=1.0e-6):
    """N = dP/dmu, Rs = -dP/dM, S = dP/dT, and eps = -P + mu N + T S.

    Two pieces of care, both about the TEST rather than the physics.

    Every point of the stencil is evaluated on the SAME quadrature rule, built
    once at the centre. Rebuilding it per point would move the panel
    breakpoints with the variable being differentiated, and a difference of
    two 1e9 pressures divided by 2e-3 amplifies that motion into the fourth
    digit -- a test of the panel layout, not of the identity.

    And each row is judged as |fd - analytic| <= tol |analytic| + noise, with
    noise the round-off floor of a central difference, 4 eps |P| / (2h). In a
    cold nearly-degenerate gas the entropy is genuinely ten orders of
    magnitude below the pressure -- s = 0.275 against P = 1.66e9 at
    (140, 700, 5) MeV -- so the finite difference cannot resolve it to better
    than a part in 1e4 however good the integrand is. Judging that row against
    s alone would report a failure of double precision as a failure of the
    model.
    """
    from eos.general.pairing import panel_nodes
    import math

    machine = 4.0 * np.finfo(float).eps
    worst, where = 0.0, ""
    h = 1.0e-3
    for m, mu, T, cut in _INTEGRAL_CASES:
        k_F = math.sqrt(mu ** 2 - m ** 2) if abs(mu) > abs(m) else 0.0
        rule = panel_nodes([k_F] if k_F > 0.0 else [], T, cut)

        def at(mu_, m_, T_):
            return kinetic_thermo(mu_, m_, T_, cut, quadrature=rule)

        r = at(mu, m, T)
        noise = machine * abs(r.P) / (2.0 * h)
        rows = [("N", (at(mu + h, m, T).P - at(mu - h, m, T).P) / (2.0 * h),
                 r.n),
                ("Rs", -(at(mu, m + h, T).P - at(mu, m - h, T).P) / (2.0 * h),
                 r.rho_s),
                ("S", (at(mu, m, T + h).P - at(mu, m, T - h).P) / (2.0 * h),
                 r.s),
                ("Euler", r.eps, -r.P + mu * r.n + T * r.s)]
        for name, got, analytic in rows:
            floor = 0.0 if name == "Euler" else noise
            error = max(abs(got - analytic) - floor, 0.0) / abs(analytic)
            if error > worst:
                worst, where = error, f"{name} at (M,mu,T)=({m},{mu},{T})"
    return CheckResult("base integrals", worst < tol, worst, where)


def check_surface_term(tol=1.0e-8):
    """P_log - P_k4 against its closed form, and that it is NOT small."""
    worst, biggest = 0.0, 0.0
    for m, mu, T, cut in _INTEGRAL_CASES[:4]:
        r = kinetic_thermo(mu, m, T, cut)
        difference = r.P - r.P_k4
        worst = max(worst, abs(surface_term(mu, m, T, cut) / difference - 1.0))
        biggest = max(biggest, difference / r.P)
    return CheckResult("surface term", worst < tol and biggest > 0.3, worst,
                       f"largest share of P: {biggest:.3f}")


# =============================================================================
# 3-5. THE VACUUM
# =============================================================================
def check_vacuum(par, tol=2.0e-5):
    """The RKH vacuum, and Omega_vac = eps_vac exactly."""
    vac = vacuum_solution(par)
    got = {"M_u": vac.M[0], "M_s": vac.M[2],
           "phi_u_cbrt": (-vac.phi[0]) ** (1.0 / 3.0),
           "phi_s_cbrt": (-vac.phi[2]) ** (1.0 / 3.0), "f_pi": vac.f_pi}
    worst, where = 0.0, ""
    for name, published in RKH_VACUUM.items():
        error = abs(got[name] / published - 1.0)
        if error > worst:
            worst, where = error, name
    identity = abs(vac.Omega - vac.eps)
    return CheckResult("RKH vacuum", worst < tol and identity == 0.0, worst,
                       f"worst {where}; Omega_vac - eps_vac = {identity:g}")


def check_bag_constant(par, tol=1.0e-4):
    """B_eff^(1/4) = 228.93 MeV, the derived vacuum pressure difference."""
    quarter = bag_constant(par) ** 0.25
    error = abs(quarter / B_EFF_QUARTER - 1.0)
    return CheckResult("bag constant", error < tol, error,
                       f"B_eff^(1/4) = {quarter:.2f} MeV "
                       f"= {bag_constant(par) / hc3:.2f} MeV/fm^3")


def check_field_energy_identity(par, tol=1.0e-12, expected_ratio=0.6616,
                                ratio_tol=1.0e-3):
    """2 G_S sum phi^2 = sum (M - m)^2/(8 G_S) at K = 0, and its 34% failure
    with the determinant term on.

    Both halves matter. The identity is a clean unit test of the scalar
    sector, but ONLY at K = 0; quoted as a check on the full model it would
    pass for an implementation that had silently dropped the determinant.
    """
    def ratio(parameters):
        vac = vacuum_solution(parameters)
        m = np.array(parameters.current_masses)
        left = 2.0 * parameters.G_S * float(np.sum(vac.phi ** 2))
        right = float(np.sum((vac.M - m) ** 2)) / (8.0 * parameters.G_S)
        return left / right

    from dataclasses import replace
    at_zero_K = abs(ratio(replace(par, K_Lambda5=0.0)) - 1.0)
    with_K = ratio(par)
    passed = at_zero_K < tol and abs(with_K - expected_ratio) < ratio_tol
    return CheckResult("field-energy identity", passed, at_zero_K,
                       f"ratio with K on = {with_K:.4f} (expected "
                       f"{expected_ratio}, i.e. a 34% failure)")


# =============================================================================
# 6-8. THERMODYNAMIC CONSISTENCY
# =============================================================================
def check_euler(par, states, tol=1.0e-8):
    """eps + P = T s + sum_j mu_j n_j, on the matter block of every state."""
    worst, where = 0.0, ""
    for label, _flags, _T, point in states:
        error = abs(point._state.euler_residual())
        if error > worst:
            worst, where = error, label
    return CheckResult("Euler", worst < tol, worst, f"worst in {where}")


def check_free_energy(par, states, tol=1.0e-8):
    """f = eps - T s, and f = -P + sum_j mu_j n_j, on the matter block."""
    worst, where = 0.0, ""
    for label, _flags, _T, point in states:
        st = point._state
        f_direct = st.eps_nat - st.T * st.s_nat
        f_legendre = -st.P_nat + st.mu_dot_n
        scale = max(abs(f_direct), 1.0)
        error = abs(f_direct - f_legendre) / scale
        if error > worst:
            worst, where = error, label
    return CheckResult("free energy", worst < tol, worst, f"worst in {where}")


def check_density_derivative(par, tol=1.0e-5):
    """n_B = dP/dmu_B along the neutral solution, unpaired and paired.

    The identity that decides whether the gap equation is stationarity or
    merely plausible. A central difference in n_B is what makes it a test of
    the SOLUTION rather than of the assembly.
    """
    worst, where = 0.0, ""
    for flags, n_B, patterns in ((SpeciesFlags(csc=False), 1.0, None),
                                 (SpeciesFlags(csc=True), 1.4887, ("2SC",))):
        dn = 1.0e-2 * n_B
        points = [solve(par, "beta_eq_neutrinoless", n, 0.0, flags,
                        patterns=patterns)
                  for n in (n_B - dn, n_B, n_B + dn)]
        if not all(p.converged for p in points):
            return CheckResult("n = dP/dmu_B", False, float("inf"),
                               "a stencil point did not converge")
        slope = ((points[2].P - points[0].P)
                 / (points[2].mu_B - points[0].mu_B))
        error = abs(slope / points[1].n_B - 1.0)
        if error > worst:
            worst, where = error, ("paired" if patterns else "unpaired")
    return CheckResult("n = dP/dmu_B", worst < tol, worst, f"worst {where}")


# =============================================================================
# 9. THE SOLVED ANCHOR
# =============================================================================
def check_anchor(par, tol=1.0e-3):
    """The neutral points at mu_B = 1500 MeV, T = 0, eta_D = 0.75.

    M_u and M_d of the 2SC row are deliberately NOT gated. The specification
    reports (11.96, 7.65) there and this implementation gives (9.73, 8.90);
    the difference is the SIGN of the hole amplitudes in the paired scalar
    density, and the identity n_B = dP/dmu_B decides it -- it holds to the
    finite-difference floor with the sign used here and fails by 2.6e-4 with
    the other. The published NJL module of Hofmann, Gholami, Pelicer & Yang
    (Zenodo 10.5281/zenodo.18249033), built and run at this point in its
    conventional-cutoff mode, gives (9.7004, 8.9190) -- an independent third
    calculation agreeing with the sign used here rather than with the
    specification. Everything the two agree on is gated: M_s, Delta_3, mu_8, mu_C,
    n_B and P. Near chiral restoration M - m is the small difference of two
    large numbers, which is why a percent-level change in one scalar density
    moves the light masses by twenty percent and moves nothing else at all.
    See docs/DEFERRED.md.
    """
    worst, where = 0.0, ""

    def compare(got, reference, label):
        nonlocal worst, where
        for name, published in reference.items():
            error = abs(got[name] - published) / max(abs(published), 1.0)
            if error > worst:
                worst, where = error, f"{label}.{name}"

    # SHARP-CUTOFF golden values (CLAUDE.md section 12), so they are checked
    # at lambda = 1 whatever the caller's scheme is. The counterterm vanishes
    # identically there, so this is the same arithmetic that produced them.
    # It is not a gap in the RG-consistent coverage: `check_rg_consistency`
    # below is the check that has no published number to compare against and
    # so tests the scheme against itself.
    par = replace(par, lambda_UV=1.0)

    plain = SpeciesFlags(csc=False)
    p = solve(par, "beta_eq_neutrinoless", ANCHOR_UNPAIRED["n_B"], 0.0, plain)
    compare({"M_u": p.M[0], "M_d": p.M[1], "M_s": p.M[2], "mu_C": p.mu_C,
             "n_B": p.n_B, "P": p.P}, ANCHOR_UNPAIRED, "unpaired")

    paired = SpeciesFlags(csc=True)
    q = solve(par, "beta_eq_neutrinoless", ANCHOR_2SC["n_B"], 0.0, paired,
              patterns=("2SC",))
    compare({"M_s": q.M[2], "mu_C": q.mu_C, "mu_8": q.mu_8,
             "Delta_3": q.Delta[2], "n_B": q.n_B, "P": q.P},
            ANCHOR_2SC, "2SC")
    return CheckResult("solved anchor", worst < tol, worst,
                       f"worst {where}; 2SC M_u = {q.M[0]:.2f}, "
                       f"M_d = {q.M[1]:.2f} (ungated, see docstring)")


# =============================================================================
# 10-12. THE PAIRING SECTOR
# =============================================================================
def check_colour_neutrality(par, tol=1.0e-10):
    """n_3 = n_8 = 0: identically in an unpaired phase, by solve in a paired one.

    The unpaired half is what justifies pinning mu_8 rather than solving for
    it: with no gap, n_3 responds only to mu_3 and n_8 only to mu_8, and both
    vanish exactly at zero. Letting a root finder hunt for mu_8 in an unpaired
    region is a documented way to lose an afternoon.
    """
    vac = vacuum_solution(par)
    st = state_at(par, vac.M, (0.0, 0.0, 0.0), 0.0, 1400.0, -40.0, 0.0,
                  0.0, 0.0, 0.0, vac=vac)
    scale = max(abs(st.n_q), 1.0)
    unpaired = max(abs(st.n_3), abs(st.n_8)) / scale

    paired = solve(par, "beta_eq_neutrinoless", 1.4887, 0.0,
                   SpeciesFlags(csc=True), patterns=("2SC",))
    solved = max(abs(paired._state.n_3), abs(paired._state.n_8)) / max(
        abs(paired._state.n_q), 1.0)
    worst = max(unpaired, solved)
    return CheckResult("colour neutrality", worst < tol, worst,
                       f"unpaired {unpaired:.1e}, solved {solved:.1e}")


def check_pairing_off_limit(par, tol=0.0):
    """At Delta = 0 the pairing sector is EXACTLY absent, not merely small.

    Every entry of the block is identically zero, so the unpaired phase is a
    clean limit of the same code and a paired solve reduces to the unpaired
    one bit for bit rather than to quadrature accuracy.
    """
    vac = vacuum_solution(par)
    mu_star = np.full(9, 450.0)
    block = pair_block(vac.M, mu_star, (0.0, 0.0, 0.0), 20.0, par.Lambda)
    worst = max(abs(block.delta_omega), abs(block.delta_s),
                float(np.max(np.abs(block.delta_n))),
                float(np.max(np.abs(block.delta_rho_s))),
                float(np.max(np.abs(block.gap_kernel))))
    return CheckResult("pairing off limit", worst <= tol, worst,
                       "delta_omega, delta_n, delta_rho_s, delta_s and the "
                       "kernels all exactly zero")


def check_paired_entropy(par, T=5.0, ratio_max=1.0e-3):
    """The entropy of a FULLY gapped phase is exponentially suppressed.

    At M* = 60, mu* = 450, Delta = 60 MeV in CFL -- where all nine modes are
    gapped -- the ratio of paired to unpaired entropy is 2.0e-4 at T = 5 MeV,
    3.3e-2 at 10, 3.0e-1 at 20 and 7.6e-1 at 50: four orders of magnitude at
    the coldest. A merger equation of state that used the unpaired entropy in
    a gapped phase would not be approximately wrong, it would be qualitatively
    wrong.

    CFL rather than 2SC deliberately. In 2SC only four of the nine modes pair,
    so five carry their full entropy and the ratio saturates near 1/2 -- which
    would say nothing about the suppression.
    """
    M = np.full(3, 60.0)
    mu_star = np.full(9, 450.0)
    unpaired = sum(kinetic_thermo(mu_star[j], M[0], T, par.Lambda).s
                   for j in range(9))
    block = pair_block(M, mu_star, (60.0, 60.0, 60.0), T, par.Lambda)
    ratio = (unpaired + block.delta_s) / unpaired
    return CheckResult("paired entropy", 0.0 < ratio < ratio_max, ratio,
                       f"s_paired/s_unpaired = {ratio:.2e} at T = {T} MeV "
                       f"(CFL, all nine modes gapped)")


# =============================================================================
# 13-15. THE MODES
# =============================================================================
def check_mode_closures(par, states, tol=1.0e-8):
    """Each mode's own conditions hold at its solution."""
    worst, where = 0.0, ""

    def note(error, label):
        nonlocal worst, where
        if error > worst:
            worst, where = error, label

    for label, flags, T, point in states:
        n_B = point.n_B
        if label.startswith("beta"):
            note(abs(point.mu_C + point.mu_e - point.mu_nu) / 1.0e3,
                 f"{label}: mu_C + mu_e = mu_nue")
            note(abs(point.Y_C * n_B - (point.n_e + point.n_mu)) / n_B,
                 f"{label}: neutrality")
            note(abs(point.mu_S) / 1.0e3, f"{label}: mu_S = 0")
        if label == "trapped":
            note(abs((point.n_e + point.n_nu) / n_B - 0.2),
                 "trapped: Y_Le")
        if label.startswith("yc"):
            target = 0.0 if label == "yc_ys" else 0.1
            note(abs(point.Y_C - target), f"{label}: Y_C")
        if label == "yc_ys":
            note(abs(point.Y_S - 0.3), "yc_ys: Y_S")
    return CheckResult("mode closures", worst < tol, worst, f"worst {where}")


def check_charge_basis(par, states, tol=1.0e-10):
    """n_B, n_C and n_S agree with `eos.general.basis` and with the colour sums."""
    worst, where = 0.0, ""
    for label, _flags, _T, point in states:
        n_B, n_C, n_S = quark_charges(point.n_u, point.n_d, point.n_s)
        scale = max(abs(point.n_B), 1.0e-6)
        for got, mine, name in ((n_B, point.n_B, "n_B"),
                                (n_C, point.Y_C * point.n_B, "n_C"),
                                (n_S, point.Y_S * point.n_B, "n_S")):
            error = abs(got - mine) / scale
            if error > worst:
                worst, where = error, f"{label}.{name}"
        n_3, n_8 = colour_densities(point._state.n_modes)
        for got, mine, name in ((n_3, point._state.n_3, "n_3"),
                                (n_8, point._state.n_8, "n_8")):
            error = abs(got - mine) / max(abs(point._state.n_q), 1.0)
            if error > worst:
                worst, where = error, f"{label}.{name}"
    return CheckResult("charge basis", worst < tol, worst, f"worst {where}")


def check_residual_gate(par, states):
    """Every state solved here is inside the tolerance the model accepts at."""
    worst, where = 0.0, ""
    for label, _flags, _T, point in states:
        if not point.converged or point.error > RESIDUAL_TOL:
            if point.error > worst:
                worst, where = point.error, label
    return CheckResult("residual gate", worst == 0.0, worst,
                       f"worst {where}" if where else "all inside the gate")


# =============================================================================
# 16. THE CONFORMAL LIMIT
# =============================================================================
def check_saturation_density(par, tol=1.0e-3):
    """The density ceiling is the MEDIUM cutoff, and RG consistency lifts it.

    With every integral cut at the same Lambda the nine modes can hold no more
    than n_q = 3 Lambda^3/pi^2, so n_B freezes at 2.881 fm^-3 for the RKH
    cutoff. That is not a solver failure but the regularization's own ceiling,
    and under sharp-cutoff regularization it is the reason the conformal
    asymptotics of section 9 cannot be exhibited at all: c_s^2 -> 1/3 is a
    statement about n_B -> infinity and there were no densities above 2.881
    fm^-3 to approach it through.

    RG-consistently the medium runs to Lambda_UV and the ceiling goes with it
    -- 2881 fm^-3 at lambda = 10, which is no ceiling at all. So the check has
    two halves: the ceiling is always Lambda_medium^3/pi^2 and no solved point
    passes it, AND at lambda > 1 the sweep must actually reach past the old
    sharp-cutoff ceiling, since being able to is the whole point of the scheme.
    """
    ceiling = par.Lambda_medium ** 3 / np.pi ** 2 / hc3
    cutoff_ceiling = par.Lambda ** 3 / np.pi ** 2 / hc3
    flags = SpeciesFlags(csc=False)
    # Warm-started: a COLD guess stops converging around 2.1 fm^-3, because it
    # comes from the massless relation, which knows nothing about a cutoff and
    # so cannot see mu_B running away as the ceiling is approached.
    table = eos_table(par, "beta_eq_neutrinoless", flags,
                      axes={"nB": np.linspace(1.5, 2.95, 12), "T": [0.0]})
    solved = [point.n_B for point in table.points[0]]
    highest = max(solved) if solved else 0.0
    passed = bool(solved) and highest < ceiling
    if par.lambda_UV > 1.0:
        passed = passed and highest > cutoff_ceiling
    return CheckResult("saturation density", passed,
                       abs(cutoff_ceiling / 2.881 - 1.0),
                       f"ceiling Lambda_medium^3/pi^2 = {ceiling:.3f} fm^-3 "
                       f"(sharp cutoff would cap at {cutoff_ceiling:.3f}); "
                       f"highest solved {highest:.3f}")


def check_rg_consistency(par, tol=5.0e-3):
    """Lambda d(Gamma)/d(Lambda) -> 0: the scheme's own acceptance test.

    RG consistency is DEFINED as the answer not depending on the scale the
    theory is initialized at, so a counterterm does not have to be recognised
    as correct by inspection -- a wrong one leaves the result moving when
    Lambda_UV moves. Doubling lambda from 10 to 20 must leave Omega and the
    gaps where they are; what remains is the O(1/p^3) tail the asymptotic
    expansion of the divergence drops, measured at 1.4e-3 (2SC) and 1.9e-3
    (CFL) at eta_D = 1, mu_B = 1400 MeV.

    Trivially satisfied at lambda = 1 in the sense that there is nothing to be
    consistent about -- the medium is cut with the vacuum and the counterterm
    is identically zero -- so the check reports that rather than pretending to
    have tested a scheme that is not in use.
    """
    if par.lambda_UV == 1.0:
        return CheckResult("RG consistency", True, 0.0,
                           "sharp cutoff (lambda = 1): no medium scale to be "
                           "independent of")
    strong = replace(par, eta_D=1.0)
    worst, where = 0.0, ""
    for pattern in ("2SC", "CFL"):
        ten, ok10, _ = thermo_from_mu(replace(strong, lambda_UV=10.0), 1400.0,
                                      pattern=pattern)
        twenty, ok20, _ = thermo_from_mu(replace(strong, lambda_UV=20.0),
                                         1400.0, pattern=pattern)
        if not (ok10 and ok20):
            return CheckResult("RG consistency", False, 1.0,
                               f"{pattern} did not converge")
        for name, a, b in (("Omega", ten.Omega, twenty.Omega),
                           ("Delta", float(np.max(np.abs(ten.Delta))),
                            float(np.max(np.abs(twenty.Delta))))):
            err = abs(a - b) / max(abs(a), 1.0)
            if err > worst:
                worst, where = err, f"{pattern}.{name}"
    return CheckResult("RG consistency", worst < tol, worst,
                       f"worst {where} between lambda = 10 and 20")


def check_sound_speed(par, tol=0.05):
    """c_s^2 is causal and rising along a cold beta-equilibrium sequence.

    Only causality and monotonicity are asserted, and that is all this
    regularization can support. The conformal limit is NOT testable at
    lambda = 1: the ceiling of `check_saturation_density` sits at 2.881 fm^-3,
    and c_s^2 -> 1/3 is a statement about densities the sharp cutoff cannot
    supply. In the window it can, c_s^2 is still climbing towards 1/3 from
    BELOW -- 0.236 at n_B = 1.5 and 0.284 at 2.0 fm^-3 -- because the strange
    quark is still massive there. The specification's "from above", with the
    pairing correction +2 Delta^2/9 mu^2, is the asymptotic statement, and
    reaching it needs lambda > 1 (docs/DEFERRED.md).

    What this check would catch is the failure that matters: a constant G_V
    sends c_s^2 towards 1 rather than 1/3, which is the whole reason
    `eos.njl.couplings` carries the density-dependent forms.
    """
    flags = SpeciesFlags(csc=False)
    densities = (1.5, 2.0)
    values = [eos_response(par, "beta_eq_neutrinoless", flags, n_B=n,
                           T=0.0)["cs2_isothermal"] for n in densities]
    bad = [n for n, v in zip(densities, values) if not np.isfinite(v)]
    if bad:
        # A density the response cannot reach returns nan (CLAUDE.md section
        # 6), and every comparison below is False against one -- which fails
        # the check for the wrong reason and reports the nan instead of the
        # density. Fail it here, with the address.
        return CheckResult(
            "sound speed", False, float("inf"),
            f"c_s^2 is not finite at n_B = "
            f"{', '.join(f'{n:.1f}' for n in bad)} fm^-3: the response did "
            f"not converge there, so this sequence was not evaluated")
    passed = all(0.0 <= v <= 1.0 for v in values) and values[1] > values[0]
    return CheckResult("sound speed", passed, max(values),
                       f"c_s^2 = {values[0]:.4f}, {values[-1]:.4f} "
                       f"at n_B = 1.5, 2.0 fm^-3, rising towards 1/3")


def _check_zero_pressure(par):
    """E/A = mu_B + Y_S mu_S at the self-bound surface, both flavour contents.

    THE IDENTITY IS THE INVARIANT; THE ENERGIES ARE REPORTED. At T = 0 the
    Euler relation read at P = 0 gives eps/n_B as the Gibbs energy per baryon
    exactly, so a located root that misses `mu_B + Y_S mu_S` is a root of
    something other than P -- the one failure a locator driven by a callable
    can have that nothing else would catch.

    WHERE EACH ENERGY SITS AGAINST IRON IS NOT ASSERTED. Three-flavour E/A
    below the 930.4 MeV of iron means absolutely stable strange quark matter,
    and two-flavour E/A above it means ordinary nuclei are safe, but both are
    properties of the PARAMETER SET: a legitimately excluded point is a normal
    draw for a sampler, and a suite that failed on one would be asserting the
    Bodmer-Witten hypothesis rather than checking an implementation. The
    numbers go in the detail line instead.

    BOTH ARMS ARE UNPAIRED, AND THAT LEAVES THE Y_S mu_S TERM UNTESTED HERE.
    On a beta-equilibrium mode strangeness self-equilibrates and mu_S = 0, so
    the identity collapses to E/A = mu_B on both arms and the second term is
    never exercised. The phase where it is nonzero is a paired one -- a
    colour-flavour locked surface pairs the three flavours at equal densities
    and unequal masses -- and a paired arm was written for this check and then
    withdrawn: `eos.general.zero_pressure`'s Brent refinement does not
    terminate on the paired branch, because the pattern enumeration switches
    between 2SC and CFL with density and the max-P envelope it refines is
    therefore discontinuous. docs/DEFERRED.md carries the measurement. The
    shared term itself is not unguarded: `locate_zero_pressure` lives in
    `general/` and `eos.alphabag`'s suite exercises it on a CFL surface with
    mu_S = 40.68 MeV. What is untested is this model's own `point_at` closure
    in a paired state, which is the narrower claim.

    A set with no self-bound surface, and a flavour content this phase
    refuses, are reported the same way and fail nothing.
    """
    # (label, SpeciesFlags kwargs, n_lo, n_hi, n_scan)
    arms = [("three", {}, 0.25, 0.60, 15),
            ("two", {"two_flavour": True}, 0.25, 0.60, 15)]
    worst, detail = 0.0, []
    for label, kwargs, n_lo, n_hi, n_scan in arms:
        try:
            flags = SpeciesFlags(**kwargs)
        except NotImplementedError:
            detail.append(f"{label}: no such arm in this phase")
            continue
        surface = zero_pressure_point(par, flags, n_lo=n_lo, n_hi=n_hi,
                                      n_scan=n_scan)
        if not surface.ok:
            detail.append(f"{label}: {surface.message}")
            continue
        worst = max(worst, surface.identity_error)
        detail.append(
            f"{label}: E/A={surface.E_per_A:.2f} MeV at "
            f"n_B={surface.n_B:.4f} fm^-3, Y_S={surface.Y_S:.4f}, "
            f"{'below' if surface.below_iron else 'above'} iron")
    return CheckResult("zero-pressure surface", worst < 1e-12, worst,
                       "; ".join(detail))


def check_backend_parity(par):
    """backend='fast' against backend='reference', state by state.

    CLAUDE.md section 9: the jitted flavour is validated against the reference,
    which is what correctness is judged against. `backends/kernel_numba` writes
    out the same quadrature `eos.general.fermi_integrals.kinetic_thermo`
    performs, so the two must agree to round-off -- they sum the nine modes in
    different orders and so are not bit-identical, which is exactly why this
    check states a tolerance instead of an equality.

    Skipped, not failed, where `backends/` or numba is absent: section 5 makes
    the directory deletable, and a check that fails on its absence would make
    it mandatory.
    """
    if not NUMBA_OK:
        return CheckResult("backend parity", True, 0.0,
                           "skipped: backends/ or numba absent, and section 5 "
                           "makes both optional")
    vac = vacuum_solution(par)
    worst, where = 0.0, ""
    # THE GAPS ARE SWEPT TOO, and not only for coverage: 'fast' selects the
    # blocked BdG of `eos.general.pairing` as well as the jitted medium
    # integrals, and with Delta = 0 the pairing block short-circuits and that
    # half of the backend is never reached. The four patterns below are the
    # enumerated ones -- unpaired, 2SC, an asymmetric state, CFL.
    gaps = (np.zeros(3), np.array([0.0, 0.0, 80.0]),
            np.array([30.0, 55.0, 80.0]), np.array([70.0, 70.0, 70.0]))
    for T in (0.0, 5.0, 20.0, 50.0):
        for mu_B in (900.0, 1100.0, 1400.0, 1800.0):
            for mu_C in (-150.0, -40.0, 0.0):
                for M, Delta in zip(((350.0, 350.0, 540.0), (60.0, 55.0, 400.0),
                                     (9.0, 9.0, 250.0), (9.0, 9.0, 250.0)),
                                    gaps):
                    kw = dict(par=par, M=np.array(M), Delta=Delta,
                              Sigma_V=0.0, mu_B=mu_B, mu_C=mu_C, mu_S=0.0,
                              mu_3=0.0, mu_8=-20.0, T=T, vac=vac)
                    ref = state_at(**kw, backend="reference")
                    fast = state_at(**kw, backend="fast")
                    # Everything is judged against eps, the largest quantity a
                    # state carries: a relative error on a strangeness density
                    # that is 1e-12 of the state is a cancellation, not a
                    # disagreement between the two flavours.
                    scale = max(abs(ref.eps_nat), 1.0)
                    for key in ("P_nat", "eps_nat", "s_nat", "n_B_nat",
                                "n_C_nat", "n_S_nat", "mu_dot_n"):
                        err = abs(getattr(ref, key) - getattr(fast, key)) / scale
                        if err > worst:
                            worst, where = err, f"{key} at T={T}, mu_B={mu_B}"
    # The RG split forms `hot - vac(Lambda_UV) + vac(Lambda)`, a difference of
    # three quadratures each ~20x the size of their combination and each with
    # ~(Lambda_UV/Lambda) times as many nodes. That cancellation, not any
    # disagreement between the flavours, is what sets the floor: measured
    # 3.3e-15 at lambda = 1, 1.4e-11 at 10 and 1.9e-10 at 20. The tolerance is
    # scaled by the cancellation rather than raised to fit, and keeps ~50x
    # headroom at every lambda.
    tol = 1.0e-12 * (par.Lambda_medium / par.Lambda) ** 3
    return CheckResult("backend parity", worst < tol, worst,
                       f"worst {where}" if where else "")


def check_jacobian_parity(par, tol=1.0e-5):
    """The analytic Jacobian against a central difference of the residual.

    CLAUDE.md section 9: the fast flavour is validated against the reference.
    `backends/jacobian.residual_jacobian` is the hand-derived derivative of
    `solver.residual`, and its reference is the residual itself, differenced.
    Judged row by row on the SCALED rows -- each row divided by its own
    largest entry -- because the raw rows span twenty orders of magnitude and
    a relative test on a colour row that is identically zero at a 2SC root
    would measure round-off. The states are cold guesses rather than roots:
    a Jacobian only has to be right at the root to converge, but one that is
    right everywhere is what makes the Newton attempt of
    `eos.general.solve.solve_system` land there from a cold start, and the
    set below covers every row the assembly has -- leptons, muons, the
    trapped mode, the T = 0 strangeness threshold row, both density-dependent
    vector forms, the octet vector rows -- and a gapless CFL root at T = 0,
    the case whose derivative lives on a Fermi surface `pair_hessian` has to
    put in by hand.

    The tolerance is what central differences of a three-pass RG quadrature
    reach, not what the Jacobian reaches: measured 5e-7 worst on the cold
    guesses and 5e-6 on the gapless root, against a 1e-5 gate.

    Skipped, not failed, where `backends/` or numba is absent (section 5).
    """
    if not NUMBA_OK or residual_jacobian is None:
        return CheckResult("jacobian parity", True, 0.0,
                           "skipped: backends/ or numba absent, and section 5 "
                           "makes both optional")
    from dataclasses import replace
    vac = vacuum_solution(par)
    plain = SpeciesFlags(csc=True, muons=False)
    muons = SpeciesFlags(csc=True, muons=True)
    gluon = replace(par, vector_form="gluon_exchange", G_V0_over_GS=0.3)
    power = replace(par, vector_form="power_law", eta_V=0.3, alpha=0.5)
    octet = replace(par, eta_V=0.3, eta_V8=0.5)
    cases = [
        (par, "beta_eq_neutrinoless", {}, None, "unpaired", 1.0, 0.0, plain),
        (par, "beta_eq_neutrinoless", {}, None, "2SC", 1.0, 0.0, plain),
        (par, "beta_eq_neutrinoless", {}, None, "CFL", 1.0, 0.0, plain),
        (par, "fixed_YC", {"Y_C": 0.1}, True, "CFL", 0.8, 20.0, muons),
        (par, "fixed_YC_YS", {"Y_C": 0.5, "Y_S": 0.0}, False, "2SC", 0.6, 0.0, plain),
        (par, "fixed_YC_YS", {"Y_C": 0.5, "Y_S": 0.1}, False, "2SC", 0.6, 5.0, plain),
        (par, "beta_eq_neutrino_trapped", {"Y_Le": 0.3}, None, "2SC", 0.8, 10.0, muons),
        (gluon, "beta_eq_neutrinoless", {}, None, "2SC", 1.0, 0.0, plain),
        (power, "beta_eq_neutrinoless", {}, None, "2SC", 1.0, 0.0, plain),
        (octet, "beta_eq_neutrinoless", {}, None, "2SC", 1.0, 0.0, plain),
        (octet, "fixed_YC", {"Y_C": 0.1}, True, "unpaired", 1.0, 25.0, muons),
    ]
    worst, where = 0.0, ""

    def compare(p, mode, fracs, leptons, pattern, n_B, T, flags, x, label):
        spec = mode_spec(mode, leptons=leptons, **fracs)
        names = unknown_slots(p, spec, pattern)
        state = _state(x, p, spec, pattern, T, vac, flags.two_flavour,
                       backend="fast")
        J = residual_jacobian(x, names, p, flags, spec, pattern, n_B, T, state)
        F = np.zeros_like(J)
        for i in range(len(x)):
            h = 1.0e-4 * max(abs(x[i]), 1.0)
            up, dn = x.copy(), x.copy()
            up[i] += h
            dn[i] -= h
            F[:, i] = (np.array(residual(up, p, flags, spec, pattern, n_B, T, vac))
                       - np.array(residual(dn, p, flags, spec, pattern, n_B, T, vac))
                       ) / (2.0 * h)
        row_scale = np.abs(F).max(axis=1) + 1.0e-300
        err = np.abs(J - F) / row_scale[:, None]
        # a row whose every finite-difference entry is round-off constrains
        # nothing: the colour row at a state with mu_3 = 0 by symmetry
        alive = np.abs(F).max(axis=1) > 1.0e-6 * np.abs(F).max()
        return float(err[alive].max()), label

    for p, mode, fracs, leptons, pattern, n_B, T, flags in cases:
        spec = mode_spec(mode, leptons=leptons, **fracs)
        x = default_guess(p, spec, pattern, n_B, T, vac)
        err, label = compare(p, mode, fracs, leptons, pattern, n_B, T, flags, x,
                             f"{mode} {fracs} {pattern} T={T} cold")
        if err > worst:
            worst, where = err, label
    # A gapless CFL state at T = 0, CONSTRUCTED rather than solved for: the
    # s modes 60 MeV below the light ones against 20 MeV u-s and d-s gaps
    # puts two branches through zero, and a state written down cannot land
    # somewhere else the way a cold solve in the gapless window can. The
    # state is asserted gapless, so a change that closed the window would be
    # caught rather than silently checking a gapped point.
    spec = mode_spec("fixed_YC", leptons=True, Y_C=0.1)
    names = unknown_slots(par, spec, "CFL")
    values = dict(M_u=12.0, M_d=12.0, M_s=250.0, Delta_1=20.0, Delta_2=20.0,
                  Delta_3=110.0, mu_3=0.0, mu_8=-20.0, Sigma_V=0.0,
                  mu_B=1440.0, mu_C=-60.0)
    x = np.array([values[name] for name in names])
    state = state_from(par, unpack(x, names), 0.0, vac, pattern="CFL",
                       backend="fast")
    if not state.gapless:
        return CheckResult("jacobian parity", False, worst,
                           "the constructed CFL state is not gapless")
    err, label = compare(par, "fixed_YC", {"Y_C": 0.1}, True, "CFL", 0.7, 0.0,
                         plain, x, "constructed gapless CFL state, T=0")
    if err > worst:
        worst, where = err, label
    return CheckResult("jacobian parity", worst < tol, worst, f"worst {where}")


def check_pattern_labels(par):
    """A restricted solve reports the state it REACHED, not the one requested.

    A pattern is a declaration of which gaps are free, and a free gap may come
    out zero: Delta_1 = Delta_2 = 0 is a valid root of the CFL layout and it is
    the 2SC state. So `patterns=('CFL',)` does not guarantee a CFL state, and
    for a while nothing on the result said so -- a warm-started sweep asked for
    'CFL' from below the CFL onset converged on 2SC at its first density and
    carried that root all the way up, every point labelled 'CFL' with
    Delta = (0, 0, ~260).

    What is checked is that the label is DERIVED from the solved gaps and not
    from the request: each point must carry the verdict
    `eos.general.pairing.realised_pattern` gives for its own Delta, and a state
    whose gaps say 2SC must not be reported as anything else. Reproducing the
    sweep that first showed the bug is `test/njl`'s job, not a suite that runs
    on every change.

    THREE POINTS, and on the compiled backend where there is one. A paired
    solve diagonalises the quasiparticle blocks at every quadrature node, so a
    density
    sweep here would cost more than every other check in this file combined --
    measured at over ten minutes against the suite's six seconds. Which state a
    solve lands in does not depend on the backend at the level this compares
    (the two agree to 1e-11, and a label is a sign test on gaps of order
    100 MeV), so the cheap flavour answers the question the check asks.
    """
    flags = SpeciesFlags(csc=True)
    backend = "fast" if NUMBA_OK else "reference"
    worst, disagreeing, seen = 0.0, 0, 0
    for n_B in (0.40, 0.60, 1.20):
        result = eos_point(par, "beta_eq_neutrinoless", flags, n_B=n_B, T=0.0,
                           patterns=("CFL",), backend=backend)
        if not result.ok:
            continue
        point = result.point
        seen += 1
        if realised_pattern(point.Delta) != point.pattern_realised:
            worst = 1.0
        if point.pattern_realised != point.pattern:
            disagreeing += 1
        two_flavour = (abs(point.Delta[0]) < 1.0 and abs(point.Delta[1]) < 1.0
                       and abs(point.Delta[2]) > 1.0)
        if two_flavour and point.pattern_realised != "2SC":
            worst = 1.0
    if not seen:
        return CheckResult("pattern labels", False, 1.0,
                           "no CFL-restricted point converged")
    return CheckResult(
        "pattern labels", worst == 0.0, worst,
        f"{disagreeing}/{seen} CFL-restricted points realised another state, "
        f"each named on the result")


# =============================================================================
# 18. AT FIXED POTENTIALS
# =============================================================================
#: Converged in-layout points of the fixed-potential checks, (pattern, mu_B,
#: mu_C, T) [MeV], at the RG-NJL1 couplings (eta_D = 1.45, eta_V = 0.7) on
#: this suite's parameter set. d-s pairing needs a large negative mu_C.
FIXED_MU_POINTS = (("2SC", 1800.0, -60.0, 0.0), ("2SC", 1800.0, -60.0, 10.0),
                   ("CFL", 1500.0, -60.0, 0.0), ("CFL", 1500.0, -60.0, 10.0),
                   ("dSC", 1800.0, -60.0, 10.0),
                   ("2SC_ds", 1800.0, -240.0, 10.0),
                   ("unpaired", 1200.0, -60.0, 50.0))


def _rg_njl1_couplings(par):
    return replace(par, eta_D=1.45, eta_V=0.7)


def check_fixed_potential_jacobian(par, tol=1.0e-5):
    """`backends.jacobian.internal_jacobian` against a central difference of
    the REFERENCE field rows, at converged points of the fixed-potential
    restriction. Judged row by row, each row divided by its own largest
    entry, as `check_jacobian_parity` judges the fixed-density one; a row
    whose every difference is round-off constrains nothing and is skipped.
    Skipped, not failed, where `backends/` or numba is absent (section 5).
    """
    if not NUMBA_OK or internal_jacobian is None:
        return CheckResult("fixed-mu jacobian", True, 0.0,
                           "skipped: backends/ or numba absent")
    p = _rg_njl1_couplings(par)
    vac = vacuum_solution(p)
    worst, where = 0.0, ""
    for pattern, mu_B, mu_C, T in FIXED_MU_POINTS:
        sol = internal_solve(p, pattern, mu_B, mu_C, 0.0, T, vac=vac,
                             backend="fast")
        if not sol.converged:
            return CheckResult("fixed-mu jacobian", False, float("inf"),
                               f"{pattern} at ({mu_B}, {mu_C}, {T}) did "
                               f"not converge")
        names = internal_unknowns(p, pattern)
        held = {"mu_B": mu_B, "mu_C": mu_C, "mu_S": 0.0}

        def rows(x):
            st = state_from(p, unpack(x, names, held), T, vac, pattern,
                            backend="reference")
            return np.array(internal_rows(st, names))

        J = internal_jacobian(p, sol.state, names)
        F = np.zeros_like(J)
        for i in range(len(sol.x)):
            # a 10 MeV floor on the step: mu_3 = 0 at a 2SC state, where the
            # colour row is nearly flat and a 1e-4 MeV step measures round-off
            h = 1.0e-4 * max(abs(sol.x[i]), 10.0)
            up, dn = sol.x.copy(), sol.x.copy()
            up[i] += h
            dn[i] -= h
            F[:, i] = (rows(up) - rows(dn)) / (2.0 * h)
        scale = np.abs(F).max(axis=1) + 1.0e-300
        alive = np.abs(F).max(axis=1) > 1.0e-6 * np.abs(F).max()
        err = float((np.abs(J - F) / scale[:, None])[alive].max())
        if err > worst:
            worst, where = err, f"{pattern} at T={T}"
    return CheckResult("fixed-mu jacobian", worst < tol, worst,
                       f"worst {where}")


def check_fixed_potential_backends(par, tol=1.0e-9):
    """backend='fast' (jitted kernels + analytic Jacobian) against
    backend='reference' at fixed potentials, from the same cold seed: the
    same state, P and n_B to `tol` against eps and n_B. Skipped without
    numba."""
    if not NUMBA_OK:
        return CheckResult("fixed-mu backends", True, 0.0,
                           "skipped: backends/ or numba absent")
    p = _rg_njl1_couplings(par)
    vac = vacuum_solution(p)
    worst, where = 0.0, ""
    for pattern, mu_B, mu_C, T in FIXED_MU_POINTS[1::2]:
        ref, fast = (internal_solve(p, pattern, mu_B, mu_C, 0.0, T, vac=vac,
                                    backend=b) for b in ("reference", "fast"))
        if not (ref.converged and fast.converged) or (
                realised_pattern(ref.state.Delta)
                != realised_pattern(fast.state.Delta)):
            return CheckResult("fixed-mu backends", False, float("inf"),
                               f"{pattern} at T={T}: the backends disagree "
                               f"on the state")
        err = max(abs(fast.state.P - ref.state.P) / abs(ref.state.eps),
                  abs(fast.state.n_B - ref.state.n_B) / abs(ref.state.n_B))
        if err > worst:
            worst, where = err, f"{pattern} at T={T}"
    return CheckResult("fixed-mu backends", worst < tol, worst,
                       f"worst {where}")


def check_ground_state_rule(par, tol=1.0e-8):
    """The winner of `point_from_mu` is the valid candidate of largest P,
    every converged candidate satisfies Euler, and a candidate that collapsed
    is ranked under its realised name. Three patterns at mu_C = -240 MeV,
    where d-s pairing is the ground state."""
    p = _rg_njl1_couplings(par)
    result = point_from_mu(p, ("2SC", "2SC_ds", "sSC"), mu_B=1800.0,
                           mu_C=-240.0, T=10.0)
    valid = [c for c in result.candidates.values()
             if c.converged and c.stable_in_gaps is not False]
    if result.winner is None or not valid:
        return CheckResult("ground-state rule", False, float("inf"),
                           "no valid candidate")
    euler = max(abs(c.euler_residual) for c in valid)
    # Two layouts that reached the SAME state carry P equal to round-off, and
    # the one that asked for the state represents it; so the winner is the
    # largest P up to the tie tolerance, not bit for bit.
    P_max = max(c.P for c in valid)
    passed = (result.winner.P >= P_max * (1.0 - TIE_RTOL)
              and result.ground_state == result.winner.pattern_realised
              and euler < tol)
    return CheckResult("ground-state rule", passed, euler,
                       f"ground state {result.ground_state}, P = "
                       f"{result.winner.P:.3f} MeV/fm^3")


def check_gap_curvature_at_n(par, tol=1.0e-9):
    """Holding the densities can only stiffen the gaps of a state stable at
    fixed potentials. The curvature of f in the gaps at fixed densities is
    K_n = K + (dn/dDelta)^T chi^-1 (dn/dDelta), chi = dn/dmu at fixed gaps,
    positive definite where the state is stable at fixed potentials, so the
    lowest eigenvalue of K_n (`stable_in_gaps_at_n`) is at least that of K
    (`stable_in_gaps`; Weyl). At the 2SC and d-s points of FIXED_MU_POINTS,
    re-solved at their own densities in the fixed-Y_C mode of strong matter."""
    if not NUMBA_OK or residual_jacobian is None:
        return CheckResult("gap curvature at fixed n", True, 0.0,
                           "skipped: backends/ or numba absent")
    p = _rg_njl1_couplings(par)
    vac = vacuum_solution(p)
    flags = SpeciesFlags(csc=True)
    worst, where = -float("inf"), ""
    for pattern, mu_B, mu_C, T in (("2SC", 1800.0, -60.0, 10.0),
                                   ("2SC_ds", 1800.0, -240.0, 10.0)):
        sol = internal_solve(p, pattern, mu_B, mu_C, 0.0, T, vac=vac,
                             backend="fast")
        st = sol.state
        Y_C = st.n_C / st.n_B
        spec = mode_spec("fixed_YC", leptons=False, Y_C=Y_C)
        held = dict(zip(internal_unknowns(p, pattern), sol.x), mu_B=mu_B,
                    mu_C=mu_C)
        x0 = np.array([held.get(s, 0.0) for s in unknown_slots(p, spec,
                                                               pattern)])
        pt = solve_pattern(p, "fixed_YC", st.n_B, T, flags, pattern,
                           spec=spec, x0=x0, vac=vac, backend="fast",
                           Y_C=Y_C)
        K = stable_in_gaps(p, st, pattern)
        K_n = stable_in_gaps_at_n(p, flags, spec, pt, st.n_B, T)
        if (not (sol.converged and pt.converged) or K[0] is not True
                or abs(pt.mu_B - mu_B) > 1e-6 * mu_B):
            return CheckResult("gap curvature at fixed n", False,
                               float("inf"), f"{pattern}: no stable root")
        excess = (K[1] - K_n[1]) / abs(K[1])
        if excess > worst:
            worst, where = excess, pattern
    return CheckResult("gap curvature at fixed n", worst <= tol, worst,
                       f"(K - K_n)/|K| at worst, {where}")


def check_maxwell_relations(par, tol=1.0e-6):
    """d^2 P/d(mu, T)^2 is symmetric: chi_ij = chi_ji from the implicit-
    function theorem, and dn_j/dT against ds/dmu_j from independently
    re-solved differences. `MuDerivatives.maxwell_asymmetry`, on a 2SC and
    a CFL state at T = 10 MeV."""
    p = _rg_njl1_couplings(par)
    worst, where = 0.0, ""
    for pattern, mu_B in (("2SC", 1800.0), ("CFL", 1500.0)):
        c = point_from_mu(p, pattern, mu_B=mu_B, mu_C=-60.0, T=10.0,
                          derivatives=True).candidates[pattern]
        if not (c.converged and c.derivatives.converged):
            return CheckResult("Maxwell relations", False, float("inf"),
                               f"{pattern} did not converge")
        err = c.derivatives.maxwell_asymmetry
        if err > worst:
            worst, where = err, pattern
    return CheckResult("Maxwell relations", worst < tol, worst,
                       f"worst {where}")


# =============================================================================
# 19. THE OCTET VECTOR CHANNEL
# =============================================================================
def check_cfl_plateau(par, tol=1.0e-9):
    """Gapped CFL does not respond to the rotated charge Q~ = Q - T_3 - T_8/2
    (Rajagopal and Wilczek, PRL 86, 3492 (2001)): every Cooper pair is
    neutral under it, so at T = 0 a root at one mu_C, with mu_3 and mu_8
    moved by -t and -t/2, is the root at mu_C + t. At the `rg_njl1`
    couplings, mu_B = 1400 MeV, a cold root at mu_C = -100 is carried 20 and
    60 MeV either way inside its band (-194 to +58 MeV): its rows stay at
    the solve's round-off (`RESIDUAL_TOL`), P agrees to `tol` relative and
    n_C stays zero (`tol` fm^-3). Measured: rows 3e-13, P 3e-10."""
    p = _rg_njl1_couplings(par)
    vac = vacuum_solution(p)
    backend = "fast" if NUMBA_OK else "reference"
    mu_B, mu_C = 1400.0, -100.0
    sol = internal_solve(p, "CFL", mu_B, mu_C, 0.0, 0.0, vac=vac,
                         backend=backend)
    if not sol.converged or realised_pattern(sol.state.Delta) != "CFL":
        return CheckResult("CFL plateau", False, float("inf"),
                           "the cold CFL solve did not converge")
    names = internal_unknowns(p, "CFL")
    scales = internal_scales(names, mu_B, mu_B / 3.0)
    rows_worst, P_worst, n_C_worst = 0.0, 0.0, 0.0
    for t in (-60.0, -20.0, 20.0, 60.0):
        held = {"mu_B": mu_B, "mu_C": mu_C + t, "mu_S": 0.0}
        x = plateau_seed(sol.x, names, mu_C + t)
        st = state_from(p, unpack(x, names, held), 0.0, vac, "CFL", False,
                        backend, None)
        rows = np.asarray(internal_rows(st, names)) / scales
        rows_worst = max(rows_worst, float(np.max(np.abs(rows))))
        P_worst = max(P_worst, abs(st.P - sol.state.P) / abs(sol.state.P))
        n_C_worst = max(n_C_worst, abs(st.n_C))
    passed = rows_worst <= RESIDUAL_TOL and P_worst < tol and n_C_worst < tol
    return CheckResult("CFL plateau", passed, max(rows_worst, P_worst),
                       f"rows {rows_worst:.1e}, P {P_worst:.1e}, "
                       f"n_C {n_C_worst:.1e} fm^-3")


def check_vector_octet(par, tol=1.0e-8, fd_tol=1.0e-5):
    """The flavour-octet vector coupling, on the invariants it can break.

    At the `rg_njl1` couplings with eta_V8 = 1.05, the nonet value
    1.5 eta_V:

      * Euler, and Sigma_V3 = 2 G_V8 rho_3, Sigma_V8 = 2 G_V8 rho_8 at the
        root, in all five fixed-density modes, unpaired and paired, cold and
        hot (`tol`, relative);
      * n_B = dP/dmu_B and n_C = dP/dmu_C at fixed potentials, a 2SC state at
        T = 10 MeV where both octet fields are non-zero (`fd_tol`, the
        central-difference floor). The octet shifts mu_C-dependent pieces the
        singlet does not, so n_C is the half of this that tests it;
      * gapped CFL at T = 0 and fixed n_B is the singlet-only state: n_u =
        n_d = n_s there, so rho_3 = rho_8 = 0 and the octet must drop out of
        P, M and Delta to round-off (`tol`, relative);
      * eta_V is still an exact shift at fixed n_B with the octet on: masses
        unchanged, and P and eps move by `singlet_vector_terms` (G_V n_q^2
        each at constant G_V) (`tol`, relative).
    """
    base = _rg_njl1_couplings(par)
    p8 = replace(base, eta_V8=1.5 * base.eta_V)
    worst, where = 0.0, ""

    def note(error, label):
        nonlocal worst, where
        if error > worst:
            worst, where = error, label

    cases = (("beta_eq_neutrinoless", {}, None),
             ("beta_eq_neutrino_trapped", {"Y_Le": 0.3}, None),
             ("fixed_YC", {"Y_C": 0.2}, True),
             ("fixed_YC", {"Y_C": 0.2}, False),
             ("fixed_YC_YS", {"Y_C": 0.4, "Y_S": 0.2}, True))
    for csc in (False, True):
        flags = SpeciesFlags(csc=csc)
        for mode, fracs, leptons in cases:
            for n_B, T in ((0.6, 0.0), (1.0, 20.0)):
                # the fast kernel: `check_backend_parity` holds it to the
                # reference, and this sweep is twenty paired solves
                point = solve(p8, mode, n_B, T, flags, leptons=leptons,
                              backend="fast", **fracs)
                label = f"{mode} {fracs} csc={csc} n_B={n_B} T={T}"
                if not point.converged:
                    return CheckResult("octet vector", False, float("inf"),
                                       f"{label} did not converge")
                st = point._state
                note(abs(st.euler_residual()), f"Euler, {label}")
                scale = max(abs(st.Sigma_V), 1.0)
                note(max(abs(r) for r in st.octet_residual) / scale,
                     f"octet row, {label}")

    vac = vacuum_solution(p8)
    mu_B, mu_C, T, h = 1800.0, -60.0, 10.0, 0.5

    def pressure(mb, mc):
        sol = internal_solve(p8, "2SC", mb, mc, 0.0, T, vac=vac)
        if not sol.converged:
            raise RuntimeError(f"2SC at ({mb}, {mc}) did not converge")
        return sol.state

    try:
        centre = pressure(mu_B, mu_C)
        dP_dmuB = (pressure(mu_B + h, mu_C).P
                   - pressure(mu_B - h, mu_C).P) / (2.0 * h)
        dP_dmuC = (pressure(mu_B, mu_C + h).P
                   - pressure(mu_B, mu_C - h).P) / (2.0 * h)
    except RuntimeError as err:
        return CheckResult("octet vector", False, float("inf"), str(err))
    if centre.Sigma_V3 == 0.0 or centre.Sigma_V8 == 0.0:
        return CheckResult("octet vector", False, float("inf"),
                           "the 2SC test state carries no octet field")
    fd = max(abs(dP_dmuB / centre.n_B - 1.0),
             abs(dP_dmuC - centre.n_C) / centre.n_B)
    if fd > fd_tol:
        return CheckResult("octet vector", False, fd,
                           "n = dP/dmu fails at fixed potentials")

    paired = SpeciesFlags(csc=True)
    off = solve(base, "beta_eq_neutrinoless", 1.0, 0.0, paired,
                patterns=("CFL",))
    on = solve(p8, "beta_eq_neutrinoless", 1.0, 0.0, paired,
               patterns=("CFL",))
    if not (off.converged and on.converged) or on._state.gapless:
        return CheckResult("octet vector", False, float("inf"),
                           "the CFL comparison state is not a gapped CFL root")
    note(abs(on.P - off.P) / abs(off.eps), "gapped CFL, P")
    note(float(np.max(np.abs(np.subtract(on.M, off.M)))) / on.M[2],
         "gapped CFL, M")
    note(float(np.max(np.abs(np.subtract(on.Delta, off.Delta))))
         / max(on.Delta), "gapped CFL, Delta")

    plain = SpeciesFlags()
    with_V = solve(p8, "beta_eq_neutrinoless", 1.0, 0.0, plain)
    no_V = solve(replace(p8, eta_V=0.0), "beta_eq_neutrinoless", 1.0, 0.0,
                 plain)
    note(float(np.max(np.abs(np.subtract(with_V.M, no_V.M)))) / with_V.M[2],
         "eta_V shift, M")
    (P_V,), (eps_V,) = singlet_vector_terms(p8, 1.0)
    note(abs(with_V.P - no_V.P - P_V) / abs(with_V.eps), "eta_V shift, P")
    note(abs(with_V.eps - no_V.eps - eps_V) / abs(with_V.eps),
         "eta_V shift, eps")
    return CheckResult("octet vector", worst < tol, max(worst, fd),
                       f"worst {where}; n = dP/dmu {fd:.1e}")


def run_all(par=None, include_csc=True, include_sound=True):
    """Run every check and return the report.

    `include_csc` adds the paired states, which are the expensive half (a
    paired solve diagonalises the quasiparticle blocks at every quadrature
    node).

    `include_sound` adds the density-ceiling and sound-speed checks and is ON:
    causality is an invariant (CLAUDE.md section 8), and an invariant that only
    runs when a CLI flag is passed is not one. It used to default to False. Cost
    is not the reason to keep it off and was measured before the default moved:
    the two together are about 6 s against the suite's 3 s, so they are not
    `slow` either. The flag survives so a caller re-running the cheap invariants
    in a loop can still say so, and `--no-sound` is its command line.
    """
    par = par if par is not None else Parameters.default()
    states = _states(par, include_csc=include_csc)
    report = FullCheckReport()
    report.results = [
        check_base_integrals(),
        check_surface_term(),
        check_vacuum(par),
        check_bag_constant(par),
        check_field_energy_identity(par),
        check_euler(par, states),
        check_free_energy(par, states),
        check_mode_closures(par, states),
        check_charge_basis(par, states),
        check_residual_gate(par, states),
        _check_zero_pressure(par),
        check_backend_parity(par),
        check_jacobian_parity(par),
    ]
    if include_csc:
        report.results += [
            check_density_derivative(par),
            check_anchor(par),
            check_colour_neutrality(par),
            check_pairing_off_limit(par),
            check_paired_entropy(par),
            check_pattern_labels(par),
        ]
    if include_sound:
        report.results += [check_saturation_density(par),
                           check_sound_speed(par)]
    if include_csc:
        report.results.append(check_rg_consistency(par))
        report.results += [check_fixed_potential_jacobian(par),
                           check_fixed_potential_backends(par),
                           check_ground_state_rule(par),
                           check_gap_curvature_at_n(par),
                           check_maxwell_relations(par),
                           check_vector_octet(par),
                           check_cfl_plateau(par)]
    return report


if __name__ == "__main__":
    import sys

    report = run_all(include_csc="--no-csc" not in sys.argv,
                     include_sound="--no-sound" not in sys.argv)
    print(report)
    # A gate that cannot fail a shell is not a gate: this printed FAIL and
    # exited 0, so nothing outside the terminal could ever notice.
    sys.exit(0 if report.all_passed else 1)
