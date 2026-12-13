"""
verify/run_full_check.py
====================
Single entry point orchestrating the DD2 verification suite.
Each check returns a structured pass/fail + max error, never a bare print.

Checks (those with data/deps available in eos_ref):
  1. golden points — the day-one smoke test;
  2. thermodynamic identities — HVH, beta-eq residual across a grid;
  3. TOV cross-check — M_max >= 2 M_sun for the cold beta-eq EoS;
  4. free energy — f = eps - T s = -P + sum_i mu_i n_i over the totals;
  5. rearrangement — Sigma^R enters mu and P and NEVER eps (CLAUDE.md §8),
     the invariant that catches a wrong density-dependent RMF;
  6. coefficient sanity — causality 0 <= c_s^2 <= 1, thermal index > 1;
  7. delivered table — the `EOSTable_for_TOV` this model builds has P
     non-decreasing in n_B and 0 <= c_s^2 <= 1 (§8's delivery gate, owed by
     whoever builds a table);
  8. CompOSE comparison — nucleonic HS(DD2) slice (< 1e-3) when the table is
     present.
Backend parity (eos_ref vs eos_fast) is checked alongside.
"""
from dataclasses import dataclass, field, replace
import os

import numpy as np

from eos.dd2 import (
    Parameters, SpeciesFlags, solve_snm, solve_beta_eq_neutrinoless, solve,
)
from eos.dd2.responses import sound_speed_eq, thermal_index
from eos.dd2.table import build_core_table
from eos.dd2.thermodynamics import (
    baryon_kinetics, build_matter_ctx, effective_potentials, field_eps_P,
    lambda_omega_ratio, meson_potentials, thermal_meson_thermo,
)
from eos.general.physics_constants import hc3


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
        lines = [f"DD2 run_full_check: {'PASS' if self.all_passed else 'FAIL'}"]
        for r in self.results:
            tag = "ok " if r.passed else "FAIL"
            lines.append(f"  [{tag}] {r.name:22s} max_err={r.max_error:.2e}"
                         f"  {r.detail}")
        return "\n".join(lines)


# (b) golden SNM row at n_B = 0.16
_GOLDEN_SNM_016 = dict(mstar_m=0.54247, eps=147.6750, P=0.34289, mu_B=925.112)


def _check_golden(par):
    p = solve_snm(par, 0.16)
    errs = {
        "m*/m": abs(p.matter.m_eff_i["n"] / par.m_nucleon
                    / _GOLDEN_SNM_016["mstar_m"] - 1),
        "eps": abs(p.eps / _GOLDEN_SNM_016["eps"] - 1),
        "P": abs(p.P / _GOLDEN_SNM_016["P"] - 1),
        "mu_B": abs(p.matter.mu_B / _GOLDEN_SNM_016["mu_B"] - 1),
    }
    m = max(errs.values())
    return CheckResult("golden points", m < 1e-4, m,
                       f"SNM(0.16) vs(b)")


def _check_identities(par, flags, grid):
    worst = 0.0
    for n_B in grid:
        p = solve_beta_eq_neutrinoless(par, n_B, flags)
        worst = max(worst, abs(p.euler_residual()),
                     abs(-p.matter.mu_C - p.leptons.mu_e) / p.matter.mu_B)
    return CheckResult("thermo identities", worst < 1e-8, worst,
                       "HVH + beta residual over grid")


def _check_free_energy(par, flags, grid):
    """f = eps - T s, and f = -P + sum_i mu_i n_i, over the TOTALS.

    CLAUDE.md section 8 lists this beside the Euler relation, and at the level
    of algebra the two are the same statement rearranged. What makes it worth
    running anyway is WHICH SIDE each is read from: the Euler check above goes
    through `EoSPoint.euler_residual`, while this one reads the public
    `free_energy_density` property that every consumer of a point actually
    calls -- a notebook drawing f(n_B), `nucleation` taking a free-energy
    difference across a phase boundary. A property that returned eps + T s, or
    the matter's f where the caller asked for the totals, would leave the
    Euler check untouched and every free-energy figure wrong.
    """
    worst = 0.0
    for n_B in grid:
        p = solve_beta_eq_neutrinoless(par, n_B, flags)
        mu_dot_n = p.matter.mu_dot_n
        if p.leptons is not None:
            mu_dot_n += p.leptons.mu_dot_n
        f_property = p.free_energy_density
        f_identity = -p.P + mu_dot_n
        worst = max(worst, abs(f_property - f_identity) / abs(p.eps))
    return CheckResult("free energy", worst < 1e-8, worst,
                       "f = eps - Ts = -P + sum mu_i n_i")


def _check_rearrangement(par, flags, grid):
    """Sigma^R enters mu and P and NEVER eps (CLAUDE.md section 8).

    DD2's couplings depend on density, so it carries a rearrangement
    self-energy, and this is the invariant that catches a wrong
    density-dependent RMF: get the term's placement wrong and the model is
    still an equation of state, just not a thermodynamically consistent one.

    Two falsifiable identities on each solved state, taken apart rather than
    asserted. Writing the baryon sums at the solved fields as

        S_P = sum_i P_i ,  S_eps = sum_i eps_i

    with (eps_field, P_field) the meson mean-field terms and (P_gas, eps_gas)
    the thermal meson gas, `thermodynamics.assemble` must satisfy, exactly,

        P   - (S_P + P_field + P_gas)     = Sigma^R n_B     the term IS in P
        eps - (S_eps + eps_field + eps_gas) = 0             and is NOT in eps

    The kinetic sums are recomputed here from the state's own fields and
    potentials -- mu~_B = mu_B - Sigma^R is the kinetic potential the
    per-species integrals are evaluated at -- so the check does not read back
    the assembly it is testing.

    The size of the term is reported too, because an identity both sides
    satisfy trivially proves nothing: at n_B = 0.5 fm^-3 it is 4 percent of
    eps, so neither line is passing by being small.
    """
    worst = 0.0
    size = 0.0
    for n_B in grid:
        st = solve_beta_eq_neutrinoless(par, n_B, flags).matter
        ctx = build_matter_ctx(par, st.n_B, flags, st.T)
        f = st.fields
        sigma_star = f.get("sigma_star", 0.0)
        kin = baryon_kinetics(ctx, f["sigma"], f["omega0"], f["rho0"],
                              f["phi0"], st.mu_B - st.Sigma_R, st.mu_C, st.mu_S,
                              sigma_star)
        S_eps = sum(entry[6] for entry in kin) / hc3
        S_P = sum(entry[7] for entry in kin) / hc3
        eps_field, P_field = field_eps_P(par, f["sigma"], f["omega0"],
                                         f["rho0"], f["phi0"], sigma_star)
        gas = thermal_meson_thermo(
            par, st.n_B, st.mu_C, st.mu_S, f["omega0"], f["rho0"], st.T,
            include_pseudoscalars=ctx.include_pseudoscalars,
            include_thermal_vectors=ctx.include_thermal_vectors)
        in_P = abs((st.P - (S_P + P_field / hc3 + gas["P"]))
                   - st.Sigma_R * st.n_B)
        not_in_eps = abs(st.eps - (S_eps + eps_field / hc3 + gas["e"]))
        worst = max(worst, in_P / abs(st.eps), not_in_eps / abs(st.eps))
        size = max(size, abs(st.Sigma_R * st.n_B) / abs(st.eps))
    return CheckResult(
        "rearrangement", worst < 1e-12 and size > 1e-6, worst,
        f"Sigma^R is in P and not in eps; at its largest it carries "
        f"{100 * size:.1f}% of eps")


def _check_delivered_table(par, flags):
    """The table this model hands a structure solver is deliverable.

    CLAUDE.md section 8: P non-decreasing in n_B and 0 <= c_s^2 <= 1, checked
    before integration, and owed by whoever BUILDS the table -- which
    `eos.dd2.table.build_core_table` does.

    Stated against n_B: rows in density order, P non-decreasing and n_B
    increasing, which a table sorted by P alone would not give across a
    first-order onset. So it is checked twice: on this parametrization, and
    on DD2 with a Delta quartet in the first-order regime (x_sigmaDelta 1.2,
    x_omegaDelta 1.0), whose solved branch loops near saturation and is
    delivered as the Maxwell plateau `general.state.stable_branch` places,
    with its two states at one mu_B.
    """
    from eos.dd2.nmp import from_delta_potential
    loop = from_delta_potential(x_Delta_sigma=1.2, x_Delta_omega=1.0,
                                x_Delta_rho=1.0, base=Parameters.default())
    cases = ((par, flags), (loop, SpeciesFlags(deltas=True)))
    worst, notes, passed = 0.0, [], True
    for case_par, case_flags in cases:
        table = build_core_table(case_par, case_flags)
        if len(table.P) < 3:
            return CheckResult("delivered table", False, float("inf"),
                               f"only {len(table.P)} rows built")
        dn = np.diff(table.nB)
        dP = np.diff(table.P)
        cs2 = dP / np.diff(table.epsilon)
        worst = max(worst, abs(min(dn.min(), 0.0)), abs(min(dP.min(), 0.0)),
                    -cs2.min(), cs2.max() - 1.0)
        passed &= bool(dn.min() > 0.0 and dP.min() >= 0.0 and cs2.min() >= 0.0
                       and cs2.max() <= 1.0)
        flat = np.flatnonzero(dP == 0.0)
        plateaus = len(flat)
        # the two coexisting states share mu_B = (P + eps)/n_B, to the linear
        # interpolation between solved rows that places them (~2e-6 here)
        mu = (table.P + table.epsilon) / table.nB
        mismatch = float(np.max(np.abs(mu[flat + 1] / mu[flat] - 1.0),
                                initial=0.0))
        worst = max(worst, mismatch)
        passed &= mismatch < 1e-5
        notes.append(f"{len(table.P)} rows, n_B = {table.nB[0]:.3f}-"
                     f"{table.nB[-1]:.3f} fm^-3, c_s^2 in [{cs2.min():.3f}, "
                     f"{cs2.max():.3f}], {plateaus} plateau(s), mu_B "
                     f"matched to {mismatch:.1e}")
    return CheckResult("delivered table", passed, max(worst, 0.0),
                       "; Delta loop: ".join(notes))


def _check_responses(par, flags, grid):
    worst_cs = 0.0
    bad = False
    for n_B in grid:
        cs2 = sound_speed_eq(par, n_B, flags)
        if not (0.0 <= cs2 <= 1.0):
            bad = True
        worst_cs = max(worst_cs, cs2)
    gth = thermal_index(par, 0.16, flags, T=10.0)
    ok = (not bad) and (1.0 < gth < 2.5)
    return CheckResult("responses", ok, worst_cs,
                       f"max c_s^2={worst_cs:.3f} Gamma_th={gth:.3f}")


def _check_coeff_cross(par, flags, grid):
    """Analytic-from-Jacobian c_s^2 vs finite-difference:
    independent-method agreement on the equilibrium sound speed."""
    from eos.dd2.backends import responses_jac as _jc
    from eos.dd2.responses import sound_speed_eq as _cs_fd
    worst = 0.0
    for n_B in grid:
        cj = _jc.sound_speed_eq(par, float(n_B), flags)
        cf = _cs_fd(par, float(n_B), flags)
        worst = max(worst, abs(cj / cf - 1.0))
    return CheckResult("coeff analytic~FD", worst < 1e-3, worst,
                       "c_s^2 from Jacobian vs finite-difference")


def _check_backend_parity(par, flags, grid):
    """eos_fast (analytic Jacobian) vs eos_ref (numeric): same root (report
    §3.7 check 4). Same math, different derivative path — agree to ~round-off."""
    worst = 0.0
    bare = replace(flags, photons=False)
    for n_B in grid:
        a = solve(par, n_B, bare, analytic_jac=True)
        r = solve(par, n_B, bare, analytic_jac=False)
        for va, vr in ((a.eps, r.eps), (a.P, r.P),
                       (a.matter.mu_B, r.matter.mu_B),
                       (a.matter.fields["sigma"], r.matter.fields["sigma"]),
                       (a.matter.fields["omega0"], r.matter.fields["omega0"])):
            if abs(vr) > 1e-9:
                worst = max(worst, abs(va / vr - 1.0))
    return CheckResult("backend parity", worst < 1e-6, worst,
                       "eos_fast (analytic J) vs eos_ref")


def _check_inversion_is_a_function_of_its_target(par):
    """The inverse map returns ONE answer per target, and it round-trips.

    This replaces "restarts extend the basin", which measured a property the
    closure no longer has: there is no seed, so there is no basin to restart
    into. The 4x4 Powell hybrid it checked returned a DIFFERENT coupling set
    depending on where it started for 53 of 117 targets drawn from an
    empirical prior -- the seed, not the NMPs, decided which root came back.

    What is checked instead is what replaced it. Over the same (K_sat, m*/m)
    grid: every cell either round-trips through `compute_nmp` to better than
    1e-9, or refuses with a bound -- never converges to something that is not
    a realisation of its own target. A cell may be genuinely infeasible (K_sat
    below the quadratic's vertex, or an m*/m the E_sat cannot support), and
    that is a ValueError naming the reachable limit, not a failure here.

    Here rather than in `test/dd2/` because it is a property of the inverse
    map measured over a grid, the same class as the forward and inverse maps
    agreeing.
    """
    from eos.dd2.nmp import compute_nmp, invert_nmp

    ref = compute_nmp(par)
    six = {k: ref[k] for k in ("n_sat", "E_sat", "m_eff_ratio", "K_sat",
                               "E_sym", "L_sym")}
    cells = [(K, M) for K in (160.0, 200.0, 240.0, 280.0, 320.0)
             for M in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90)]
    solved = refused = 0
    worst = 0.0
    for K_sat, m_ratio in cells:
        target = dict(six, K_sat=K_sat, m_eff_ratio=m_ratio)
        try:
            got, status = invert_nmp(target)
        except ValueError:          # infeasible, with its bound in the message
            refused += 1
            continue
        if got is None or not status.ok:
            refused += 1
            continue
        try:
            back = compute_nmp(got)
        except ValueError:          # does not saturate inside the bracket
            return CheckResult("inversion is a function of its target", False,
                               float("nan"),
                               f"K_sat={K_sat}, m*/m={m_ratio} converged to a "
                               f"parametrization with no saturation point")
        miss = max(abs(back[k] - v) / abs(v) for k, v in target.items())
        worst = max(worst, miss)
        solved += 1
    return CheckResult(
        "inversion is a function of its target", worst < 1e-9, worst,
        f"{solved}/{len(cells)} cells solved and round-tripped "
        f"(worst {worst:.1e}), {refused} refused with a bound")



def _check_analytic_derivatives(par):
    """The analytic K_sat, Q_sat, L_sym and K_sym are the stencil's limit.

    `nmp.snm_derivatives` differentiates the closed forms of symmetric matter
    by hand rather than differencing the solver, so nothing inside it is
    checked by the solver agreeing with itself. What ties the two together is
    that the finite differences it replaced must CONVERGE TO IT: each is a
    central difference of order h^2, so Richardson-extrapolating the pair
    (h, h/2) removes the leading error, and the analytic value must sit
    within the pair's own scatter of that extrapolation.

    Self-calibrating on purpose -- the scatter |d(h) - d(h/2)| is what the
    stencil itself says its accuracy is, so there is no tolerance to tune and
    none to loosen.

    h = 1.5e-3 rather than the plateau's left edge, and that IS a measured
    choice. The estimator is only honest where truncation dominates the pair;
    at small h the scatter it divides by is roundoff, and for Q_sat -- a third
    difference, so roundoff grows as h^-3 -- the ratio then jitters with the
    interpreter. Measured on the published set, worst of the four:

        h        4e-4    6e-4    8e-4    1e-3    1.5e-3   2e-3
        py3.9    0.509   0.040   0.033   0.016   0.003    0.001
        py3.14   0.403   0.633   0.038   0.022   0.003    0.000

    (anaconda 3.9.7 / numpy 1.26.4 / scipy 1.13.1 against python.org 3.14.2 /
    numpy 2.3.5 / scipy 1.17.0; the worst column is Q_sat in every case, the
    other three sit below 1e-3 everywhere.) At 1.5e-3 the two stacks agree and
    the check passes with 300x of margin; at 6e-4 it would pass with 1.6x on
    one of them, which is a check waiting to fail for a reason that is not
    physics.

    Z_sat's stencil is NOT a fourth difference of E/A -- that spans 4.8e+04 on
    a value of ~5000 -- but a central difference of the analytic third
    derivative, (E/A)''' = Q(n)/(27 n^3) + 6 P/n^4 off saturation, Q(n) being
    `snm_derivatives`' own Q_sat row. It ties the new fourth-order algebra to
    the third-order algebra the other rows already tie to E/A. Measured on the
    published set at h = 1.5e-3: 1.4e-05 MeV from the extrapolation against a
    scatter of 0.64 MeV, so Q_sat stays the worst row at 0.002.
    """
    from scipy.optimize import brentq
    from eos.dd2.nmp import snm_derivatives, energy_per_baryon, esym
    from eos.dd2.solver import solve_snm_t0

    n_sat = brentq(lambda n: solve_snm_t0(par, n).P, 0.12, 0.18, xtol=1e-12)
    analytic = snm_derivatives(par, n_sat)

    def EA3(n):
        return (snm_derivatives(par, n)["Q_sat"] / (27 * n ** 3)
                + 6 * solve_snm_t0(par, n).P / n ** 4)

    def stencils(h):
        EA = lambda n: energy_per_baryon(par, n)
        ES = lambda n: esym(par, n)
        return {
            "Z_sat": 81 * n_sat ** 4 * (EA3(n_sat + h) - EA3(n_sat - h)) / (2 * h),
            "K_sat": 9 * n_sat ** 2 * (EA(n_sat + h) - 2 * EA(n_sat)
                                       + EA(n_sat - h)) / h ** 2,
            "Q_sat": 27 * n_sat ** 3 * (EA(n_sat + 2 * h) - 2 * EA(n_sat + h)
                                        + 2 * EA(n_sat - h)
                                        - EA(n_sat - 2 * h)) / (2 * h ** 3),
            "L_sym": 3 * n_sat * (ES(n_sat + h) - ES(n_sat - h)) / (2 * h),
            "K_sym": 9 * n_sat ** 2 * (ES(n_sat + h) - 2 * ES(n_sat)
                                       + ES(n_sat - h)) / h ** 2,
        }

    h = 1.5e-3                    # truncation-dominated: see the docstring
    coarse, fine = stencils(h), stencils(h / 2)
    worst, worst_key = 0.0, ""
    for key, value in analytic.items():
        richardson = (4.0 * fine[key] - coarse[key]) / 3.0
        scatter = abs(fine[key] - coarse[key])
        ratio = abs(value - richardson) / scatter
        if ratio > worst:
            worst, worst_key = ratio, key
    return CheckResult("analytic NMP derivatives", worst < 1.0, worst,
                       f"vs Richardson(h={h:.1e}, h/2), worst {worst_key} at "
                       f"{worst:.3f} of the stencil's own scatter")


def _check_compose(par):
    from eos.dd2.verify.compose import DD2_COMPOSE, compare_slice
    if not os.path.isfile(os.path.join(DD2_COMPOSE, "eos.thermo")):
        return CheckResult("CompOSE HS(DD2)", True, 0.0, "skipped (no table)")
    r = compare_slice(par, DD2_COMPOSE, T=1.0, Y_q=0.5, nB_min=0.14, nB_max=0.6)
    m = max(r["max_err_P"], r["max_err_eps"])
    return CheckResult("CompOSE HS(DD2)", m < 1e-3, m, "nucleonic T=1 Yq=0.5")


def _check_hyperon_depths(par):
    """The hyperon closure's two halves agree: SU(6) x y, then the depths.

    U_Y = -Gamma_sigmaY sigma + Gamma_omegaY omega0 + Sigma^R holds the scalar
    and vector couplings TOGETHER, so a set whose vector couplings are SU(6)
    times a factor is only consistent if the scalar couplings were inverted
    AFTER the rescaling. Invert on a broken base and require the depths back;
    then check that y = 1 reproduces the published DD2Y vector column exactly
    (Fortin, Oertel & Providencia, PASA 35 (2018) e044, Table 1).
    """
    from dataclasses import replace
    from eos.dd2.couplings import SU6_HYPERON
    from eos.dd2.nmp import from_hyperon_potentials

    su6_exact = max(
        max(abs(row[2] - SU6_HYPERON[name]["x_omega"]),
            abs(row[3] - SU6_HYPERON[name]["x_rho"]),
            abs(row[4] - SU6_HYPERON[name]["phi_over_omegaN"]))
        for name, row in Parameters.named("DD2Y").hyperon_coupling_map.items())

    depths = dict(U_Lambda=-30.0, U_Sigma=30.0, U_Xi=-18.0)
    broken = from_hyperon_potentials(
        base=replace(par, y_omega_Lambda=1.5, y_phi_Lambda=1.5,
                     y_omega_Xi=1.875, y_phi_Xi=1.875), **depths)
    sat = solve_snm(broken, broken.n_sat)
    Gs, Gw, _, _, _, _ = broken.couplings_at(broken.n_sat)
    err = 0.0
    for name, key in (("Lambda", "U_Lambda"), ("Sigma-", "U_Sigma"),
                      ("Xi-", "U_Xi")):
        _, x_sigma, x_omega, _, _ = broken.hyperon_coupling_map[name]
        U = (-x_sigma * Gs * sat.matter.fields["sigma"]
             + x_omega * Gw * sat.matter.fields["omega0"] + sat.matter.Sigma_R)
        err = max(err, abs(U - depths[key]))

    worst = max(err, su6_exact)
    return CheckResult(
        "hyperon depths vs SU(6) breaking", worst < 1e-8, worst,
        f"U_Y held to {err:.1e} MeV on a broken base; DD2Y is SU(6) to "
        f"{su6_exact:.1e}")


def _check_potential_round_trip(par):
    """A depth and a coupling ratio are one number named two ways.

    Each sector may be given either way round -- `from_delta_potential` takes
    U_Delta and inverts it, or takes x_Delta_sigma and does not -- so the two
    directions have to be exact inverses or the choice would change the
    physics. Three legs: impose a depth and read it back, impose a ratio and
    re-invert the depth it reports, and the same for the hyperon octet, where
    the readers are what says a rescaled vector sector still reproduces the
    depths that were asked for.
    """
    from eos.dd2.couplings import (potential_from_scalar_ratio,
                                   scalar_ratio_from_potential)
    from eos.dd2.nmp import (from_delta_potential, from_hyperon_potentials,
                             delta_potential, hyperon_potentials,
                             _saturation_terms)

    err = 0.0
    for U in (-50.0, -70.0, -100.0):
        d = from_delta_potential(U_Delta=U, base=par)
        err = max(err, abs(delta_potential(d) - U))

    # The other direction on the algebra rather than on the constructor: a
    # ratio chosen freely can report a depth outside the literature window
    # `from_delta_potential` guards, and that refusal is the guard working,
    # not the map failing.
    terms = _saturation_terms(par)
    for x in (0.8, 1.0, 1.15):
        d = from_delta_potential(x_Delta_sigma=x, base=par)
        U = delta_potential(d)
        err = max(err, abs(U - potential_from_scalar_ratio(x, 1.0, *terms)))
        err = max(err, abs(scalar_ratio_from_potential(U, 1.0, *terms) - x))

    depths = dict(U_Lambda=-27.0, U_Sigma=20.0, U_Xi=-15.0)
    broken = from_hyperon_potentials(
        base=replace(par, y_omega_Lambda=1.5, y_phi_Lambda=1.5,
                     y_omega_Sigma=1.5, y_phi_Sigma=1.5,
                     y_omega_Xi=1.875, y_phi_Xi=1.875), **depths)
    read = hyperon_potentials(broken)
    hyp_err = max(abs(read[key] - U) for key, U in depths.items())

    worst = max(err, hyp_err)
    return CheckResult(
        "potential <-> ratio round trip", worst < 1e-8, worst,
        f"Delta both directions to {err:.1e}, hyperon depths on an "
        f"SU(6)-broken base to {hyp_err:.1e} MeV")


def _check_k_sym_closure(par):
    """K_sym is imposable on both sides of the exponential's value.

    `invert_nmp(..., impose_K_sym=True)` reads f'_rho(1) and f''_rho(1) off
    L_sym and K_sym and realises them with one of the two rho shape terms --
    b_rho below the exponential's curvature, f_rho_inf above it. Checked over
    K_sym targets on both sides and at the seam (DD2's own K_sym): each must
    round-trip through `compute_nmp` to 1e-9, and both branches must be hit.

    The forward map is then checked ON the two branch parametrizations against
    the stencil, exactly as `_check_analytic_derivatives` does for the
    published set: the rho shape terms enter K_sym only through f_rho's first
    two derivatives, so an algebra slip there would round-trip consistently
    with itself and only the stencil can see it.
    """
    from eos.dd2.nmp import compute_nmp, invert_nmp

    ref = compute_nmp(par)
    keys = ("n_sat", "E_sat", "m_eff_ratio", "K_sat", "E_sym", "L_sym")
    worst = 0.0
    branches = {}
    for K_sym in (-300.0, -150.0, ref["K_sym"], -40.0, 60.0):
        target = {k: ref[k] for k in keys}
        target["K_sym"] = K_sym
        got, status = invert_nmp(target, impose_K_sym=True)
        if got is None or not status.ok:
            return CheckResult("K_sym closure", False, float("inf"),
                               f"K_sym = {K_sym:.1f}: {status.message}")
        back = compute_nmp(got)
        miss = max(abs(back[k] - v) / max(abs(v), 1.0)
                   for k, v in target.items())
        worst = max(worst, miss)
        if got.b_rho > 0.0:
            branches["b_rho"] = got
        if got.f_rho_inf > 0.0:
            branches["f_rho_inf"] = got
    forward = [_check_analytic_derivatives(p) for p in branches.values()]
    ok = (worst < 1e-9 and len(branches) == 2
          and all(r.passed for r in forward))
    stencil = max((r.max_error for r in forward), default=float("nan"))
    return CheckResult(
        "K_sym closure", ok, worst,
        f"round trip worst {worst:.1e}; branches hit {sorted(branches)}; "
        f"forward derivatives on them at {stencil:.3f} of the stencil scatter")


def _check_su3_rotation(par):
    """SU(3)'s nucleon-phi coupling is carried exactly by the stored factors.

    Away from z = 1/sqrt(6) flavour SU(3) couples the phi to the nucleon,
    which dd2 does not wire: `couplings.su3_breaking_factors` instead rotates
    the (omega, phi) pair so the nucleon's phi component vanishes. Uniform
    mean-field matter sees the vector couplings only through
    Gamma_omegaN^2 M_BC, M_BC = x_wB x_wC/m_w^2 + x_pB x_pC/m_p^2, so the
    rotation is exact iff M is the same matrix in both bases. Checked over the
    whole repulsive z range and at alpha_V != 1, for N, Lambda, Sigma, Xi.
    """
    from eos.dd2.couplings import (su3_vector_ratios, su3_breaking_factors,
                                   SU6_HYPERON)
    reps = {"Lambda": "Lambda", "Sigma": "Sigma0", "Xi": "Xi0"}
    worst = 0.0
    for z in np.linspace(0.0, 2.0 / np.sqrt(6.0), 9):
        for alpha_V in (0.4, 1.0):
            phys = su3_vector_ratios(z, alpha_V)
            factors = su3_breaking_factors(z, alpha_V, par.m_omega, par.m_phi)
            kappa2 = 1.0 + phys["N"][1] ** 2 * (par.m_omega / par.m_phi) ** 2
            stored = {"N": (1.0, 0.0)}
            for mult, rep in reps.items():
                su6 = SU6_HYPERON[rep]
                stored[mult] = (factors[f"y_omega_{mult}"] * su6["x_omega"],
                                factors[f"y_phi_{mult}"]
                                * su6["phi_over_omegaN"])
            for b in stored:
                for c in stored:
                    m_phys = (phys[b][0] * phys[c][0] / par.m_omega ** 2
                              + phys[b][1] * phys[c][1] / par.m_phi ** 2)
                    m_stored = kappa2 * (
                        stored[b][0] * stored[c][0] / par.m_omega ** 2
                        + stored[b][1] * stored[c][1] / par.m_phi ** 2)
                    worst = max(worst, abs(m_stored - m_phys)
                                / max(abs(m_phys), 1.0 / par.m_omega ** 2))
    return CheckResult("SU(3) phi-N rotation", worst < 1e-12, worst,
                       f"vector self-energy matrix preserved to {worst:.1e} "
                       f"over z in [0, 2/sqrt6], alpha_V in {{0.4, 1}}")


def _check_sigma_star(par):
    """The hidden-strange scalar keeps every identity, on both backends.

    sigma* adds a scalar field, a term in every hyperon Dirac mass, a field
    energy that enters eps and P with opposite signs, and a rearrangement
    term. On DD2Y with sigma* at the double-Lambda value, at hyperonic
    densities and at T = 0 and T > 0: Hugenholtz-Van Hove holds (`solve`
    raises otherwise), the free energy closes, and the analytic Jacobian lands
    on the reference root. The U_LL inversion round-trips, and DD2Y without
    sigma* puts a Lambda in Lambda matter at a REPULSIVE potential -- the
    reason the sector exists.
    """
    from eos.dd2.nmp import (from_lambda_lambda_potential,
                             lambda_lambda_potential)
    flags = SpeciesFlags(hyperons=True)
    dd2y = Parameters.named("DD2Y")
    on = from_lambda_lambda_potential(-12.0, dd2y)
    worst = abs(lambda_lambda_potential(on) + 12.0)
    for n_B in (0.5, 0.9):
        for T in (0.0, 10.0):
            ref = solve(on, n_B, flags, T=T, analytic_jac=False)
            fast = solve(on, n_B, flags, T=T, analytic_jac=True)
            m = ref.matter
            worst = max(worst,
                        abs(m.eps + m.P - T * m.s - m.mu_dot_n) / m.eps,
                        abs(fast.P - ref.P) / abs(ref.P),
                        abs(fast.eps - ref.eps) / ref.eps)
    repulsive = lambda_lambda_potential(dd2y)
    return CheckResult(
        "sigma* sector", worst < 1e-8 and repulsive > 0.0, worst,
        f"x_sigma*L = {on.x_sigma_star_Lambda:.4f} at U_LL = -12 MeV; "
        f"identities and backend parity to {worst:.1e}; without sigma* "
        f"U_LL = {repulsive:+.1f} MeV")


def _check_meson_potentials():
    """The thermal meson potentials are the baryons' own differences.

    Lavagno's rule (PRC 81, 044909, eqs. 27-29): mu*_pi+ = mu*_p - mu*_n,
    mu*_K+ = mu*_p - mu*_Lambda, mu*_K0 = mu*_n - mu*_Lambda, with the baryon
    potentials read from `effective_potentials`, so the rho coefficients follow
    the baryons' own tau_3 = +/-1 convention. Up to 374e4f9 the gas carried
    the coefficients of t3 = +/-1/2 and so half of every rho shift. On DD2Y
    at solved hyperonic states, T = 30 MeV. phi0 is set to 0: the kaon's phi
    shift is a recorded omission (docs/DEFERRED.md), not this identity.
    """
    flags = SpeciesFlags(hyperons=True)
    dd2y = Parameters.named("DD2Y")
    worst = size = 0.0
    for n_B in (0.16, 0.5):
        m = solve_beta_eq_neutrinoless(dd2y, n_B, flags, T=30.0).matter
        f = m.fields
        ctx = build_matter_ctx(dd2y, m.n_B, flags, m.T)
        mu = effective_potentials(ctx, m.mu_B - m.Sigma_R, m.mu_C, m.mu_S,
                                  f["omega0"], f["rho0"], 0.0)
        pots = meson_potentials(ctx.Gw_N, ctx.Gr_N, lambda_omega_ratio(dd2y),
                                m.mu_C, m.mu_S, f["omega0"], f["rho0"])
        diffs = (mu["p"] - mu["n"], mu["p"] - mu["Lambda"],
                 mu["n"] - mu["Lambda"])
        worst = max(worst, *(abs(a - b) for a, b in zip(pots, diffs)))
        size = max(size, abs(ctx.Gr_N * f["rho0"]))
    return CheckResult(
        "meson potentials", worst < 1e-9 and size > 1.0, worst,
        f"pi, K potentials = baryon differences; rho shift up to "
        f"{2 * size:.1f} MeV")


def run_full_check(par=None, flags=None, grid=None):
    """
    Run the DD2 verification suite. Returns a FullCheckReport (structured
    pass/fail + max error per check).

    The M_max >= 2 M_sun check is NOT here: running a stellar sequence means
    importing `eos.astro`, which CLAUDE.md section 1 does not allow a model to
    do. It is `test/dd2/dd2_tov_sequence.py` plus `test/dd2/test_dd2_m4_tov.py`,
    and the model's own half of that contract -- `build_core_table`, returning
    an `EOSTable_for_TOV` -- is `eos.dd2.table`.
    """
    par = par or Parameters.default()
    flags = flags or SpeciesFlags(hyperons=False)
    grid = np.array(grid) if grid is not None else np.array([0.1, 0.16, 0.3, 0.5])

    report = FullCheckReport()
    report.results.append(_check_golden(par))
    report.results.append(_check_identities(par, flags, grid))
    report.results.append(_check_free_energy(par, flags, grid))
    report.results.append(_check_rearrangement(par, flags, grid))
    report.results.append(_check_responses(par, flags, grid))
    report.results.append(_check_coeff_cross(par, flags, grid))
    report.results.append(_check_backend_parity(par, flags, grid))
    report.results.append(_check_delivered_table(par, flags))
    report.results.append(_check_analytic_derivatives(par))
    report.results.append(_check_inversion_is_a_function_of_its_target(par))
    report.results.append(_check_k_sym_closure(par))
    report.results.append(_check_su3_rotation(par))
    report.results.append(_check_sigma_star(par))
    report.results.append(_check_meson_potentials())
    report.results.append(_check_compose(par))
    report.results.append(_check_hyperon_depths(par))
    report.results.append(_check_potential_round_trip(par))
    return report


if __name__ == "__main__":
    import sys

    report = run_full_check()
    print(report)
    sys.exit(0 if report.all_passed else 1)
