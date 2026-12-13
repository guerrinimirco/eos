"""
mixed/verify/run_full_check().py
==============================
Physics-invariant verification suite for the mixed-phase engine.

Run it directly (`python -m eos.mixed.verify.run_full_check()`) for a pass/fail
report. Each check returns a structured result with its worst error rather than
printing, so the suite can also be called from a script or a notebook.

These are invariants the engine must satisfy on its own terms — it is validated
by physics, not by agreement with any earlier implementation:

  1. Euler / Hugenholtz-Van Hove: eps + P = T s + sum_i mu_i n_i for the whole
     mixture, recomputed independently of the solver's own bookkeeping, and
     the free-energy identity f = eps - T s = -P + sum_i mu_i n_i beside it;
  2. mechanical equilibrium: the phase pressures balance, each carrying its own
     local lepton pressure, everywhere in the window;
  3. the two limiting constructions: eta=0 gives a Gibbs mixed phase whose
     pressure rises through the window, eta=1 a flat Maxwell plateau;
  4. cross-mode reproduction: fixing Y_S (or Y_C) at the value beta equilibrium
     produces itself must return the beta-equilibrium state, with the extra
     potentials going to zero. This is the strongest available check that the
     regime machinery is right, since it makes two different unknown vectors
     agree on one physical state;
  5. the analytic Jacobian agrees with a finite difference, and solving with it
     reaches the same root as solving without it;
  6. causality: 0 <= c_s^2 <= 1 and P monotone along the stitched core EoS;
  7. the two sound speeds behave as a first-order transition demands: across a
     Maxwell plateau the equilibrium c_eq collapses to zero while the frozen
     c_ad, which holds the phase fraction fixed, stays finite;
  8. TOV: the mixed core gives a physical maximum mass (optional, slow);
  9. the multi-branch construction (`eos.mixed.branches`) on the pairing
     patterns of one NJL set, beta equilibrium at T = 0 and eta = 1: one
     2SC -> CFL transition whose window IS the crossing of the branches'
     P(g) curves (a single global charge makes the Maxwell construction the
     equilibrium), a flat plateau, the Euler relation on every delivered row,
     and the CLAUDE.md section 8 gate passed (optional, slow);
 10. the same transition from the branches' own lines (`maxwell_envelope`):
     the plateau, located without a mixed-phase solve, is the engine's
     eta = 1 window (optional, slow, rides on 9).
"""
from dataclasses import dataclass, field

import numpy as np

from eos.dd2 import Parameters, SpeciesFlags
from eos.vmit.parameters import Parameters as VMITParameters
from eos.mixed import beta_eq_neutrinoless, fixed_YC
from eos.general.modes import Conservation, ModeSpec
from eos.mixed.charges import ChargeSpec
from eos.mixed.solver import solve
from eos.mixed.solver import sweep
from eos.mixed.solver import build_mixed_ctx, residual, mixed_slots
from eos.mixed.adapters import default_pair
from eos.mixed.hybrid import build_hybrid_table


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
        lines = [f"mixed run_full_check: {'PASS' if self.all_passed else 'FAIL'}"]
        for r in self.results:
            tag = "ok " if r.passed else "FAIL"
            lines.append(f"  [{tag}] {r.name:22s} max_err={r.max_error:.2e}  {r.detail}")
        return "\n".join(lines)


def _mu_dot_n(r):
    """sum_i mu_i n_i for one solved point, rebuilt from scratch.

    Deliberately rebuilds the chemical-potential sum from the solved potentials
    and species densities rather than reading the solver's own bookkeeping, so
    the identities below are an independent oracle and not the same code path
    twice. Each charged-lepton species is counted at its own potential: mu_e
    for electrons, mu_mu = mu_e - mu_nue for muons.
    """
    chi, eta = r.chi, r.eta
    p, e = r.potentials, r.extras
    mu_nue = p.get("mu_nue", 0.0)
    munH = sum(r.th_H.mu_i[n] * dn for n, dn in r.th_H.densities.items())
    munQ = sum(r.th_Q.mu_i[n] * dn for n, dn in r.th_Q.densities.items())
    mdn = (1.0 - chi) * munH + chi * munQ

    def lepton_sum(domain, mu_e):
        return mu_e * domain.n_e + (mu_e - mu_nue) * domain.n_mu

    if "mu_eL_H" in p:
        mdn += eta * ((1.0 - chi) * lepton_sum(e["L_H"], p["mu_eL_H"])
                      + chi * lepton_sum(e["L_Q"], p["mu_eL_Q"]))
    if "mu_eG" in p:
        mdn += (1.0 - eta) * lepton_sum(e["G"], p["mu_eG"])
    if e["nu"] is not None:
        mdn += mu_nue * e["nu"].n
    return mdn


def _euler_resid(r):
    """|eps + P - T s - sum_i mu_i n_i| / eps for one solved point."""
    return abs(r.eps + r.P - r.T * r.s - _mu_dot_n(r)) / abs(r.eps)


def _free_energy_resid(r):
    """|(eps - T s) - (-P + sum_i mu_i n_i)| / eps for one solved point."""
    return abs((r.eps - r.T * r.s) - (-r.P + _mu_dot_n(r))) / abs(r.eps)


def _window(pair, grid, eta, T=0.0):
    return [r for r in sweep(pair, grid, eta, beta_eq_neutrinoless(),
                                   T=T) if r.in_mixed_phase]


def _check_euler(pair, grid):
    worst = 0.0
    for eta in (0.0, 0.5):
        for r in _window(pair, grid, eta):
            worst = max(worst, _euler_resid(r))
    return CheckResult("euler/HVH", worst < 1e-8, worst,
                       "eps+P = Ts + sum mu_i n_i over window (eta=0,0.5)")


def _check_free_energy(pair, grid):
    """f = eps - T s = -P + sum_i mu_i n_i across the mixed window.

    CLAUDE.md section 8 lists this beside the Euler relation, and the engine
    owes it for the reason its hadronic phase is DD2: a density-dependent RMF
    carries a rearrangement self-energy, which enters mu and P and never eps,
    so every term of this identity is one the mixture has to split between two
    phases and a lepton domain. The sum is rebuilt species by species by
    `_mu_dot_n`, at each phase's own potentials and each lepton domain's own
    mu_e, so a mixture that assembled f from one phase's bookkeeping and the
    other's pressure fails here.

    At T = 0 -- the window this suite sweeps -- it is the Euler relation
    rearranged, and the value of running both is that they are read from
    opposite sides of the same assembly: a sign error in the entropy term
    shows up in exactly one of them at T > 0, and neither is free to drift
    while the other passes.
    """
    worst = 0.0
    n_rows = 0
    for eta in (0.0, 0.5):
        for r in _window(pair, grid, eta):
            n_rows += 1
            worst = max(worst, _free_energy_resid(r))
    return CheckResult("free energy", worst < 1e-8, worst,
                       f"f = eps - Ts = -P + sum mu_i n_i over {n_rows} rows "
                       f"(eta=0,0.5)")


def _check_mechanical(pair, grid):
    worst = 0.0
    for eta in (0.0, 0.5, 1.0):
        for r in _window(pair, grid, eta):
            dP = ((r.th_H.P + eta * r.extras["L_H"].P)
                  - (r.th_Q.P + eta * r.extras["L_Q"].P))
            worst = max(worst, abs(dP) / max(abs(r.P), 1.0))
    return CheckResult("mechanical eq", worst < 1e-6, worst,
                       "P_H+eta P_eL_H = P_Q+eta P_eL_Q")


def _check_gibbs_maxwell(pair, grid):
    Pg = [r.P for r in _window(pair, grid, 0.0)]
    Pm = [r.P for r in _window(pair, grid, 1.0)]
    gibbs_spread = (max(Pg) - min(Pg)) if Pg else 0.0
    maxwell_spread = (max(Pm) - min(Pm)) if Pm else 1.0
    # Gibbs: P genuinely varies; Maxwell: flat plateau.
    ok = gibbs_spread > 1.0 and maxwell_spread < 1e-3 * max(Pm + [1.0])
    return CheckResult("Gibbs/Maxwell", ok, maxwell_spread,
                       f"dP_Gibbs={gibbs_spread:.1f}, dP_Maxwell={maxwell_spread:.1e}")


def _check_cross_mode(pair, n_B=0.65):
    rA = solve(pair, n_B, 0.0, beta_eq_neutrinoless())
    Y_C = ((1 - rA.chi) * rA.th_H.n_C + rA.chi * rA.th_Q.n_C) / rA.n_B
    Y_S = ((1 - rA.chi) * rA.th_H.n_S + rA.chi * rA.th_Q.n_S) / rA.n_B
    rC = solve(pair, n_B, 0.0, fixed_YC(Y_C, leptons=True))
    rD = solve(pair, n_B, 0.0,
                     ChargeSpec(ModeSpec(S=Conservation.FIXED,
                                         targets={"Y_S": Y_S})))
    worst = max(abs(rC.chi - rA.chi), abs(rD.chi - rA.chi),
                abs(rD.potentials.get("mu_S", 0.0)))
    return CheckResult("cross-mode repro", worst < 1e-6, worst,
                       "fixing Y_C / Y_S at their beta-eq values recovers beta eq")


def _check_jacobian(pair, n_B=0.6):
    # Deferred, not module-scope: CLAUDE.md section 5 defines `backends/`
    # by the property that deleting it changes no number, and a suite that
    # imports it at module scope cannot be run without it at all.
    from eos.mixed.backends.jacobian import mixed_jacobian

    worst = 0.0
    for eta in (0.0, 0.5):
        r = solve(pair, n_B, eta, beta_eq_neutrinoless(),
                        check_consistency=False)
        slots = mixed_slots(beta_eq_neutrinoless(), eta, pair)
        x = np.array([r.potentials[s] for s in slots])
        ctx = build_mixed_ctx(beta_eq_neutrinoless(), eta, n_B, pair)
        Ja = mixed_jacobian(x, ctx)
        Jn = np.zeros_like(Ja)
        for j in range(len(x)):
            h = max(1e-4, 1e-6 * abs(x[j]))
            xp, xm = x.copy(), x.copy()
            xp[j] += h; xm[j] -= h
            Jn[:, j] = (np.array(residual(xp, ctx))
                        - np.array(residual(xm, ctx))) / (2.0 * h)
        worst = max(worst, np.abs(Ja - Jn).max())
    return CheckResult("analytic J ~ FD", worst < 1e-6, worst,
                       "mixed_jacobian vs FD (eta=0,0.5)")


def _check_backend_parity(pair, n_B=0.6):
    worst = 0.0
    for eta in (0.0, 0.5):
        r = solve(pair, n_B, eta, beta_eq_neutrinoless(),
                        check_consistency=False)
        slots = mixed_slots(beta_eq_neutrinoless(), eta, pair)
        x0 = [r.potentials[s] for s in slots]
        ra = solve(pair, n_B, eta, beta_eq_neutrinoless(),
                         check_consistency=False, analytic_jac=True, x0=x0)
        worst = max(worst, abs(ra.P / r.P - 1.0), abs(ra.chi - r.chi))
    return CheckResult("backend parity", worst < 1e-6, worst,
                       "analytic-J solve reaches numeric-J root")


def _check_causality(pair, grid):
    from eos.mixed.responses import sound_speed_eq
    t = build_hybrid_table(pair, grid, 0.0, beta_eq_neutrinoless())
    cs2 = sound_speed_eq(t.P, t.eps)
    mono = np.all(np.diff(t.P) > -1e-6)
    ok = mono and np.all(cs2 >= -1e-6) and np.all(cs2 <= 1.0 + 1e-6)
    return CheckResult("causality", ok, float(np.max(cs2)),
                       f"0<=c_s^2<=1, P monotone (max c_s^2={np.max(cs2):.3f})")


def _check_sound_speeds(pair, grid):
    """Frozen vs equilibrium through a Maxwell window.

    At eta = 1 the pressure is constant across the mixed phase, so c_eq must
    collapse to zero while c_ad — which holds chi fixed and so cannot slide
    along the plateau — stays finite. Getting this the wrong way round means
    the freeze is not actually freezing anything.
    """
    from eos.mixed.responses import sound_speed_eq, frozen_along
    from eos.mixed.boundaries import locate_window
    from eos.mixed.solver import sweep

    spec = beta_eq_neutrinoless()
    window = locate_window(pair, grid, 1.0, spec)
    if not window.exists:
        return CheckResult("sound speeds", False, float("nan"),
                           "no eta=1 window on this grid")
    inside = grid[(grid >= window.n_onset) & (grid <= window.n_offset)]
    rs = sweep(pair, inside, 1.0, spec)
    P = np.array([r.P for r in rs])
    eps = np.array([r.eps for r in rs])
    c_eq = sound_speed_eq(P, eps)
    c_ad = frozen_along(pair, rs)
    good = np.isfinite(c_eq) & np.isfinite(c_ad)
    ok = bool(good.any()
              and np.all(c_ad[good] > c_eq[good])
              and np.all(np.abs(c_eq[good]) < 1e-3)      # plateau: c_eq ~ 0
              and np.all(c_ad[good] > 0.0) and np.all(c_ad[good] <= 1.0))
    return CheckResult("sound speeds", ok, float(np.max(np.abs(c_eq[good]))),
                       f"eta=1 plateau: c_eq={np.mean(c_eq[good]):.2e}, "
                       f"c_ad={np.mean(c_ad[good]):.3f}")


def _check_tov(pair, grid):
    from eos.mixed.hybrid import mass_radius_mixed
    r = mass_radius_mixed(pair, grid, 1.0, beta_eq_neutrinoless(),
                          n_ec=40, backend="fast")
    ok = 1.9 < r["M_max"] < 2.6 and 10.0 < r["R_Mmax"] < 15.0
    return CheckResult("TOV M_max", ok, max(0.0, 2.0 - r["M_max"]),
                       f"M_max={r['M_max']:.3f} R={r['R_Mmax']:.2f}km")


def _branch_case():
    """The pairing patterns of `rg_njl1` through `branch_table`, beta
    equilibrium at T = 0 and eta = 1: (phases, grid, rows, line)."""
    from eos.njl import Parameters as NJLParameters, SpeciesFlags as NJLFlags
    from eos.mixed.adapters import njl_branches
    from eos.mixed.branches import branch_table
    phases = njl_branches(NJLParameters.named("rg_njl1"), NJLFlags(csc=True))
    grid = np.round(np.arange(0.55, 0.801, 0.025), 4)
    rows, lines = branch_table(phases, "beta_eq_neutrinoless",
                               axes={"nB": grid, "T": [0.0]}, eta=1.0)
    return phases, grid, rows, next(iter(lines.values()))


def _check_branches(case):
    _, _, rows, line = case
    built = [t for t in line.transitions if t.exists]
    if len(built) != 1 or not line.deliverable:
        return CheckResult("branch construction", False, float("nan"),
                           f"{len(built)} windows; {line.defect}")
    (t,) = built
    edges = max(abs(t.n_onset - t.n_lo) / t.n_lo,
                abs(t.n_offset - t.n_hi) / t.n_hi)
    plateau = [r["P"] for r in rows if r["branch"] == "2SC+CFL"]
    flat = (max(plateau) - min(plateau)) / t.P if plateau else 1.0
    # beta equilibrium: the charge and lepton terms cancel, eps + P - T s =
    # n_B mu_B on every row, pure or mixed
    euler = max(abs(r["eps"] + r["P"] - r["T"] * r["s"] - r["n_B"] * r["mu_B"])
                / r["eps"] for r in rows)
    # the crossing is a cubic Hermite interpolant (O(dg^4)); the plateau and
    # the Euler relation are the solver's own
    ok = edges < 1e-5 and flat < 1e-8 and euler < 1e-8
    return CheckResult("branch construction", ok, max(edges, flat, euler),
                       f"window {t.n_onset:.4f}->{t.n_offset:.4f} on the "
                       f"crossing {t.n_lo:.4f}->{t.n_hi:.4f}, plateau "
                       f"spread {flat:.1e}, Euler {euler:.1e}")


def _check_maxwell_envelope(case):
    """`maxwell_envelope` on the same branches' own lines: its plateau is the
    engine's eta = 1 window, which the engine finds by a mixed-phase solve
    and the envelope without one (one global charge: the crossing IS the
    Maxwell construction), and its edges are exact coexisting states, Euler
    included."""
    from eos.mixed.branches import maxwell_envelope
    phases, grid, _, ref_line = case
    built = [t for t in ref_line.transitions if t.exists]
    if len(built) != 1:
        return CheckResult("Maxwell envelope", False, float("nan"),
                           "no engine window to compare with")
    (ref,) = built
    lines = {}
    for phase in phases:
        rows = phase.branch_rows(beta_eq_neutrinoless(), grid, 0.0)
        if rows:
            lines[phase.name] = tuple(np.array([r[k] for r in rows])
                                      for k in ("n_B", "P", "eps"))
    rows, line = maxwell_envelope(lines, n_range=(grid[0], grid[-1]))
    if len(line.transitions) != 1 or not line.deliverable:
        return CheckResult("Maxwell envelope", False, float("nan"),
                           f"{len(line.transitions)} plateaus; {line.defect}")
    (t,) = line.transitions
    edges = max(abs(t.n_lo - ref.n_onset) / ref.n_onset,
                abs(t.n_hi - ref.n_offset) / ref.n_offset)
    euler = max(abs(r["eps"] + r["P"] - r["n_B"] * r["mu_B"]) / r["eps"]
                for r in rows)
    # the same Hermite crossing tolerance as the branch construction above
    ok = edges < 1e-5 and euler < 1e-8
    return CheckResult("Maxwell envelope", ok, max(edges, euler),
                       f"plateau {t.n_lo:.4f}->{t.n_hi:.4f} on the engine "
                       f"window {ref.n_onset:.4f}->{ref.n_offset:.4f}, "
                       f"Euler {euler:.1e}")


def run_full_check(pair=None, grid=None, include_tov=True,
                   include_branches=True):
    """Run the mixed-phase verification suite. Returns a FullCheckReport().

    `pair` is the pairing to check — two `Phase` objects, the engine's
    parameter argument (CLAUDE.md section 5). It defaults to the DD2 + vMIT
    one, which is what the tolerances and the grid below were tuned on; the
    suite may be pointed at another pairing, but a grid that brackets ITS
    window has to come with it.
    """
    if pair is None:
        pair = default_pair(Parameters.default(),
                            SpeciesFlags(hyperons=False, muons=False),
                            VMITParameters.default())
    # window sweep grid (default vMIT: mixed window ~0.44-1.0); wing for causality.
    grid = np.array(grid) if grid is not None else np.round(np.arange(0.45, 0.86, 0.05), 3)
    full = np.round(np.arange(0.10, 1.25, 0.03), 3)

    report = FullCheckReport()
    report.results.append(_check_euler(pair, grid))
    report.results.append(_check_free_energy(pair, grid))
    report.results.append(_check_mechanical(pair, grid))
    report.results.append(_check_gibbs_maxwell(pair, grid))
    report.results.append(_check_cross_mode(pair))
    report.results.append(_check_jacobian(pair))
    report.results.append(_check_backend_parity(pair))
    report.results.append(_check_causality(pair, full))
    report.results.append(_check_sound_speeds(pair, full))
    if include_tov:
        report.results.append(_check_tov(pair, full))
    if include_branches:
        case = _branch_case()
        report.results.append(_check_branches(case))
        report.results.append(_check_maxwell_envelope(case))
    return report


if __name__ == "__main__":
    import sys

    report = run_full_check()
    print(report)
    sys.exit(0 if report.all_passed else 1)
