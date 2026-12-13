"""
gmode/verify/run_full_check.py
==============================
Physics-invariant verification suite for the g-mode engine.

Run it directly (`python -m eos.astro.gmode.verify.run_full_check`) for a pass/fail
report. Each check returns a structured result with its worst error rather than
printing, so the suite can also be called from a script or a notebook.

These are invariants the engine must satisfy on its own terms, not agreement
with any earlier implementation:

  1. background: the profile-returning TOV integration reproduces the mass and
     radius `eos.astro.tov` gets from the same table, and the metric functions join
     the exterior Schwarzschild solution at the surface;
  2. gravity: g = nu'/2, the identity that lets nu be obtained by quadrature
     from the pressure profile instead of by integrating another ODE;
  3. the null test: an equation of state with a single sound speed has N^2 = 0
     and supports no composition g-mode. This is the sharpest available check
     that the solver finds buoyancy modes and not numerical artefacts;
  4. spectrum ordering: g1 > g2 > ..., the whole g-branch below the f-mode, and
     the f-mode of a 1.4 M_sun star near 2 kHz;
  5. eigenfunction: xi_r regular at the centre and carrying exactly one node
     for the fundamental g-mode;
  6. convective stability of the shipped sound speeds: c_ad > c_eq at every
     density, so N^2 >= 0. This fails loudly if the two sound speeds are
     computed for different fluids (leptons in one and not the other);
  7. finite rates: the dynamical sound speed interpolates between the frozen
     and equilibrium limits, dissipates only positively, and peaks at
     gamma = omega;
  8. reaction rates: the beta-equilibration rate reaches a 1 kHz oscillation
     frequency at a few MeV and is nearly density-independent for DD2, which is
     what the Fermi-surface Urca rates predict.

Why this suite may import a model, when the package it checks may not
---------------------------------------------------------------------
`eos.astro.gmode` itself imports no model: it consumes an
`eos.general.sound_speeds.EOSTable_for_gmode` and nothing else (CLAUDE.md
section 1). This file does import `eos.dd2`, and the exemption is the one
section 1 grants a `verify/` suite -- read as applying to the direction that
is safe.

The two directions are not symmetric. A MODEL importing `astro/` is the cycle
the rule exists to prevent, and section 1 gives that half no carve-out: not in
a solver, not in a `table.py`, not in a `verify/`. An ASTRO suite importing a
model creates no cycle, because `astro/` already sits above the models; and the
carve-out's own justification -- "a suite is not on the path an inference
sampler imports, which is what the layering rule protects" -- is a statement
about suites, not about which layer the suite belongs to. It holds here word
for word.

The exemption is used narrowly. Checks 1-4 and 7 are model-free and run
without DD2 at all. Only the checks that need matter with a composition
gradient reach for one, and `include_dd2=False` turns them off.

`dd2_table` below is the worked example of the producer side of the contract.
It belongs in `eos.dd2`, as `eos_response(frozen='composition')` with the
neutralising leptons included; it sits here until that lands, and the tests
import it from here so there is one copy rather than two.
"""
from dataclasses import dataclass, field

import numpy as np

from eos.dd2 import Parameters, SpeciesFlags
from eos.dd2.responses import sound_speed_eq
from eos.dd2.solver import sweep, solve_beta_eq_neutrinoless, solve_composition
from eos.general.state import EOSTable_for_TOV
from eos.general.sound_speeds import EOSTable_for_gmode, sound_speed_frozen
from eos.general.thermodynamics_leptons import neutralizing_leptons
from eos.astro.tov.solver import solve_tov_single, _create_interpolators
from eos.astro.gmode.background import build_background, with_crust
from eos.astro.gmode.cowling import mode_spectrum, solve_gmode
from eos.astro.gmode.sound_speeds import cs2_dynamical
from eos.astro.gmode.rates import equilibration_rate, susceptibility_A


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
        lines = [f"gmode run_full_check: "
                 f"{'PASS' if self.all_passed else 'FAIL'}"]
        for r in self.results:
            tag = "ok " if r.passed else "FAIL"
            lines.append(f"  [{tag}] {r.name:24s} "
                         f"max_err={r.max_error:.2e}  {r.detail}")
        return "\n".join(lines)


def _polytrope():
    """A Gamma = 2 polytrope: a real star with no composition at all."""
    eps = np.logspace(np.log10(0.5), np.log10(4000.0), 1500)
    P = 2.0e-4 * eps**2
    return EOSTable_for_TOV(P=P, epsilon=eps, nB=eps / 939.0), np.gradient(P, eps)


def _check_background_vs_tov():
    eos, cs2 = _polytrope()
    bg = build_background(eos, cs2, cs2, e_c=900.0, n_points=400)
    P_of_e, e_of_P, n_of_P = _create_interpolators(eos)
    ref = solve_tov_single(900.0, eos, P_of_e, e_of_P, n_of_P,
                           compute_baryonic=False, compute_tidal=False)
    err = max(abs(bg.M_msun - ref.M) / ref.M, abs(bg.R - ref.R) / ref.R)
    return CheckResult("background vs eos.astro.tov", err < 1e-3, err,
                       f"M={bg.M_msun:.4f} vs {ref.M:.4f}, "
                       f"R={bg.R:.3f} vs {ref.R:.3f} km")


def _check_metric():
    eos, cs2 = _polytrope()
    bg = build_background(eos, cs2, cs2, e_c=900.0, n_points=800)
    M, R = bg.M, bg.R
    e_nu_err = abs(bg.e_nu[-1] - (1.0 - 2.0 * M / R))
    e_lam_err = abs(bg.e_lam[-1] - 1.0 / (1.0 - 2.0 * M / R))
    nu = np.log(bg.e_nu)
    sl = slice(5, -5)
    g_err = np.max(np.abs(bg.g[sl] - 0.5 * np.gradient(nu, bg.r)[sl])) \
        / np.max(bg.g)
    err = max(e_nu_err, e_lam_err, g_err)
    return CheckResult("metric and gravity", err < 5e-3, err,
                       f"exterior match {max(e_nu_err, e_lam_err):.1e}, "
                       f"g vs nu'/2 {g_err:.1e}")


def _check_null_test():
    """One sound speed => N^2 == 0 => no g-mode, only the f-mode."""
    eos, cs2 = _polytrope()
    bg = build_background(eos, cs2, cs2, M_target=1.4, n_points=400)
    modes = mode_spectrum(bg, nu_min=60.0, nu_max=3000.0, n_scan=90)
    labels = [m.label for m in modes]
    n2_max = float(np.max(np.abs(bg.N2)))
    f_ok = len(modes) == 1 and labels == ["f"] and 1800 < modes[0].nu_hz < 2700
    return CheckResult("null test (N^2 = 0)", f_ok and n2_max == 0.0, n2_max,
                       f"modes={labels}, "
                       f"f={modes[0].nu_hz:.0f} Hz" if modes else "no modes")


def dd2_frozen_cs2(par, n_B, Y_p, T=0.0, muons=True, leptons=True,
                   rel_dn=1e-3):
    """Frozen c_s^2 of charge-neutral nucleonic DD2 matter, leptons included.

    Frozen means fixed Y_p, hence fixed lepton fractions too: the star is
    compressed faster than the Urca processes can convert neutrons to protons.

    `leptons=True` is the physically right choice for stellar matter and the
    reason this is not simply `eos.dd2.responses.sound_speed_adiabatic`, which
    is deliberately leptonless, being a probe of the nucleonic sector alone.
    `eos.dd2.responses.sound_speed_eq` follows the beta-equilibrium sequence
    *with* leptons, so differencing the two would compare different fluids --
    and since the lepton contribution to c_s is a few per cent, comparable to
    the whole c_s^2 - c_e^2 signal that drives the g-mode, the mismatch would
    be a leading-order error in N^2 rather than a refinement. Check 6 below
    exists to catch exactly that. `leptons=False` reproduces
    `sound_speed_adiabatic`.
    """
    def compressed_state(scale):
        n = n_B * scale
        n_p = Y_p * n
        pt = solve_composition(par, n - n_p, n_p, T=T, check_consistency=False)
        P, eps = pt.P, pt.eps
        if leptons:
            _mu_e, e_blk, mu_blk = neutralizing_leptons(
                n_p, T, include_muons=muons)
            P += e_blk.P + mu_blk.P
            eps += e_blk.e + mu_blk.e
        return P, eps

    return sound_speed_frozen(compressed_state, rel_dn=rel_dn)


def dd2_table(par, flags, n_lo=0.08, n_hi=1.2, n_points=110):
    """Cold DD2 npemu matter as an `EOSTable_for_gmode`.

    The producer side of the contract, worked out for the one model whose
    `eos_response` implements a composition freeze. Returns
    `(table, n_B, Y_p)`; `n_B` and `Y_p` come back because the reaction rates
    need the composition the table itself does not carry.
    """
    grid = np.geomspace(n_lo, n_hi, n_points)
    pts = sweep(par, grid, flags, T=0.0,
                stop_at_boundary=True)
    P = np.array([p.P for p in pts])
    eps = np.array([p.eps for p in pts])
    n_B = np.array([p.n_B for p in pts])
    Y_p = np.array([p.matter.Y("p") for p in pts])
    c_eq = np.array([sound_speed_eq(par, n, flags, T=0.0) for n in n_B])
    c_ad = np.array([dd2_frozen_cs2(par, n, y, muons=flags.muons)
                     for n, y in zip(n_B, Y_p)])
    return (EOSTable_for_gmode(P=P, epsilon=eps, nB=n_B,
                               cs2_equilibrium=c_eq, cs2_frozen=c_ad),
            n_B, Y_p)


def dd2_equilibration_rate(par, n_B, Y_p, T, muons=True, **kw):
    """`equilibration_rate` wired to DD2: the three numbers the model owes it.

    Those are the two Dirac effective masses and the isospin susceptibility
    A = (d mu_Delta / d n_n) at fixed n_B, whose chemical imbalance
    mu_Delta = mu_n - mu_p - mu_e is what only the model can evaluate at a
    perturbed composition.
    """
    if T <= 0.0:
        return 0.0

    def mu_Delta(n_n):
        n_p = n_B - n_n
        pt = solve_composition(par, n_n, n_p, T=T, check_consistency=False)
        mu_e, _e, _m = neutralizing_leptons(n_p, T, include_muons=muons)
        return -pt.matter.mu_C - mu_e

    n_p = Y_p * n_B
    pt = solve_composition(par, n_B - n_p, n_p, T=T, check_consistency=False)
    A = susceptibility_A(mu_Delta, n_B, Y_p)
    return equilibration_rate(n_B, Y_p, T, pt.matter.m_eff_i["n"],
                              pt.matter.m_eff_i["p"], A, muons=muons,
                              m_n=par.m_n, m_p=par.m_p, **kw)


def _check_convective_stability(c_eq, c_ad):
    """c_ad > c_eq everywhere: N^2 >= 0.

    The most likely way to fail this is to pair sound speeds computed for
    different fluids -- one including the neutralising leptons and one not.
    """
    worst = float(np.min(c_ad - c_eq))
    return CheckResult("convective stability", worst > -1e-12, abs(min(worst, 0)),
                       f"min(c_ad^2 - c_eq^2) = {worst:+.2e}, "
                       f"max = {float(np.max(c_ad - c_eq)):+.2e}")


def _check_spectrum(eos):
    bg = build_background(eos, M_target=1.4, n_points=500)
    modes = mode_spectrum(bg, nu_min=60.0, nu_max=3000.0, n_scan=90)
    gmodes = [m for m in modes if m.is_gmode]
    fmode = [m for m in modes if m.label == "f"]
    if not gmodes or not fmode:
        return CheckResult("spectrum ordering", False, 1.0,
                           f"labels={[m.label for m in modes]}")
    by_order = sorted(gmodes, key=lambda m: int(m.label[1:]))
    freqs = [m.nu_hz for m in by_order]
    ordered = freqs == sorted(freqs, reverse=True)
    below = max(freqs) < fmode[0].nu_hz
    f_ok = 1500.0 < fmode[0].nu_hz < 3000.0
    return CheckResult("spectrum ordering", ordered and below and f_ok, 0.0,
                       f"g1={freqs[0]:.1f} Hz, f={fmode[0].nu_hz:.0f} Hz, "
                       f"{len(gmodes)} g-modes")


def _check_eigenfunction(eos):
    bg = build_background(eos, M_target=1.4, n_points=500)
    g1 = solve_gmode(bg, nu_min=60.0, nu_max=3000.0, n_scan=90)
    peak = np.max(np.abs(g1.xi_r))
    centre = abs(g1.xi_r[0]) / peak
    interior = g1.xi_r[1:-1]
    big = interior[np.abs(interior) > 1e-6 * peak]
    nodes = int(np.count_nonzero(np.diff(np.sign(big)) != 0))
    ok = np.all(np.isfinite(g1.xi_r)) and centre < 1e-3 and nodes == 1
    return CheckResult("g1 eigenfunction", ok, centre,
                       f"nu={g1.nu_hz:.1f} Hz, nodes={nodes}, "
                       f"xi_r(0)/peak={centre:.1e}")


def _check_dynamical_sound_speed():
    c_eq, c_ad, omega = 0.20, 0.28, 2.0 * np.pi * 300.0
    frozen = cs2_dynamical(c_eq, c_ad, 1e-8 * omega, omega)
    equil = cs2_dynamical(c_eq, c_ad, 1e8 * omega, omega)
    gam = np.logspace(-3, 3, 601) * omega
    dy = cs2_dynamical(c_eq, c_ad, gam, omega)
    peak = gam[int(np.argmax(dy.imag))] / omega
    err = max(abs(frozen.real - c_ad), abs(equil.real - c_eq),
              abs(peak - 1.0), abs(min(float(np.min(dy.imag)), 0.0)))
    return CheckResult("dynamical sound speed", err < 0.06, err,
                       f"limits ok, Im >= 0, resonance at "
                       f"gamma/omega = {peak:.2f}")


def _check_rates(par, flags):
    """gamma reaches a 1 kHz oscillation at a few MeV, flat in density."""
    from scipy.optimize import brentq
    omega = 2.0 * np.pi * 1000.0
    cross = []
    for f in (1.0, 2.0, 3.0, 5.0):
        n_B = f * 0.16
        Y_p = solve_beta_eq_neutrinoless(par, n_B, flags, T=1.0).matter.Y("p")
        cross.append(brentq(
            lambda T: dd2_equilibration_rate(par, n_B, Y_p, T) - omega,
            0.5, 20.0))
    spread = max(cross) - min(cross)
    ok = all(3.5 < T < 6.5 for T in cross) and spread < 1.0
    return CheckResult("Urca resonance T", ok, spread,
                       f"gamma=omega(1kHz) at T = "
                       f"{min(cross):.2f}-{max(cross):.2f} MeV")


def run_full_check(par=None, flags=None, include_dd2=True):
    """Run the g-mode verification suite. Returns a FullCheckReport."""
    par = par or Parameters.default()
    flags = flags or SpeciesFlags(muons=True)

    report = FullCheckReport()
    report.results.append(_check_background_vs_tov())
    report.results.append(_check_metric())
    report.results.append(_check_null_test())
    report.results.append(_check_dynamical_sound_speed())
    if include_dd2:
        core, _n, _y = dd2_table(par, flags)
        full = with_crust(core, crust="BPS", n_transition=0.08)
        report.results.append(
            _check_convective_stability(core.cs2_equilibrium, core.cs2_frozen))
        report.results.append(_check_spectrum(full))
        report.results.append(_check_eigenfunction(full))
        report.results.append(_check_rates(par, flags))
    return report


if __name__ == "__main__":
    import sys

    report = run_full_check()
    print(report)
    sys.exit(0 if report.all_passed else 1)
