"""The fixed-potential entry points: `point_from_mu`, `line_from_mu`, the
analytic Jacobian of the fixed-potential restriction, and the derivatives.

(a) the fast backend reproduces the reference one, every pattern;
(b) the MUSES NJL module anchors (Zenodo 10.5281/zenodo.18249033, v1.0.0,
    RG-NJL1, RG_scheme analytic, colour neutral, no leptons, T = 10 MeV,
    mu_S = 0, mu_Q = mu_C = -240 MeV; their Omega is -P);
(c) the multi-pattern comparison picks d-s pairing where it wins;
(d) a warm-started line point is the cold point of the same branch;
(e) every model number is a free input, and the vacuum follows its own six;
(f) the analytic Jacobian against a central difference of the REFERENCE
    residual, at converged in-layout points of every pattern x vector form x
    T in {0, 10, 50} MeV;
(g) a warm (newton_only) solve that stalls just above the gate is polished;
(h) CFL at the lower edge of its band: the narrow crossing pair of the
    gapless onset breaks the quadrature, a warm solve in the band is
    carried along the rotated charge, a warm step onto the gapless branch
    reaches the cold state, and one to within 1e-5 MeV of the onset
    converges held gapless;
and the derivatives: the Hessian of P is symmetric (Maxwell) and chi agrees
with re-solved differences.
"""
from dataclasses import replace

import numpy as np
import pytest

from eos.njl import (ALL_PATTERNS, Parameters, SpeciesFlags, line_from_mu,
                     point_from_mu, vacuum_solution)
from eos.njl.thermodynamics import (internal_rows, internal_solve,
                                    internal_unknowns, state_from, unpack)

jacobian = pytest.importorskip("eos.njl.backends.jacobian")

RG_NJL1 = Parameters.named("rg_njl1")
GLUON = replace(RG_NJL1, vector_form="gluon_exchange", G_V0_over_GS=0.7,
                M_g=500.0)

#: A point of each pattern where it converges in its own layout on both
#: backends, as (mu_B, mu_C) [MeV] at T = 10 MeV.
IN_LAYOUT = {"unpaired": (1200.0, -60.0), "2SC": (1800.0, -60.0),
             "uSC": (1800.0, -60.0), "dSC": (1800.0, -60.0),
             "CFL": (1500.0, -60.0), "2SC_ds": (1800.0, -240.0),
             "2SC_us": (1800.0, 60.0), "sSC": (1800.0, -120.0)}


def _relative(a, b, scale):
    return abs(a - b) / max(abs(b), abs(scale))


# --------------------------------------------------------------------------
# (a) fast against reference
# --------------------------------------------------------------------------
@pytest.mark.parametrize("pattern", ALL_PATTERNS)
def test_fast_reproduces_reference(pattern):
    """P, n_B, n_C and s to 1e-9: n_C is judged against n_B and P against eps
    (a CFL state has n_C = 0 and a relative error of zero is undefined)."""
    mu_B, mu_C = IN_LAYOUT[pattern]
    ref, fast = (point_from_mu(RG_NJL1, pattern, mu_B=mu_B, mu_C=mu_C, T=10.0,
                               backend=b).candidates[pattern]
                 for b in ("reference", "fast"))
    assert ref.converged and fast.converged
    assert ref.pattern_realised == fast.pattern_realised == pattern
    assert _relative(fast.P, ref.P, ref.eps) < 1e-9
    for name in ("n_B", "n_C", "s"):
        assert _relative(getattr(fast, name), getattr(ref, name),
                         ref.n_B) < 1e-9, name


# --------------------------------------------------------------------------
# (b) the MUSES anchors
# --------------------------------------------------------------------------
#: (pattern, mu_B) -> (P [MeV/fm^3], gap index, gap [MeV], M_s [MeV]),
#: MUSES v1.0.0 at the conditions of the module docstring.
MUSES = {("2SC_ds", 1800.0): (633.683, 0, 302.750, 178.423),
         ("2SC_ds", 1500.0): (305.473, 0, 278.138, 225.295),
         ("2SC", 1800.0): (510.652, 2, 286.515, 307.706),
         ("2SC", 1500.0): (244.014, 2, 271.681, 449.948)}


@pytest.mark.parametrize("pattern,mu_B", sorted(MUSES))
def test_muses_gap_and_strange_mass(pattern, mu_B):
    P, eta, gap, M_s = MUSES[(pattern, mu_B)]
    c = point_from_mu(RG_NJL1, pattern, mu_B=mu_B, mu_C=-240.0,
                      T=10.0).candidates[pattern]
    assert c.converged and c.pattern_realised == pattern
    assert c.Delta[eta] == pytest.approx(gap, abs=0.1)
    assert c.M[2] == pytest.approx(M_s, abs=0.1)


@pytest.mark.parametrize("pattern,mu_B", [
    ("2SC_ds", 1800.0), ("2SC_ds", 1500.0), ("2SC", 1800.0),
    pytest.param("2SC", 1500.0, marks=pytest.mark.xfail(
        strict=True,
        reason="4.0e-4 in P: the s quarks sit just below threshold there "
               "(M_s = 450 MeV); open, see the rewrite report")),
])
def test_muses_pressure(pattern, mu_B):
    P = MUSES[(pattern, mu_B)][0]
    c = point_from_mu(RG_NJL1, pattern, mu_B=mu_B, mu_C=-240.0,
                      T=10.0).candidates[pattern]
    assert c.converged
    assert c.P == pytest.approx(P, rel=1e-4)


# --------------------------------------------------------------------------
# (c) the comparison
# --------------------------------------------------------------------------
def test_ds_pairing_wins_at_large_negative_charge_potential():
    result = point_from_mu(RG_NJL1, ("2SC", "2SC_ds", "CFL"), mu_B=1800.0,
                           mu_C=-240.0, T=10.0)
    assert set(result.candidates) == {"2SC", "2SC_ds", "CFL"}
    assert result.ground_state == "2SC_ds"
    assert result.winner is result.candidates["2SC_ds"]
    converged = [c for c in result.candidates.values() if c.converged]
    assert result.winner.P == max(c.P for c in converged)
    # the CFL layout has no root here: present, not converged, and the
    # comparison says it was incomplete
    assert result.complete == all(c.converged
                                  for c in result.candidates.values())


def test_a_collapsed_candidate_counts_under_its_realised_name():
    """sSC at mu_C = -240 MeV collapses onto the d-s state: it is compared as
    2SC_ds, counted once, and hands no seed forward."""
    result = point_from_mu(RG_NJL1, ("2SC_ds", "sSC"), mu_B=1500.0,
                           mu_C=-240.0, T=10.0)
    collapsed = result.candidates["sSC"]
    assert collapsed.converged and collapsed.pattern_realised == "2SC_ds"
    assert result.ground_state == "2SC_ds"
    assert result.winner.pattern == "2SC_ds"
    assert result.ties == ()
    assert set(result.warm) == {"2SC_ds"}


def test_malformed_calls_raise():
    with pytest.raises(ValueError, match="unknown patterns"):
        point_from_mu(RG_NJL1, "CLF", mu_B=1500.0)
    with pytest.raises(ValueError, match="T must be"):
        point_from_mu(RG_NJL1, "2SC", mu_B=1500.0, T=-1.0)
    with pytest.raises(TypeError, match="scalar"):
        point_from_mu(RG_NJL1, "2SC", mu_B=np.array([1500.0, 1600.0]))
    with pytest.raises(ValueError, match="free"):
        point_from_mu(RG_NJL1, "free", mu_B=1500.0)
    with pytest.raises(ValueError, match="two_flavour"):
        point_from_mu(RG_NJL1, "CFL", mu_B=1500.0,
                      species=SpeciesFlags(csc=True, two_flavour=True))
    with pytest.raises(ValueError, match="leptons|muons"):
        point_from_mu(RG_NJL1, "2SC", mu_B=1500.0,
                      species=SpeciesFlags(csc=True, muons=True))


def test_a_barrier_root_is_replaced_by_the_stable_one():
    """From the cold uSC seed at (1800, -60, 10) MeV a Newton run reaches a
    MAXIMUM of Omega in the gaps (P = 524.061); the fast solve rejects it and
    returns the stable root the reference backend reaches."""
    vac = vacuum_solution(RG_NJL1)
    fast = internal_solve(RG_NJL1, "uSC", 1800.0, -60.0, 0.0, 10.0, vac=vac,
                          backend="fast")
    ref = internal_solve(RG_NJL1, "uSC", 1800.0, -60.0, 0.0, 10.0, vac=vac,
                         backend="reference")
    assert fast.converged and fast.stable_in_gaps is True
    assert fast.state.P == pytest.approx(ref.state.P, rel=1e-9)


def test_a_warm_solve_stalled_by_the_colour_potential_is_polished():
    """2SC at (eta_D, eta_V, eta_V8) = (0.5, 0.08, 0), T = 0, near
    (mu_B, mu_C) = (1513.3, 17.09) MeV. The gap leaves mu_3 all but
    undetermined (it is zero by red-green symmetry), so a warm seed carrying
    mu_3 = -4.8e-9 MeV from an earlier solve makes the newton_only run stall
    at 1.2e-10, just above the gate; the polish finishes it on the cold
    root. Without it a mixed-phase sweep reads 'no root' here at every step."""
    par = Parameters(eta_D=0.5, eta_V=0.08, eta_V8=0.0)
    vac = vacuum_solution(par)
    mu_B, mu_C = 1513.3012611978638, 17.0909882398023
    seed = internal_solve(par, "2SC", mu_B, mu_C, 0.0, 0.0, vac=vac,
                          backend="fast").x.copy()
    seed[internal_unknowns(par, "2SC").index("mu_3")] = -4.8e-9
    for shift in (0.01, 0.015, -0.015, 0.1, 1.0):
        warm = internal_solve(par, "2SC", mu_B + shift, mu_C, 0.0, 0.0,
                              x0=seed, vac=vac, backend="fast", rescue=False)
        cold = internal_solve(par, "2SC", mu_B + shift, mu_C, 0.0, 0.0,
                              vac=vac, backend="fast")
        assert warm.converged and warm.stable_in_gaps is True
        assert warm.state.P == pytest.approx(cold.state.P, rel=1e-10)


def test_two_gap_states_near_zero_temperature_are_not_judged():
    c = point_from_mu(RG_NJL1, "uSC", mu_B=1800.0, mu_C=-60.0, T=0.0,
                      derivatives=True).candidates["uSC"]
    assert c.converged and c.pattern_realised == "uSC"
    assert c.stable_in_gaps is None
    assert c.derivatives.method["chi"] == "re-solved central differences"


def test_a_mode_below_threshold_is_integrated_on_geometric_panels():
    """At T > 0 a mode below threshold has no Fermi momentum to break at;
    under Lambda_UV = 10 Lambda its thermal tail needs the geometric panels
    of `medium_rule`. Against 128 nodes on the same panels they agree to
    round-off, where one 24-node panel over [0, Lambda_UV] is off by
    percents."""
    from eos.general.fermi_integrals import kinetic_thermo, panel_nodes
    from eos.njl.thermodynamics import medium_rule
    mu, m, T = 446.16, 450.03, 10.0
    k_max = RG_NJL1.Lambda_medium
    shipped = kinetic_thermo(mu, m, T, k_max,
                             quadrature=medium_rule(RG_NJL1, mu, m, T))
    fine = kinetic_thermo(mu, m, T, k_max,
                          quadrature=panel_nodes([], T, k_max, 128, 2.0))
    single = kinetic_thermo(mu, m, T, k_max,
                            quadrature=panel_nodes([], T, k_max))
    assert shipped.n == pytest.approx(fine.n, rel=1e-12)
    assert shipped.P == pytest.approx(fine.P, rel=1e-12)
    assert abs(single.n / fine.n - 1.0) > 1e-2


# --------------------------------------------------------------------------
# (d) a line point is the cold point of its branch
# --------------------------------------------------------------------------
def test_a_line_point_equals_a_cold_point():
    line = line_from_mu(RG_NJL1, "2SC", mu_B=np.array([1820.0, 1800.0]),
                        mu_C=-60.0, T=10.0)
    warm = line[1].candidates["2SC"]
    cold = point_from_mu(RG_NJL1, "2SC", mu_B=1800.0, mu_C=-60.0,
                         T=10.0).candidates["2SC"]
    assert warm.converged and cold.converged
    assert warm.pattern_realised == cold.pattern_realised == "2SC"
    for name in ("P", "eps", "s", "n_B", "n_C", "n_S"):
        assert _relative(getattr(warm, name), getattr(cold, name),
                         cold.n_B if name in ("s", "n_C", "n_S")
                         else cold.eps) < 1e-9, name
    for name in ("M", "Delta"):
        assert np.allclose(getattr(warm, name), getattr(cold, name),
                           rtol=0.0, atol=1e-6)
    # the warm point took far fewer residuals than the cold one
    assert warm.n_residual_calls < cold.n_residual_calls


def test_stop_at_failure_stops_that_pattern_only():
    line = line_from_mu(RG_NJL1, ("2SC_ds", "CFL"),
                        mu_B=np.array([1800.0, 1780.0]), mu_C=-240.0,
                        T=10.0, stop_at_failure=True)
    assert not line[0].candidates["CFL"].converged
    assert line[1].candidates["CFL"].n_residual_calls == 0
    assert line[1].candidates["2SC_ds"].converged
    assert not line[1].complete


# --------------------------------------------------------------------------
# (e) every model number is a free input
# --------------------------------------------------------------------------
def test_a_non_published_set_solves_and_differs():
    par = replace(Parameters.named("rkh"), eta_D=0.8, vector_form=
                  "gluon_exchange", G_V0_over_GS=0.5, M_g=300.0, m_s=150.0)
    free = point_from_mu(par, "2SC", mu_B=1500.0, mu_C=-60.0,
                         T=10.0).candidates["2SC"]
    published = point_from_mu(RG_NJL1, "2SC", mu_B=1500.0, mu_C=-60.0,
                              T=10.0).candidates["2SC"]
    assert free.converged and published.converged
    assert abs(free.P / published.P - 1.0) > 1e-2
    assert abs(free.Delta[2] - published.Delta[2]) > 1.0


@pytest.mark.parametrize("field,value", [
    ("Lambda", 610.0), ("GS_Lambda2", 1.9), ("K_Lambda5", 12.0),
    ("m_u", 5.6), ("m_d", 5.4), ("m_s", 150.0)])
def test_every_vacuum_field_moves_the_vacuum(field, value):
    base = vacuum_solution(RG_NJL1)
    moved = vacuum_solution(replace(RG_NJL1, **{field: value}))
    assert np.max(np.abs(moved.M - base.M)) > 1e-6


def test_the_vacuum_is_shared_across_couplings_it_does_not_depend_on():
    base = vacuum_solution(RG_NJL1)
    assert vacuum_solution(replace(RG_NJL1, eta_D=0.9, eta_V=0.2)) is base


@pytest.mark.parametrize("change", [
    dict(vector_form="magic"), dict(lambda_UV=0.5), dict(Lambda=-1.0),
    dict(eta_D=-0.1), dict(M_g=0.0), dict(m_s=float("nan"))])
def test_an_invalid_set_raises_when_built(change):
    with pytest.raises(ValueError):
        replace(RG_NJL1, **change)


def test_infinite_gluon_mass_is_the_constant_form():
    gluon = replace(RG_NJL1, vector_form="gluon_exchange", G_V0_over_GS=0.7,
                    M_g=float("inf"))
    a, b = (point_from_mu(p, "2SC", mu_B=1500.0, mu_C=-60.0,
                          T=10.0).candidates["2SC"] for p in (RG_NJL1, gluon))
    assert a.converged and b.converged
    assert b.P == pytest.approx(a.P, rel=1e-12)


# --------------------------------------------------------------------------
# (f) the analytic Jacobian of the fixed-potential restriction
# --------------------------------------------------------------------------
#: In-layout converged points, (mu_B, mu_C) [MeV] per temperature.
PARITY = {
    "constant": {
        "unpaired": {0.0: (1200.0, -60.0), 10.0: (1200.0, -60.0),
                     50.0: (1200.0, -60.0)},
        "2SC": {0.0: (1800.0, -60.0), 10.0: (1800.0, -60.0),
                50.0: (1800.0, -60.0)},
        "uSC": {0.0: (1800.0, -60.0), 10.0: (1800.0, -60.0),
                50.0: (2400.0, -60.0)},
        "dSC": {0.0: (1800.0, -60.0), 10.0: (1800.0, -60.0),
                50.0: (1800.0, -120.0)},
        "CFL": {0.0: (1500.0, -60.0), 10.0: (1500.0, -60.0),
                50.0: (1800.0, 0.0)},
        "2SC_ds": {0.0: (1800.0, -240.0), 10.0: (1800.0, -240.0),
                   50.0: (1800.0, -240.0)},
        "2SC_us": {0.0: (1800.0, 60.0), 10.0: (1800.0, 60.0),
                   50.0: (1800.0, 60.0)},
        "sSC": {0.0: (1800.0, -120.0), 10.0: (1800.0, -120.0),
                50.0: (1800.0, -120.0)},
    },
    "gluon_exchange": {
        "unpaired": {0.0: (1200.0, -60.0), 10.0: (1200.0, -60.0),
                     50.0: (1200.0, -60.0)},
        "2SC": {0.0: (1800.0, -60.0), 10.0: (1800.0, -60.0),
                50.0: (1800.0, -60.0)},
        "uSC": {0.0: (1800.0, -60.0), 10.0: (1800.0, 60.0),
                50.0: (2400.0, -60.0)},
        "dSC": {0.0: (1800.0, -60.0), 10.0: (1800.0, -60.0),
                50.0: (2400.0, 60.0)},
        "CFL": {0.0: (1500.0, -60.0), 10.0: (1500.0, -60.0),
                50.0: (1500.0, -60.0)},
        "2SC_ds": {0.0: (1800.0, -240.0), 10.0: (1800.0, -240.0),
                   50.0: (1800.0, -240.0)},
        "2SC_us": {0.0: (1800.0, 60.0), 10.0: (1800.0, 60.0),
                   50.0: (1800.0, 60.0)},
        "sSC": {0.0: (1800.0, -120.0), 10.0: (1800.0, -120.0),
                50.0: (2100.0, -60.0)},
    },
}

#: The row-normalised tolerance of the Jacobian parity check in
#: `eos/njl/verify/run_full_check.py`: what central differences of a
#: three-pass RG quadrature reach, not what the Jacobian reaches.
JACOBIAN_TOL = 1e-5


def jacobian_parity(par, pattern, mu_B, mu_C, T):
    """Row-normalised max |J_analytic - J_fd| at the converged point."""
    vac = vacuum_solution(par)
    sol = internal_solve(par, pattern, mu_B, mu_C, 0.0, T, vac=vac,
                         backend="fast")
    assert sol.converged
    names = internal_unknowns(par, pattern)
    held = {"mu_B": mu_B, "mu_C": mu_C, "mu_S": 0.0}

    def rows(x, backend):
        st = state_from(par, unpack(x, names, held), T, vac, pattern,
                        backend=backend)
        return np.array(internal_rows(st, names))

    x = sol.x
    J = jacobian.internal_jacobian(par, sol.state, names)
    F = np.zeros_like(J)
    for i in range(len(x)):
        # The step has a 10 MeV floor: at a 2SC state mu_3 = 0 and the colour
        # row is nearly flat, and a 1e-4 MeV step there measures round-off
        # (2.2e-5 at (1800, -60, 10) MeV against 2.0e-6 with the floor).
        h = 1e-4 * max(abs(x[i]), 10.0)
        up, dn = x.copy(), x.copy()
        up[i] += h
        dn[i] -= h
        F[:, i] = (rows(up, "reference") - rows(dn, "reference")) / (2 * h)
    scale = np.abs(F).max(axis=1) + 1e-300
    alive = np.abs(F).max(axis=1) > 1e-6 * np.abs(F).max()
    return float((np.abs(J - F) / scale[:, None])[alive].max())


#: The known limitation of (f), recorded rather than hidden (strict, so a
#: fix shows up): at T = 0 the uSC, dSC and sSC states carry a quasiparticle
#: branch that touches zero without crossing it, and the analytic Jacobian
#: does not resolve it (`eos.njl.thermodynamics.TOUCHING_BELOW_T`, which says
#: what is measured and what the code does about it). Parity 0.43-0.72 at
#: T = 0; refining the pairing rule to 96 nodes does not move it.
T0_TOUCHING = {("uSC", 0.0), ("dSC", 0.0), ("sSC", 0.0)}


@pytest.mark.slow
@pytest.mark.parametrize("form", sorted(PARITY))
@pytest.mark.parametrize("pattern", ALL_PATTERNS)
@pytest.mark.parametrize("T", [0.0, 10.0, 50.0])
def test_fixed_potential_jacobian_parity(form, pattern, T, request):
    if (pattern, T) in T0_TOUCHING:
        request.applymarker(pytest.mark.xfail(
            strict=True, reason="branch touching zero at T = 0; see "
                                "T0_TOUCHING"))
    par = RG_NJL1 if form == "constant" else GLUON
    mu_B, mu_C = PARITY[form][pattern][T]
    assert jacobian_parity(par, pattern, mu_B, mu_C, T) < JACOBIAN_TOL


# --------------------------------------------------------------------------
# the derivatives
# --------------------------------------------------------------------------
@pytest.mark.parametrize("pattern,mu_B,mu_C,T", [
    ("2SC", 1500.0, -60.0, 10.0), ("CFL", 1500.0, -60.0, 10.0),
    ("2SC_ds", 1800.0, -240.0, 10.0), ("unpaired", 1200.0, -60.0, 50.0)])
def test_the_hessian_is_symmetric_and_matches_resolved_differences(
        pattern, mu_B, mu_C, T):
    c = point_from_mu(RG_NJL1, pattern, mu_B=mu_B, mu_C=mu_C, T=T,
                      derivatives=True).candidates[pattern]
    d = c.derivatives
    assert c.converged and d.converged
    assert d.maxwell_asymmetry < 1e-6
    vac = vacuum_solution(RG_NJL1)
    h = 0.05
    for j in range(3):
        step = np.zeros(3)
        step[j] = h
        n = []
        for sign in (1.0, -1.0):
            st = internal_solve(RG_NJL1, pattern, mu_B + sign * step[0],
                                mu_C + sign * step[1], sign * step[2], T,
                                x0=c.x, vac=vac, backend="fast").state
            n.append(np.array([st.n_B, st.n_C, st.n_S]))
        column = (n[0] - n[1]) / (2 * h)
        assert np.max(np.abs(d.chi[:, j] - column)) < 1e-5 * np.max(
            np.abs(d.chi))


def test_chi_ignores_the_undetermined_colour_potential_of_2SC():
    """2SC at (eta_D, eta_V, eta_V8) = (1.475, 0.80, 0), T = 0, at the
    neutral beta-equilibrium point of n_B = 0.49 fm^-3. Under the gap mu_3 is
    undetermined (zero by red-green symmetry): the field Jacobian has a
    singular value 1e-16 of its largest. A state carrying mu_3 = 1e-8 MeV
    from a warm start is the same state, but solving the implicit-function
    system exactly amplified that symmetry breaking into chi: chi_BB moved by
    6% (7.448e-4 -> 7.019e-4 fm^-3 MeV^-1), and the sound speed of a
    mixed-phase table with it. The undetermined direction is dropped, as in
    the Newton step (NEWTON_RCOND)."""
    from eos.njl.responses import derivatives_from_mu
    par = Parameters(eta_D=1.475, eta_V=0.80, eta_V8=0.0)
    vac = vacuum_solution(par)
    mu_B, mu_C = 1284.7214, -230.3082
    cold = internal_solve(par, "2SC", mu_B, mu_C, 0.0, 0.0, vac=vac, backend="fast")
    assert cold.converged

    def chi(sol):
        d = derivatives_from_mu(par, "2SC", sol.x, mu_B, mu_C, 0.0, 0.0, vac,
                                backend="fast", state=sol.state, temperature=False)
        assert d.converged
        return d.chi

    reference = chi(cold)
    i3 = internal_unknowns(par, "2SC").index("mu_3")
    # the error was erratic in mu_3 (round-off in a singular solve): the
    # seeds 3e-9 and 1e-8 above the cold root gave 5e-5 and 6% in chi_BB
    for offset in (1e-9, 3e-9, 1e-8, 3e-8):
        seed = cold.x.copy()
        seed[i3] += offset
        warm = internal_solve(par, "2SC", mu_B, mu_C, 0.0, 0.0, x0=seed, vac=vac,
                              backend="fast", rescue=False)
        assert warm.converged
        assert np.max(np.abs(chi(warm) - reference)) < 1e-8 * np.max(np.abs(reference))



# --- CFL at the lower edge of its insulating band ----------------------------
#: (eta_D, eta_V, eta_V8) = (1.475, 0.75, 0) at mu_B = 1361.5 MeV, T = 0: the
#: gapped CFL band ends below at mu_C = -195.87, where a quasiparticle branch
#: dips through zero and n_C opens like a square root (-0.0021 fm^-3 at
#: -195.90, -0.0134 at -196.00). The C1 case of maxwell-to-gibbs mixes 2SC with
#: CFL right there (n_B = 0.60-0.62 fm^-3 in beta equilibrium).
CFL_EDGE = Parameters(eta_D=1.475, eta_V=0.75, eta_V8=0.0)
CFL_EDGE_MU_B = 1361.5


def _cfl(mu_C, x0=None, rescue=True):
    return internal_solve(CFL_EDGE, "CFL", CFL_EDGE_MU_B, mu_C, 0.0, 0.0, x0=x0,
                          vac=vacuum_solution(CFL_EDGE), backend="fast",
                          rescue=rescue)


def test_a_crossing_pair_narrower_than_the_scan_is_a_breakpoint():
    """Just past the onset the blocking region is ~1 MeV wide in momentum,
    narrower than the refined crossing scan (3.7 MeV): its two crossings,
    found only as a branch dipping through zero, must break the quadrature,
    or the colour rows carry a step of 2e-3 across the root. The mu_3 row is
    then continuous and monotone through it."""
    sol = _cfl(-195.9)
    assert sol.converged and sol.state.gapless
    assert len(sol.state.pair_crossings) == 4
    assert sol.state.n_C == pytest.approx(-0.002086, rel=1e-3)
    names = internal_unknowns(CFL_EDGE, "CFL")
    k = names.index("mu_3")
    held = {"mu_B": CFL_EDGE_MU_B, "mu_C": -195.9, "mu_S": 0.0}
    row = []
    for t in (-2e-3, -1e-3, 0.0, 1e-3, 2e-3):
        x = sol.x.copy()
        x[k] += t
        st = state_from(CFL_EDGE, unpack(x, names, held), 0.0,
                        vacuum_solution(CFL_EDGE), "CFL", False, "fast", None)
        row.append(internal_rows(st, names)[k])
    steps = np.diff(row)
    assert np.all(steps > 0.0)
    assert steps.max() < 2.0 * steps.min()


@pytest.mark.parametrize("jump", [0.06, 10.0, 40.0])
def test_a_warm_cfl_solve_in_the_band_is_carried_along_the_rotated_charge(jump):
    """A gapped CFL root does not respond to the rotated charge, so a root at
    one mu_C moved by (d mu_3, d mu_8) = -(t, t/2) is the root at mu_C + t.
    From the unmoved vector Newton halved its residual per step and stopped
    at 1.1e-10 against the 1e-10 gate, for any t."""
    seed = _cfl(-150.0)
    warm = _cfl(-150.0 - jump, x0=seed.x, rescue=False)
    assert warm.converged
    assert warm.n_residual <= 4
    cold = _cfl(-150.0 - jump)
    # two roots each within the 1e-10 gate agree in P to ~1e-9
    assert warm.state.P == pytest.approx(cold.state.P, rel=1e-8)


@pytest.mark.parametrize("target", [-195.9, -196.0, -196.25])
def test_a_warm_cfl_step_from_the_band_onto_the_gapless_branch(target):
    """From the band a step onto the gapless branch just past its onset
    oscillates across the onset (no crossing on one side, four on the other)
    and failed every rung; it is reached from deeper in the gapless family,
    and lands on the cold state."""
    seed = _cfl(-195.5)
    warm = _cfl(target, x0=seed.x, rescue=False)
    cold = _cfl(target)
    assert warm.converged and cold.converged
    assert warm.state.n_C == pytest.approx(cold.state.n_C, rel=1e-6)
    assert warm.state.P == pytest.approx(cold.state.P, rel=1e-8)


@pytest.mark.parametrize("eps", [1e-4, 1e-5])
@pytest.mark.parametrize("seed_at", ["gapless", "band"])
def test_a_warm_cfl_step_to_within_a_hair_of_the_onset(eps, seed_at):
    """eps MeV below the onset n_C opens linearly, but the blocking branch
    dips below zero by only ~eps^2 and the crossing terms of the Jacobian grow
    like 1/eps: an iterate that steps across the onset loses them, and a warm
    run from 1e-3 MeV below or from the band failed at every eps here. Held
    gapless it converges, on the line n_C = slope * eps."""
    band = _cfl(-195.5)
    names = internal_unknowns(CFL_EDGE, "CFL")
    onset = -band.x[names.index("Delta_3")]
    near = _cfl(onset - 1e-3, x0=_cfl(onset - 0.5).x, rescue=False)
    seed = near if seed_at == "gapless" else band
    warm = _cfl(onset - eps, x0=seed.x, rescue=False)
    assert warm.converged
    assert warm.state.n_C / eps == pytest.approx(near.state.n_C / 1e-3, rel=0.05)
