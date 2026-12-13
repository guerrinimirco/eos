"""
M8 gate: NMP inverter (from_nmp cascade + feasibility flags).

Gate: from_nmp(DD2 NMPs) recovers the §2.1 couplings < 1e-3;
round-trip idempotent. Inversion is seeded from the published DD2 couplings
(DD2-class NMPs sit near them; a generic seed can fall into a spurious basin
where Q_sat is wrong).

Note: Q_sat reproduction is limited to ~0.4 MeV by the finite-difference 3rd
derivative in the forward map — so
from_nmp reproduces the well-determined NMPs and predicts Q_sat, per the
report's own §2.3 statement that higher moments are predicted.
"""
import pytest

from eos.dd2 import Parameters, compute_nmp, from_nmp, invert_nmp

ISO = ("gamma_sigma", "b_sigma", "c_sigma",
       "gamma_omega", "b_omega", "c_omega", "gamma_rho", "a_rho")


@pytest.fixture(scope="module")
def dd2():
    return Parameters.default()


@pytest.fixture(scope="module")
def dd2_nmp(dd2):
    return compute_nmp(dd2)


def test_roundtrip_recovers_the_published_couplings(dd2, dd2_nmp):
    """The default closure inverts DD2's own NMPs back to DD2's own couplings.

    This assertion has been made, then withdrawn, and is now true for a reason
    rather than by accident, so the history is worth stating. The FIRST version
    asserted it and passed only because the solver never moved -- hybr gave up
    on its first step and handed the seed back bit for bit, so the test
    compared the published couplings with themselves. It was corrected to
    assert the opposite, that the closure reaches a root 3.9% away, because the
    closure then imposed the cross-constraint f''_sigma(1) = f''_omega(1),
    which the published table obeys only to 2.200718e-3.

    That constraint is DD's, not DD2's (Typel, PRC 71, 064301 (2005), Sec. IV
    imposes it and counts eight parameters; Typel et al., PRC 81, 015803
    (2010) states only f_i(1) = 1 and f''_i(0) = 0 and counts ten). With the
    row removed, all four rows of the default closure vanish at the published
    table, so it IS a root and the round trip returns it -- the solve moves
    only by its own convergence tolerance.
    """
    six = {k: dd2_nmp[k] for k in ("n_sat", "E_sat", "m_eff_ratio", "K_sat",
                                   "E_sym", "L_sym")}
    par, status = from_nmp(six, return_status=True)
    assert status.ok, status.message
    assert status.isoscalar_residual < 1e-5          # a root, not the seed
    assert status.coupling_shift < 1e-3              # and the root IS the seed
    for k in ISO:
        assert abs(getattr(par, k) - getattr(dd2, k)) < 1e-3 * abs(
            getattr(dd2, k)), k
    got = compute_nmp(par)
    for key, target in six.items():
        assert abs(got[key] - target) < 5e-4, key


def test_the_gammas_are_closed_forms_and_not_a_solve():
    """What replaced the stall guard: the isoscalar system is TRIANGULAR.

    There is no seed left to return unmoved. Gamma_sigma(n_sat) and
    Gamma_omega(n_sat) follow from (n_sat, E_sat, m*/m) by the gap equation and
    the energy density alone, with NO dependence on the shape coefficients, so
    the old 4x4 was carrying two unknowns it never needed. Held here as the
    property the stall machinery used to guard: a solve that cannot wander
    cannot hand its input back as an answer.
    """
    from eos.dd2.nmp import compute_nmp, invert_nmp
    from eos.dd2.parameters import Parameters
    from eos.dd2.solver import solve_snm_t0

    ref = Parameters.default()
    n_sat = 0.153
    gammas = []
    for b_s, c_s, b_w, c_w in ((0.30, 0.60, 0.30, 0.60),
                               (0.63, 1.01, 0.50, 0.82),
                               (1.20, 2.40, 1.10, 1.90)):
        p = Parameters.from_microscopic(
            n_sat=n_sat, gamma_sigma=ref.gamma_sigma, b_sigma=b_s, c_sigma=c_s,
            gamma_omega=ref.gamma_omega, b_omega=b_w, c_omega=c_w,
            gamma_rho=ref.gamma_rho, a_rho=ref.a_rho)
        at = solve_snm_t0(p, n_sat)
        m_ratio = 0.5 * (at.matter.m_eff_i["n"] + at.matter.m_eff_i["p"]) / p.m_nucleon
        target = dict(n_sat=n_sat, E_sat=at.eps / n_sat - p.m_nucleon,
                      m_eff_ratio=m_ratio, K_sat=240.0, E_sym=31.0, L_sym=50.0)
        got, status = invert_nmp(target)
        assert status.ok, status.message
        gammas.append((got.gamma_sigma, got.gamma_omega))
    first = gammas[0]
    spread = max(abs(g[i] - first[i]) / first[i]
                 for g in gammas for i in (0, 1))
    # Not bit-for-bit: the E_sat fed in is itself read off a solved point and
    # carries its own round-off per shape. 1e-12 is four orders below any real
    # shape dependence and ~100x the observed 7e-15.
    assert spread < 1e-12, (
        "Gamma_sigma and Gamma_omega must not depend on the shape; "
        f"relative spread {spread:.2e} over {gammas}")


def test_roundtrip_reproduces_nmps(dd2, dd2_nmp):
    par = from_nmp(dd2_nmp)
    got = compute_nmp(par)
    # The IMPOSED NMPs round-trip to round-off. Q_sat is not among them: it is
    # a prediction of the closure (CLAUDE.md section 5), so it is free to move
    # and does, by 0.115 MeV. It used to be excluded for a second reason as
    # well -- it was a third finite difference whose stencil put ~0.5 MeV
    # between any two evaluations of it -- and that reason is gone: the
    # derivatives are analytic and the four imposed rows return to 1e-11.
    for key in ("E_sat", "K_sat", "E_sym", "L_sym"):
        assert abs(got[key] - dd2_nmp[key]) < 1e-8, key
    assert abs(got["n_sat"] - dd2_nmp["n_sat"]) < 1e-4
    assert abs(got["m_eff_ratio"] - dd2_nmp["m_eff_ratio"]) < 1e-3


def test_idempotent(dd2_nmp):
    """Inverting a parametrization's own NMPs returns that parametrization.

    On the six imposed keys. A whole `compute_nmp` dict no longer routes
    anywhere else -- the Q_sat key is inert -- but the six are what the closure
    imposes and iterating on them is what idempotency means. (The
    Q_sat-imposing closure used to be excluded here because at DD2's own point
    it reached only max|residual| = 1.4e-2 and imposed Q_sat to 1.6 MeV,
    saturating; with the derivatives analytic it reaches 1.5e-12 and 1e-10
    MeV, so what is left is a statement about which six the DEFAULT closure
    imposes, not about noise.)
    """
    six = {k: dd2_nmp[k] for k in ("n_sat", "E_sat", "m_eff_ratio", "K_sat",
                                   "E_sym", "L_sym")}
    par1 = from_nmp(six)
    par2 = from_nmp({k: compute_nmp(par1)[k] for k in six})
    for k in ISO:
        assert abs(getattr(par2, k) - getattr(par1, k)) < 1e-3, k


def test_from_nmp_raises_where_invert_nmp_reports():
    """`from_nmp` raises on a target the closure cannot reach.

    It used to return `None` there, alone among the three models with an
    inversion, and the None travelled: a caller who skipped `return_status`
    got `'NoneType' object has no attribute 'kernel_masses'` from inside
    `solver.py`, a section 6 non-convergence arriving as an AttributeError two
    layers down. `invert_nmp` is the section 6 boundary and still returns
    `(Parameters, InversionStatus)` for a sampler to score; `from_nmp` is the
    face for a caller that has nowhere to put a failure.

    THE FAILURE CHANNEL MOVED when the closure stopped iterating. K_sat = 400
    at m*/m = 0.85 was a soft miss -- the isoscalar root the old solver could
    not find after 32 restarts -- and the closed form now returns it, round
    tripping to 2.2e-12. What fails instead is a K_sat the closure provably
    cannot reach: along the P = 0 line K_sat is an exact quadratic in
    f'_sigma(1), so below its vertex there is NO parametrization, and that is
    a hard infeasibility with a bound in the message rather than a solver
    giving up.
    """
    reachable = dict(compute_nmp(Parameters.default()), K_sat=400.0,
                     m_eff_ratio=0.85)
    _, status = invert_nmp(reachable)
    assert status.ok, "the closed form reaches this one now"

    target = dict(compute_nmp(Parameters.default()), K_sat=-5000.0)
    with pytest.raises(ValueError, match="past the minimum"):
        invert_nmp(target)
    with pytest.raises(ValueError, match="past the minimum"):
        from_nmp(target)


def test_feasibility_m_star_too_small(dd2_nmp):
    bad = dict(dd2_nmp, m_eff_ratio=0.25)   # below the physical window
    with pytest.raises(ValueError, match="m./m"):
        from_nmp(bad)


def test_feasibility_esym_below_kinetic(dd2_nmp):
    # E_sym below the kinetic symmetry energy (~19 MeV) has no real Gamma_rho
    bad = dict(dd2_nmp, E_sym=12.0)
    with pytest.raises(ValueError, match="E_sym"):
        from_nmp(bad)


def test_perturbed_nmp_solves(dd2_nmp):
    # a nearby feasible NMP set converges and reproduces its own inputs
    tgt = dict(dd2_nmp, K_sat=250.0, L_sym=60.0)
    par, status = from_nmp(tgt, return_status=True)
    assert status.ok
    got = compute_nmp(par)
    assert abs(got["K_sat"] - 250.0) < 0.5
    assert abs(got["L_sym"] - 60.0) < 0.5


def test_the_isoscalar_closure_reaches_a_shifted_K_sat(dd2_nmp):
    """The default closure realises K_sat = 220 with Q_sat left free, and
    says so with a residual far inside ISO_GATE.

    This is the isoscalar half of the inversion asserted at a point where the
    answer is REPRODUCIBLE, which the Q_sat-imposing closure is not. Its
    predecessor here asserted that 32 restarts recover (K_sat, Q_sat) =
    (220, 300); that verdict is decided in the target's last bits. Perturbing
    the target by a relative 1e-14 -- far below anything the physics
    distinguishes -- flips `root(method="hybr")` between converging to 6.7e-11
    and returning the published seed bit-for-bit unmoved, reporting the seed's
    own 2.2e-3 cross-row violation as its residual. A sweep of eight
    (K_sat, Q_sat) targets over K_sat in {210, 220, 230, 240} and Q_sat in
    {300, 350}, each at eps in {0, 1e-13, 1e-11}, found no target that holds
    its verdict across its own configurations: the 32-restart landing residual
    scatters between 3e-5 and 0.15 with no relation to eps.

    This target holds `ok` and stays under the gate in all twelve
    configurations measured (eps in {0, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10},
    both gas kernels). Those residuals ran 4.6e-09 to 6.5e-03 while the
    K_sat row was a stencil; with it analytic the surface is exact and the
    solve lands at round-off, which is why the assertion below is a fixed
    small number rather than a fraction of a gate that has since moved to
    1e-8.

    What this test no longer covers: N_RESTARTS. The sweep above is why -- what
    it covered was a coin flip. Restart coverage belongs on the statistical
    property `nmp.py` records instead (14 of 18 misses recovered over a
    105-cell grid), which is a count over a grid and stable where any single
    cell is not.
    """
    from eos.dd2.nmp import invert_nmp

    tgt = {k: dd2_nmp[k] for k in
           ("n_sat", "E_sat", "m_eff_ratio", "E_sym", "L_sym")}
    tgt["K_sat"] = 220.0
    par, status = invert_nmp(tgt, impose_Q_sat=False)
    assert status.ok, status.message
    assert status.isoscalar_residual < 1e-10
    assert abs(compute_nmp(par)["K_sat"] - 220.0) < 0.5


def test_inversion_is_deterministic(dd2_nmp):
    """The restarts are seeded from a constant, not from entropy: a scan run
    twice, or spread over parallel workers, must not classify the same NMP set
    differently on different runs."""
    from eos.dd2.nmp import invert_nmp

    tgt = dict(dd2_nmp, K_sat=220.0, Q_sat=169.0)
    first, second = invert_nmp(tgt)[1], invert_nmp(tgt)[1]
    assert first.isoscalar_residual == second.isoscalar_residual



# ---------------------------------------------------------------------------
# build_parametrization: the inverse map composed with the sector constructors
# ---------------------------------------------------------------------------

def test_build_parametrization_attaches_hyperons_and_deltas(dd2_nmp):
    """from_nmp inverts the NUCLEON sector only, so the strange and resonant
    sectors have to be attached on top or a hyperon flag fails on a lookup."""
    from eos.dd2 import SpeciesFlags, build_parametrization

    flags = SpeciesFlags(hyperons=True, deltas=True, muons=True)
    par, stage, msg = build_parametrization(dd2_nmp, flags)
    assert stage == "ok", msg
    assert par.hyperon_coupling_map, "hyperon couplings were not attached"
    assert par.x_Delta_sigma != 0.0

    nucleonic, stage2, _ = build_parametrization(
        dd2_nmp, SpeciesFlags(hyperons=False, deltas=False))
    assert stage2 == "ok"
    assert not nucleonic.hyperon_coupling_map


def test_build_parametrization_reports_the_two_failures_apart(dd2_nmp):
    """The NMP inversion and the sector inversion fail independently: the
    second can fail on NMPs the first accepted, so one stage name cannot
    stand for both."""
    from eos.dd2 import SpeciesFlags, build_parametrization

    flags = SpeciesFlags(hyperons=True, deltas=True)
    # A SOFT inversion failure -- one the closure reports rather than raises.
    # Under impose_Q_sat the remaining scalar equation can have no root in
    # range, which is this. (The default closure's own infeasibility is now
    # HARD and arrives as a ValueError with the reachable bound in it: K_sat
    # below the quadratic's vertex. K_sat = 1e4 is no longer a failure at all,
    # the closed form returns it round tripping to 1.5e-11.)
    par, stage, _ = build_parametrization(dict(dd2_nmp, Q_sat=1.0e5), flags,
                                          impose_Q_sat=True)
    assert stage == "inversion_failed" and par is None
    with pytest.raises(ValueError, match="past the minimum"):
        build_parametrization(dict(dd2_nmp, K_sat=-5.0e3), flags)
    # U_Delta outside the literature range is rejected by the constructor
    par, stage, _ = build_parametrization(dd2_nmp, flags, U_Delta=+10.0)
    assert stage == "sectors_failed" and par is None


def test_sector_potentials_ride_in_the_sample(dd2_nmp):
    """The hyperon and Delta potentials must travel in the sample dict the
    same way a nuclear-matter parameter does, so that one dict describes the
    whole hadronic parametrization and a sweep over them needs no second
    loop."""
    from eos.dd2 import SpeciesFlags, build_parametrization

    flags = SpeciesFlags(hyperons=True, deltas=True, muons=True)
    sample = dict(dd2_nmp, U_Xi=-5.0, U_Delta=-80.0, x_Delta_omega=1.1)

    par, stage, msg = build_parametrization(sample, flags)
    assert stage == "ok", msg
    assert par.U_Xi == -5.0
    assert par.x_Delta_omega == 1.1
    # U_Delta enters only through the inverted scalar ratio, so the proof that
    # it was used is that x_Delta_sigma moved off its default.
    default, _, _ = build_parametrization(dict(dd2_nmp), flags)
    assert par.x_Delta_sigma != default.x_Delta_sigma
    assert par.U_Lambda == -30.0             # untouched published default


if __name__ == "__main__":
    dd2 = Parameters.default()
    nmp = compute_nmp(dd2)
    par, status = from_nmp(nmp, return_status=True)
    print("status:", status.ok, "iso_res=%.1e" % status.isoscalar_residual)
    print("max coupling diff:",
          max(abs(getattr(par, k) - getattr(dd2, k)) for k in ISO))
