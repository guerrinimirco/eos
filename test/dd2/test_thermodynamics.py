"""dd2/thermodynamics.py: the same numbers, and the two things it adds.

While both paths exist, the strongest test available is parity: the new module
must reproduce `solver.assemble` and `eos.mixed`'s hadronic
adapter to machine precision, on solved points, in every regime. That is what
makes the re-cut a refactor rather than a physics change, and it is what lets
the mixed adapter be thinned to a call afterwards.

What it adds beyond parity is the reason for the re-cut: every species carries
its own effective potential and effective mass, where the old record kept the
nucleons' and discarded Lambda, Sigma, Xi and Delta.
"""
import pathlib

import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.dd2 import thermodynamics as td
from eos.dd2.solver import assemble, mode_spec, solve
from eos.general.physics_constants import hc3
from eos.mixed.adapters import hadronic_phase, hadronic_seed

#: (label, parametrization factory, species, T). DD2Y carries the hyperon
#: couplings; plain DD2 is nucleon-only.
REGIMES = [
    ("nucleons T=0", Parameters.default,
     SpeciesFlags(hyperons=False, muons=False), 0.0),
    ("octet T=0", lambda: Parameters.named("DD2Y"),
     SpeciesFlags(hyperons=True, deltas=True, muons=True), 0.0),
    ("octet T=20", lambda: Parameters.named("DD2Y"),
     SpeciesFlags(hyperons=True, deltas=True, muons=True), 20.0),
    ("octet+pi T=40", lambda: Parameters.named("DD2Y"),
     SpeciesFlags(hyperons=True, deltas=True, muons=True,
                  thermal_mesons=True), 40.0),
]
IDS = [r[0] for r in REGIMES]


def solved(par, flags, n_B, T):
    """A converged octet point and both ways of assembling its state."""
    p = solve(par, n_B, flags, T=T, charge_mode="neutral")
    spec = mode_spec(charge_mode="neutral")
    ctx = td.build_matter_ctx(par, n_B, flags, T=T)
    x = [p.matter.fields["sigma"], p.matter.fields["omega0"], p.matter.fields["rho0"]]
    if ctx.has_phi:
        x.append(p.matter.fields["phi0"])
    x += [p.matter.mu_B - p.matter.Sigma_R, -p.leptons.mu_e]
    old = assemble(x, ctx, spec)
    mctx = td.build_matter_ctx(par, n_B, flags, T=T)
    new = td.assemble(par, mctx, p.matter.fields["sigma"], p.matter.fields["omega0"], p.matter.fields["rho0"], p.matter.fields["phi0"],
                      p.matter.mu_B - p.matter.Sigma_R, -p.leptons.mu_e, 0.0)
    return p, old, new


# ------------------------------------------------------------------ parity --
@pytest.mark.parametrize("regime", REGIMES, ids=IDS)
@pytest.mark.parametrize("n_B", [0.2, 0.4, 0.8])
def test_assembly_reproduces_the_old_state_dict(regime, n_B):
    """Bit-for-bit within solver noise: the re-cut moves code, not numbers."""
    _label, make_par, flags, T = regime
    par = make_par()
    _p, old, new = solved(par, flags, n_B, T)

    assert new.n_B == pytest.approx(old["n_tot"] / hc3, rel=1e-12)
    assert new.mu_B == pytest.approx(old["mu_B"], rel=1e-12)
    assert new.Sigma_R == pytest.approx(old["Sigma_R"], rel=1e-12)
    # The TOTAL fractions, meson gas included -- the ones §2 defines.
    assert new.Y_C == pytest.approx(old["Y_C"], abs=1e-12)
    assert new.Y_S == pytest.approx(old["Y_S"], abs=1e-12)
    for name, n_i in old["densities"].items():
        assert new.densities[name] == pytest.approx(n_i, rel=1e-12)


@pytest.mark.parametrize("regime", REGIMES, ids=IDS)
@pytest.mark.parametrize("mu_C", [-100.0, -160.0])
def test_the_self_consistent_layer_reproduces_the_mixed_adapter(regime, mu_C):
    """`eos.mixed`'s hadronic adapter re-solves DD2's meson fields with its own
    residual, seed and gate -- a second implementation of dd2's own physics.
    This is the gate that lets it become a call instead."""
    _label, make_par, flags, T = regime
    par = make_par()
    seed = hadronic_seed(par, flags, T, 0.4)
    old = hadronic_phase(par, flags, 1100.0, mu_C, 0.0, T=T, n_B_guess=0.4,
                         x0=seed)
    new = td.thermo_from_mu(par, flags, 1100.0, mu_C, 0.0, T=T,
                            n_B_guess=0.4, x0=seed)
    for name in ("n_B", "n_C", "n_S", "P", "eps", "s", "mu_B", "mu_dot_n"):
        assert getattr(new, name) == pytest.approx(getattr(old, name),
                                                   rel=1e-11, abs=1e-14)


@pytest.mark.parametrize("regime", REGIMES, ids=IDS)
def test_euler_holds_on_the_assembled_state(regime):
    """eps + P = T s + sum_i mu_i n_i for the matter alone (CLAUDE.md §8).
    Not an algebraic identity here: Sigma^R enters mu and P but never eps, so
    a misplaced rearrangement term shows up immediately.

    Seeded the way every real caller seeds it -- the quality of the unaided
    cold start is a separate question, tested below.
    """
    _label, make_par, flags, T = regime
    par = make_par()
    seed = hadronic_seed(par, flags, T, 0.4)
    state = td.thermo_from_mu(par, flags, 1100.0, -140.0, 0.0, T=T,
                              n_B_guess=0.4, x0=seed)
    assert abs(state.euler_residual()) < 1e-8


@pytest.mark.parametrize("regime", REGIMES, ids=IDS)
def test_the_unaided_cold_start_either_converges_or_says_so(regime):
    """Called with no `x0`, the module seeds itself by Picard iteration on its
    own field equations rather than by running an equilibrium solve, which
    would invert the layer order.

    That seed is weaker than the beta-equilibrium one the mixed adapter caches
    -- it can fail where the good seed succeeds. What it must never do is
    return a wrong state: either it converges past the residual gate, or it
    raises. A hot caller passes `x0` and never meets this path.
    """
    _label, make_par, flags, T = regime
    par = make_par()
    try:
        cold = td.thermo_from_mu(par, flags, 1100.0, -140.0, 0.0, T=T,
                                 n_B_guess=0.4)
    except RuntimeError as err:
        assert "self-consistency failed" in str(err)
        return

    # Converging is not enough: a seed that landed in a different basin would
    # also converge, and would be a silently different state.
    warm = td.thermo_from_mu(par, flags, 1100.0, -140.0, 0.0, T=T,
                             n_B_guess=0.4,
                             x0=hadronic_seed(par, flags, T, 0.4))
    assert cold.n_B == pytest.approx(warm.n_B, rel=1e-10)
    assert cold.P == pytest.approx(warm.P, rel=1e-10)
    assert abs(cold.euler_residual()) < 1e-8


# ---------------------------------------------- what the re-cut adds --
@pytest.mark.parametrize("regime", REGIMES, ids=IDS)
def test_every_species_carries_its_own_effective_mass_and_potential(regime):
    """The defect being fixed: `assemble` computed mu_eff and m* for
    every active baryon and kept only `m_eff_n`, `mu_eff_n`, `mu_eff_p`. A
    Lambda had no effective mass at all, and it cannot be recovered afterwards
    without the fields and that species' coupling ratios."""
    _label, make_par, flags, T = regime
    par = make_par()
    _p, _old, new = solved(par, flags, 0.4, T)

    baryons = [b.name for b in td.build_matter_ctx(par, 0.4, flags, T=T).baryons]
    for name in baryons:
        assert name in new.m_eff_i, f"{name} has no effective mass"
        assert name in new.mu_eff_i, f"{name} has no effective potential"
        assert new.m_eff_i[name] > 0.0
    if flags.hyperons:
        # the whole point: a hyperon is not a special case
        assert new.m_eff_i["Lambda"] != new.m_eff_i["n"]


def test_the_meson_gas_is_counted_in_the_charge_totals():
    """§2: Y_C and Y_S are the TOTAL non-leptonic fractions including the
    thermal gas. At T = 40 MeV the pions carry a percent-level share, so the
    baryon-only value is visibly different."""
    par = Parameters.named("DD2Y")
    hot = SpeciesFlags(hyperons=True, deltas=True, muons=True,
                       thermal_mesons=True)
    _p, old, new = solved(par, hot, 0.4, 40.0)

    assert new.Y_C == pytest.approx(old["Y_C"], abs=1e-12)
    assert new.Y_C != pytest.approx(old["Y_C_baryons"], rel=1e-3)
    assert new.Y_S != pytest.approx(old["Y_S_baryons"], rel=1e-3)


# ------------------------------------------------------- the layer boundary --
def test_thermodynamics_never_knows_which_mode_it_is_in():
    """The rule of CLAUDE.md §5 stated as a test: thermodynamics computes FROM
    the state, the solver FINDS it.

    Checked on identifiers rather than English words -- the module legitimately
    *describes* neutrality in order to say it does not impose it. What must not
    appear is a mode name or a mode switch.
    """
    source = pathlib.Path(td.__file__).read_text()
    for forbidden in ("beta_eq_neutrinoless", "beta_eq_neutrino_trapped",
                      "fixed_YC", "charge_mode", "strange_mode",
                      "lepton_mode", "yc_leptons"):
        assert forbidden not in source, (
            f"{forbidden!r} leaked into thermodynamics")


def test_thermodynamics_sits_below_the_solver():
    """The layer order of CLAUDE.md §5 runs couplings -> parameters ->
    thermodynamics -> solver, so an import in the other direction is a cycle
    waiting to happen -- the one `parameters.py` still papers over with
    deferred imports. Seeding a field solve from an equilibrium solve is the
    tempting way to introduce it.
    """
    source = pathlib.Path(td.__file__).read_text()
    assert "eos.dd2.solver" not in source
    assert "from eos.dd2 import" not in source
