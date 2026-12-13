"""
Foundations: the charge-regime declaration, the unknown-vector layout it
implies, and the two per-phase engine adapters.

  - the phase adapters reproduce, to round-off, what calling eos/dd2 and
    eos/vmit directly gives at the same potentials;
  - each named mode carries the regime assignment its physics implies;
  - ChargeSpec enforces its invariants (B always GLOBAL, a fixed fraction iff
    the charge is actually conserved);
  - the unknown-vector slots are DERIVED from the regimes and from eta, so the
    modes share one layout rather than each declaring its own;
  - a regime combination that is not wired raises instead of assembling a wrong
    system (CLAUDE.md §5);
  - adapter output is fm-based, with no natural-unit leak (CLAUDE.md §3).

No equilibrium or eta physics is exercised here; that is the other modules.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.dd2.solver import solve
from eos.vmit.parameters import Parameters as VMITParameters
from eos.vmit.solver import solve_beta_eq_neutrinoless
from eos.vmit.species import SpeciesFlags as VMITFlags
from eos.vmit.thermodynamics import thermo_from_mu

from eos.mixed import (
    ChargeSpec, Regime, beta_eq_neutrinoless, beta_eq_neutrino_trapped,
    fixed_YC, fixed_YC_YS, quark_charges, hadronic_charges,
    quark_phase, hadronic_phase,
)
from eos.mixed.solver import mixed_slots
from eos.general.modes import Conservation, ModeSpec
from eos.mixed.charges import Locality


# =============================================================================
# fixtures (module-scoped, built once — test/dd2 style)
# =============================================================================
@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def par_y():
    return Parameters.named("DD2Y")


@pytest.fixture(scope="module")
def flags():
    return SpeciesFlags(hyperons=False)


@pytest.fixture(scope="module")
def flags_y():
    return SpeciesFlags(hyperons=True)


# =============================================================================
# 1. QUARK adapter reproduces vMIT at golden points  (the gate, quark side)
# =============================================================================
@pytest.mark.parametrize("n_B, T", [(0.32, 50.0), (0.60, 0.0)])
def test_quark_adapter_reproduces_vmit(n_B, T):
    res = solve_beta_eq_neutrinoless(VMITParameters.default(), n_B=n_B, T=T,
                                     flags=VMITFlags())
    n_u, n_d, n_s, P, e, s, nB = thermo_from_mu(
        res.mu_u, res.mu_d, res.mu_s, T)            # eos/vmit called directly
    th = quark_phase(res.mu_u, res.mu_d, res.mu_s, T=T)

    assert th.densities["u"] == pytest.approx(n_u, rel=1e-9)
    assert th.densities["d"] == pytest.approx(n_d, rel=1e-9)
    assert th.densities["s"] == pytest.approx(n_s, rel=1e-9)
    assert th.P == pytest.approx(P, rel=1e-9)
    assert th.eps == pytest.approx(e, rel=1e-9)
    assert th.s == pytest.approx(s, rel=1e-9, abs=1e-12)
    assert th.n_B == pytest.approx(nB, rel=1e-9)
    # conserved-charge densities from the QN table match the flavor densities
    qB, qC, qS = quark_charges(n_u, n_d, n_s)
    assert (th.n_B, th.n_C, th.n_S) == pytest.approx((qB, qC, qS), rel=1e-9)
    # decomposition mu_B = mu_u + 2 mu_d, mu_C = mu_u - mu_d, mu_S = mu_s - mu_d
    assert th.mu_B == pytest.approx(res.mu_u + 2 * res.mu_d, rel=1e-12)
    assert th.mu_C == pytest.approx(res.mu_u - res.mu_d, rel=1e-12)
    assert th.mu_S == pytest.approx(res.mu_s - res.mu_d, rel=1e-12)


# =============================================================================
# 2. HADRONIC adapter reproduces DD2 at golden points  (the gate, hadron side)
# =============================================================================
@pytest.mark.parametrize("n_B, T, Y_C", [(0.32, 0.0, 0.3), (0.32, 0.0, 0.1),
                                         (0.32, 50.0, 0.3)])
def test_hadronic_adapter_reproduces_dd2_nucleons(par, flags, n_B, T, Y_C):
    # eos/dd2 called directly: leptonless fixed-Y_C octet solve (pure hadronic).
    # flags carry photons=False: the adapter is matter-only, so is this reference.
    pt = solve(par, n_B, flags, T=T, charge_mode="fixed", Y_C=Y_C)
    mu_tilde_B = pt.matter.mu_B - pt.matter.Sigma_R                # octet kinetic baryon pot.
    mu_C = pt.matter.mu_C
    th = hadronic_phase(par, flags, mu_tilde_B, mu_C, 0.0, T=T,
                        n_B_guess=0.9 * n_B)         # generic guess, not the answer

    assert th.n_B == pytest.approx(n_B, rel=1e-9)
    assert th.P == pytest.approx(pt.P, rel=1e-9)
    assert th.eps == pytest.approx(pt.eps, rel=1e-9)
    assert th.s == pytest.approx(pt.s, rel=1e-9, abs=1e-12)
    assert th.densities["p"] == pytest.approx(pt.matter.densities.get("p", 0.0), rel=1e-9)
    assert th.densities["n"] == pytest.approx(pt.matter.densities.get("n", 0.0), rel=1e-9)
    assert th.mu_B == pytest.approx(pt.matter.mu_i["n"], rel=1e-9)       # mu_B = mu_n
    assert th.mu_i["p"] == pytest.approx(pt.matter.mu_i["p"], rel=1e-9)  # decomposition
    # non-leptonic charge fraction reproduced
    assert th.n_C / th.n_B == pytest.approx(Y_C, rel=1e-9)


def test_hadronic_adapter_reproduces_dd2_hyperons(par_y, flags_y):
    n_B, Y_C = 0.6, 0.1                              # above Lambda onset
    pt = solve(par_y, n_B, flags_y, T=0.0, charge_mode="fixed", Y_C=Y_C)
    assert pt.matter.Y("Lambda") > 0.0                      # golden point is genuinely strange
    mu_tilde_B = pt.matter.mu_B - pt.matter.Sigma_R
    mu_C = pt.matter.mu_C
    th = hadronic_phase(par_y, flags_y, mu_tilde_B, mu_C, pt.matter.mu_S, T=0.0,
                        n_B_guess=0.5)
    _, _, n_S_ref = hadronic_charges(flags_y, pt.matter.densities)

    assert th.n_B == pytest.approx(n_B, rel=1e-9)
    assert th.P == pytest.approx(pt.P, rel=1e-9)
    assert th.eps == pytest.approx(pt.eps, rel=1e-9)
    assert th.densities["Lambda"] == pytest.approx(pt.matter.Y("Lambda") * n_B, rel=1e-9)
    assert th.n_S == pytest.approx(n_S_ref, rel=1e-9)


# =============================================================================
# 3. Each named mode carries the regime assignment its physics implies
# =============================================================================
def test_modes_regime_assignment():
    a = beta_eq_neutrinoless()
    assert (a.B, a.C, a.S, a.L_e) == (Regime.GLOBAL, Regime.NOT_CONSERVED,
                                      Regime.NOT_CONSERVED, Regime.NOT_CONSERVED)
    b = beta_eq_neutrino_trapped(Y_Le=0.4)
    assert b.L_e is Regime.GLOBAL and b.targets["Y_Le"] == 0.4
    assert b.C is Regime.NOT_CONSERVED and b.S is Regime.NOT_CONSERVED
    c = fixed_YC(Y_C=0.3)
    assert c.C is Regime.GLOBAL and c.targets["Y_C"] == 0.3
    assert c.S is Regime.NOT_CONSERVED and c.L_e is Regime.NOT_CONSERVED
    d = fixed_YC_YS(Y_C=0.3, Y_S=0.1)
    assert d.C is Regime.GLOBAL and d.S is Regime.GLOBAL      # D-global default
    assert d.targets["Y_C"] == 0.3 and d.targets["Y_S"] == 0.1


def test_chargespec_invariants():
    """A ChargeSpec is a ModeSpec plus a locality per charge, so the mode's
    own invariants are the ones that fire — they are not restated here."""
    # B GLOBAL is now structural rather than checked: it is a property with no
    # field behind it, so there is nothing to set wrongly.
    assert ChargeSpec().B is Regime.GLOBAL
    with pytest.raises(Exception):
        ChargeSpec().B = Regime.NOT_CONSERVED

    with pytest.raises(ValueError):                 # fixed C needs a Y_C target
        ChargeSpec(ModeSpec(C=Conservation.FIXED))
    with pytest.raises(ValueError):                 # equilibrated C takes none
        ChargeSpec(ModeSpec(targets={"Y_C": 0.3}))
    with pytest.raises(ValueError):                 # the lepton flavour needs
        ChargeSpec(ModeSpec(leptons=False))         # a fixed-fraction mode

    # an unnamed combination is constructible directly: any mode, any locality
    spec = ChargeSpec(ModeSpec(S=Conservation.FIXED, targets={"Y_S": 0.1}),
                      S_locality=Locality.LOCAL)
    assert spec.S is Regime.LOCAL
    assert spec.C is Regime.NOT_CONSERVED           # untouched by the locality


# =============================================================================
# 4. The unknown-vector layout is derived from the regimes, not enumerated
# =============================================================================
def test_slots_follow_the_regimes():
    """Each conserved charge contributes exactly the potentials its regime
    implies, and nothing else."""
    base = ("mu_tilde_B_H", "mu_B_Q", "chi")
    # Beta equilibrium at eta=0: no charge potential (the beta condition
    # eliminates it) and a single global electron potential.
    assert mixed_slots(beta_eq_neutrinoless(), 0.0) == base + ("mu_eG",)
    # Fixed Y_C, leptonless: one shared charge potential, no electrons at all.
    assert mixed_slots(fixed_YC(0.3), 0.0) == base + ("mu_C",)
    # Fixed Y_C with neutralizing leptons: per-phase charge potentials.
    assert mixed_slots(fixed_YC(0.3, leptons=True), 0.0) == (
        base + ("mu_C_H", "mu_C_Q", "mu_eG"))
    # Adding fixed Y_S adds exactly mu_S; trapped neutrinos add exactly mu_nue.
    assert mixed_slots(fixed_YC_YS(0.3, 0.1), 0.0) == base + ("mu_C", "mu_S")
    assert mixed_slots(beta_eq_neutrino_trapped(0.4), 0.0) == (
        base + ("mu_nue", "mu_eG"))


def test_eta_activates_the_lepton_populations():
    """eta decides which neutrality domains exist: only the global one at
    eta=0, only the local ones at eta=1, both in between."""
    spec = beta_eq_neutrinoless()
    assert mixed_slots(spec, 0.0)[-1:] == ("mu_eG",)
    assert mixed_slots(spec, 1.0)[-2:] == ("mu_eL_H", "mu_eL_Q")
    assert mixed_slots(spec, 0.5)[-3:] == ("mu_eL_H", "mu_eL_Q", "mu_eG")


def _local(**target):
    """A spec holding one charge LOCALLY -- the per-phase regimes not wired."""
    charge, value = next(iter(target.items()))
    key = {"S": "Y_S", "L_e": "Y_Le"}[charge]
    return ChargeSpec(ModeSpec(**{charge: Conservation.FIXED},
                               targets={key: value}),
                      **{f"{charge}_locality": Locality.LOCAL})


def test_unwired_regimes_raise_rather_than_mis_assemble():
    """A regime combination the residual cannot assemble must raise, never
    silently produce a wrong system (CLAUDE.md §5)."""
    with pytest.raises(NotImplementedError):        # per-phase strangeness
        mixed_slots(_local(S=0.1), 0.5)
    with pytest.raises(NotImplementedError):        # localized neutrinos
        mixed_slots(_local(L_e=0.4), 0.5)


# =============================================================================
# 5. QN helpers + unit-boundary sanity
# =============================================================================
def test_hadronic_charge_helper(par, flags):
    pt = solve(par, 0.32, flags, T=0.0, charge_mode="fixed", Y_C=0.25)
    dens = {"n": pt.matter.densities.get("n", 0.0), "p": pt.matter.densities.get("p", 0.0)}
    n_B, n_C, n_S = hadronic_charges(flags, dens)
    assert n_B == pytest.approx(0.32, rel=1e-9)
    assert n_C == pytest.approx(pt.matter.densities.get("p", 0.0), rel=1e-9)    # C = proton charge (nucleons)
    assert n_S == pytest.approx(0.0, abs=1e-15)


def test_adapter_output_is_fm_based(par, flags):
    # fm-based densities are O(0.1-1), not natural units O(1e6): catches a hc3 slip
    pt = solve(par, 0.32, flags, T=0.0, charge_mode="fixed", Y_C=0.3)
    th = hadronic_phase(par, flags, pt.matter.mu_B - pt.matter.Sigma_R, pt.matter.mu_C,
                        0.0, T=0.0, n_B_guess=0.28)
    assert 0.05 < th.n_B < 5.0
    assert 0.0 < th.P < 500.0
    q = quark_phase(*(solve_beta_eq_neutrinoless(
                          VMITParameters.default(), 0.5, 0.0,
                          VMITFlags()).__dict__[k]
                      for k in ("mu_u", "mu_d", "mu_s")), T=0.0)
    assert 0.05 < q.n_B < 5.0


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
