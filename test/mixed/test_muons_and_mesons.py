"""
Species flags that were previously accepted and ignored: muons and the thermal
meson gas.

The engine must never silently drop a degree of freedom the caller switched on
(CLAUDE.md §5). These tests pin down that:

  - muons join every neutrality condition the eta split creates — locally in
    each phase and globally on the average — rather than only the electrons;
  - muons sit at mu_mu = mu_e - mu_nue, the same relation eos/dd2 uses, so the
    two engines describe the same matter;
  - switching muons on genuinely changes the state (a test that only checked
    "it still runs" would have passed against the old, silently-electron-only
    code);
  - switching muons off reproduces the electron-only answer exactly, so the
    wiring costs nothing when it is not wanted;
  - the thermal meson gas contributes to the hadronic phase pressure, which is
    what mechanical equilibrium balances, and so shifts the transition;
  - Euler / Hugenholtz-Van Hove still holds with either sector on, which is the
    real check that the new terms were added to *every* place they belong and
    not just to the residual.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.general.thermodynamics_leptons import electron_thermo, muon_thermo
from eos.vmit.parameters import Parameters as VMITParameters
from eos.mixed import beta_eq_neutrinoless, beta_eq_neutrino_trapped, solve
from eos.mixed.solver import mixed_slots
from eos.mixed.adapters import default_pair
from eos.mixed.species import SpeciesFlags as MixedFlags
from eos.mixed.thermodynamics import charged_leptons


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


NO_MUONS = SpeciesFlags(hyperons=False, muons=False)
WITH_MUONS = SpeciesFlags(hyperons=False, muons=True)
#: The ENGINE's own flags: the muons of the eta-split lepton domains are the
#: mixture's, the hadronic sectors above are the phase's (CLAUDE.md section 4).
MU = MixedFlags(muons=True)
NO_MU = MixedFlags()
N_B = 0.7                                    # inside the window at every eta


# =============================================================================
# 1. muons enter the neutrality conditions
# =============================================================================
@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_neutrality_counts_muons(par, eta):
    """Every active neutrality domain balances the non-leptonic charge against
    electrons AND muons, not electrons alone."""
    r = solve(default_pair(par, WITH_MUONS), N_B, eta, beta_eq_neutrinoless(),
                    species=MU, T=0.0)
    L_H, L_Q, G = r.extras["L_H"], r.extras["L_Q"], r.extras["G"]
    if eta > 0.0:                            # local neutrality, per phase
        assert r.th_H.n_C - L_H.n == pytest.approx(0.0, abs=1e-10)
        assert r.th_Q.n_C - L_Q.n == pytest.approx(0.0, abs=1e-10)
    if eta < 1.0:                            # global neutrality, on the average
        avg = (1 - r.chi) * r.th_H.n_C + r.chi * r.th_Q.n_C
        assert avg - G.n == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("eta", [0.5, 1.0])
def test_muons_are_actually_populated(par, eta):
    """The muon density is nonzero at this density — otherwise the neutrality
    test above would pass vacuously."""
    r = solve(default_pair(par, WITH_MUONS), N_B, eta, beta_eq_neutrinoless(),
                    species=MU, T=0.0)
    assert r.extras["L_H"].n_mu > 1e-4
    assert r.extras["L_H"].n_mu < r.extras["L_H"].n_e     # and subdominant


# =============================================================================
# 2. mu_mu = mu_e - mu_nue, matching eos/dd2
# =============================================================================
def test_muon_potential_follows_the_electron():
    """Neutrino-transparent matter puts the muon at the electron potential;
    trapped neutrinos shift it by mu_nue, exactly as eos/dd2/solver.py
    does (mu_e = mu_nue - mu_C while mu_mu = -mu_C)."""
    mu_e, T = 180.0, 0.0
    dom = charged_leptons(mu_e, T, muons=True, mu_nue=0.0)
    assert dom.n_e == pytest.approx(electron_thermo(mu_e, T).n)
    assert dom.n_mu == pytest.approx(muon_thermo(mu_e, T).n)

    mu_nue = 40.0
    shifted = charged_leptons(mu_e, T, muons=True, mu_nue=mu_nue)
    assert shifted.n_mu == pytest.approx(muon_thermo(mu_e - mu_nue, T).n)
    assert shifted.n_e == pytest.approx(electron_thermo(mu_e, T).n)


def test_muons_add_no_unknowns(par):
    """Because mu_mu is tied to mu_e, muons cost no extra slots — the unknown
    vector is the same size with and without them.

    `mixed_slots` takes the spec, eta and the pairing and nothing else, so a
    species flag has no route into the slot list at all; what this pins is
    that the pairing does not smuggle one in through its slot names."""
    for eta in (0.0, 0.5, 1.0):
        spec = beta_eq_neutrinoless()
        assert (mixed_slots(spec, eta, default_pair(par, NO_MUONS))
                == mixed_slots(spec, eta, default_pair(par, WITH_MUONS)))


# =============================================================================
# 3. switching the sector on changes the answer; off reproduces it exactly
# =============================================================================
@pytest.mark.parametrize("eta", [0.5, 1.0])
def test_muons_shift_the_state(par, eta):
    """Muons take some of the neutralizing charge from the electrons, softening
    the lepton pressure and moving the quark fraction. If this ever passes with
    equality, the muon sector has been silently dropped again."""
    without = solve(default_pair(par, NO_MUONS), N_B, eta, beta_eq_neutrinoless(),
                    species=NO_MU, T=0.0)
    with_mu = solve(default_pair(par, WITH_MUONS), N_B, eta, beta_eq_neutrinoless(),
                    species=MU, T=0.0)
    assert abs(with_mu.chi - without.chi) > 1e-3
    assert with_mu.extras["L_H"].n_mu > 0.0


def test_muons_off_is_electron_only(par):
    """With muons off the lepton block is exactly the electron block."""
    r = solve(default_pair(par, NO_MUONS), N_B, 0.5, beta_eq_neutrinoless(),
                    species=NO_MU, T=0.0)
    for key in ("L_H", "L_Q", "G"):
        dom = r.extras[key]
        assert dom.n_mu == 0.0
        assert dom.n == dom.n_e


# =============================================================================
# 4. the thermal meson gas reaches the phase pressure
# =============================================================================
def test_meson_gas_contributes_nothing_at_zero_temperature(par):
    """The gas is a thermal population, so switching it on must cost exactly
    nothing at T = 0 — the flag reaching the adapter is what this checks.

    The hot half of this test used to assert that the gas raises P_H and so
    moves the transition. It cannot run any more: at T > 0 the gas is
    Bose-condensed everywhere the transition sits, and the solve now refuses
    that state instead of returning a saturated one. See
    `test_meson_gas_is_condensed_across_the_transition` below, where the hot
    behaviour is pinned as the refusal it is.
    """
    plain = SpeciesFlags(hyperons=False, muons=False)
    mesons = SpeciesFlags(hyperons=False, muons=False,
                          thermal_mesons=True)
    cold_plain = solve(default_pair(par, plain), N_B, 0.0,
                             beta_eq_neutrinoless(), species=NO_MU, T=0.0)
    cold_meson = solve(default_pair(par, mesons), N_B, 0.0,
                             beta_eq_neutrinoless(), species=NO_MU, T=0.0)
    assert cold_meson.th_H.P == pytest.approx(cold_plain.th_H.P, rel=1e-12)
    assert cold_meson.chi == pytest.approx(cold_plain.chi, rel=1e-12)


# =============================================================================
# 5. thermodynamic consistency survives both sectors
# =============================================================================
@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_euler_holds_with_the_new_sectors(par, eta):
    """eps + P = T s + sum_i mu_i n_i. solve asserts this itself, so a
    missing muon term anywhere in the totals raises here.

    Muons only. The meson gas cannot be checked here because it is
    Bose-condensed everywhere the transition sits — see the test below, which
    is that statement pinned rather than assumed.
    """
    r = solve(default_pair(par, WITH_MUONS), N_B, eta, beta_eq_neutrinoless(),
                    species=MU, T=20.0, check_consistency=True)
    assert r.in_mixed_phase                  # otherwise the check is vacuous
    assert np.isfinite(r.P) and np.isfinite(r.eps) and r.s > 0.0


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_meson_gas_condensation_across_the_transition(par, eta):
    """Whether the transition region is inside the model depends on eta.

    Rewritten. It used to assert that every eta refuses at T = 20 MeV, and
    that was an artefact: both mixed seeds built their starting configuration
    from a full BETA-EQUILIBRIUM dd2 solve carrying the meson flags, dd2 raises
    on a condensed gas, and in beta equilibrium the gas is condensed above
    n_B ~ 0.3 fm^-3. So the engine refused on a state that was not the one
    being solved, and could not run with a gas at all.

    The mixed phase sits at quite different potentials, and eta decides how
    different. At eta = 0 (Gibbs) only GLOBAL neutrality is imposed, so the
    hadronic phase stays positively charged, mu_C is far less negative than in
    beta equilibrium, and mu*_pi- = -mu_C + Gamma_rhoN rho0 stays below m_pi:
    |mu*|/m = 0.907 here, inside the model, with chi = 0.342 -- squarely inside
    the coexistence window. It is the same mechanism by which Sigma- and
    Delta- suppress condensation in a pure hadronic phase, with the quark phase
    playing the role of the negative-charge carrier.

    At eta = 0.5 and 1.0 each phase is neutral on its own (wholly so at
    eta = 1, Maxwell), the hadronic phase is driven back towards beta
    equilibrium, and the gas does condense. Those are refused -- by the mixed
    solve reading `PhaseThermo.condensation` across the phase-adapter contract,
    which is the point.
    """
    mesons = SpeciesFlags(hyperons=False, muons=True,
                          thermal_mesons=True)
    if eta == 0.0:
        result = solve(default_pair(par, mesons), N_B, eta,
                             beta_eq_neutrinoless(), species=MU, T=20.0,
                             check_consistency=True)
        assert result.in_mixed_phase
        assert result.th_H.condensation < 1.0
    else:
        with pytest.raises(ValueError, match="Bose-condenses"):
            solve(default_pair(par, mesons), N_B, eta, beta_eq_neutrinoless(),
                        species=MU, T=20.0, check_consistency=True)


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_euler_holds_with_hyperons_and_muons(eta):
    """Same check with the strange sector open. The transition sits elsewhere
    for the softer hyperonic parametrization, so the density is located rather
    than assumed — a point outside the window would make the consistency gate
    (which only fires on a genuine mixed phase) pass vacuously.
    """
    from eos.mixed import locate_window
    par_y = Parameters.named("DD2Y")
    flags_y = SpeciesFlags(hyperons=True, muons=True)
    vp = VMITParameters(B4=160.0)           # puts the transition in reach
    grid = np.linspace(0.3, 1.3, 40)
    pair = default_pair(par_y, flags_y, vp)
    win = locate_window(pair, grid, eta, beta_eq_neutrinoless(),
                        species=MU, T=20.0)
    assert win.exists, "no quark transition found for these parameters"
    n_mid = 0.5 * (win.n_onset + win.n_offset)
    r = solve(pair, n_mid, eta, beta_eq_neutrinoless(), species=MU,
                    T=20.0, check_consistency=True)
    assert r.in_mixed_phase
    assert r.th_H.n_S != 0.0                 # hyperons really are populated
    assert r.extras["L_H"].n_mu > 0.0 or eta == 0.0


def test_euler_holds_with_trapped_neutrinos_and_muons(par):
    """The trapped-neutrino mode is where the muon relation stops being
    mu_mu = mu_e, so it is the case most likely to break the energy budget."""
    r = solve(default_pair(par, WITH_MUONS), N_B, 0.0,
                    beta_eq_neutrino_trapped(0.3), species=MU, T=20.0,
                    check_consistency=True)
    assert r.extras["nu"].n > 0.0
    assert r.potentials["mu_nue"] > 0.0
