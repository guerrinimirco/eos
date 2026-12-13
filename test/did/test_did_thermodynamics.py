"""The invariants a DID state has to satisfy, and the surface a mixture sees.

Euler and the two rearrangement terms are the fastest way to catch a wrong
change to the thermodynamics; the phase-adapter round trip is the fastest way
to catch a wrong change to the state definition, because it re-derives the
whole state from the potentials alone.
"""
import pickle

import pytest

from eos.did import (
    Parameters, SpeciesFlags, baryon_kinetics, field_estimate, species_table,
    solve_beta_eq_neutrinoless, solve_fixed_yc, thermo_from_mu,
    thermo_from_fields,
)


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


CASES = [
    (SpeciesFlags(muons=True), 0.0),
    (SpeciesFlags(muons=True), 30.0),
    (SpeciesFlags(hyperons=True, muons=True), 0.0),
    (SpeciesFlags(hyperons=True, muons=True), 30.0),
    (SpeciesFlags(hyperons=True, deltas=True, muons=True), 10.0),
    (SpeciesFlags(hyperons=True, muons=True, thermal_mesons=True), 30.0),
    (SpeciesFlags(hyperons=True, muons=True, thermal_neutrinos=True), 30.0),
]


@pytest.mark.parametrize("flags,T", CASES)
def test_euler_relation(par, flags, T):
    """eps + P = T s + sum_i mu_i n_i, on the totals, in every sector
    combination. It is the statement that both rearrangement terms are in the
    right places: leaving Sigma^r out of P breaks it by tens of MeV/fm^3."""
    for n_B in (0.2, 0.5, 0.9):
        point = solve_beta_eq_neutrinoless(par, n_B, flags, T=T)
        assert point.hvh_rel == pytest.approx(0.0, abs=1e-10)
        # A Bose-condensed meson gas is refused rather than returned (see
        # below); the identity still holds at the state the solve reached.
        assert point.converged or point.condensation >= 1.0


@pytest.mark.parametrize("flags,T", CASES[:4])
def test_sigma_t_cancels_out_of_every_sum(par, flags, T):
    """sum_i (tau_3i - beta) n_i = 0 at the self-consistent beta, so the
    isospin rearrangement term contributes nothing to P, eps or sum mu_i n_i
    -- it shifts the individual mu_i and nothing else. That is what makes it
    invisible in the Euler relation and visible in the Sigma splitting."""
    specs = species_table(flags)
    point = solve_beta_eq_neutrinoless(par, 0.6, flags, T=T)
    matter = baryon_kinetics(par, specs, point.fields(), point.mu_B - point.Sigma_r,
                      point.mu_C, point.mu_S, point.T)
    weighted = sum((sp.tau3 - point.beta) * matter.densities[sp.name]
                   for sp in specs)
    assert weighted == pytest.approx(0.0, abs=1e-12)
    assert point.Sigma_t != 0.0          # it is not zero, it cancels


def test_rearrangement_is_in_the_pressure_and_not_the_energy(par):
    """Sigma^r enters mu and P, never eps (CLAUDE.md section 8). Rebuilding
    both from the kinetic pieces and the fields alone is how that is seen."""
    from eos.did.thermodynamics import field_eps_P

    flags = SpeciesFlags(hyperons=True, muons=False, photons=False)
    specs = species_table(flags)
    point = solve_beta_eq_neutrinoless(par, 0.6, flags, T=0.0)
    matter = baryon_kinetics(par, specs, point.fields(), point.mu_B - point.Sigma_r,
                      point.mu_C, point.mu_S, 0.0)
    eps_fields, P_fields = field_eps_P(par, point.fields())
    block = thermo_from_fields(par, flags, point.fields(),
                               point.mu_B - point.Sigma_r, point.mu_C,
                               point.mu_S, 0.0, matter=matter)
    assert block.eps == pytest.approx(matter.eps + eps_fields, rel=1e-12)
    assert block.P == pytest.approx(
        matter.P + P_fields + matter.n_B * matter.Sigma_r, rel=1e-12)
    assert matter.n_B * matter.Sigma_r > 1.0     # the term is not negligible


def test_symmetric_matter_switches_the_isospin_machinery_off(par):
    """At beta = 0: Sigma^t = 0, every dg/dbeta = 0, and each coupling is its
    symmetric-matter branch. In ISM the model IS an ordinary DD-RMF."""
    flags = SpeciesFlags(muons=False, photons=False)
    point = solve_fixed_yc(par, 0.3, 0.5, flags, T=0.0, leptons=False)
    assert point.beta == pytest.approx(0.0, abs=1e-12)
    assert point.Sigma_t == pytest.approx(0.0, abs=1e-12)
    assert point.rho == pytest.approx(0.0, abs=1e-12)
    for (_meson, _multiplet), (_g, _dg_dn, dg_dbeta) in \
            par.couplings_at(0.3, 0.0).items():
        assert dg_dbeta == 0.0


# ---------------------------------------------------------------------------
# The phase-adapter surface
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("flags,T", CASES[:4])
def test_potentials_round_trip_through_the_adapter_surface(par, flags, T):
    """Solve a mode, hand the potentials back to `thermo_from_mu`, and
    get the same state: the phase-adapter surface re-derives the density,
    beta and Sigma^t from the potentials alone, so agreement means the state
    is fully determined by what crosses the contract."""
    for n_B in (0.3, 0.6, 1.0):
        point = solve_beta_eq_neutrinoless(par, n_B, flags, T=T)
        block = thermo_from_mu(par, flags, point.mu_B - point.Sigma_r,
                               point.mu_C, point.mu_S, T=T,
                               n_B_guess=n_B)
        assert block.n_B == pytest.approx(point.n_B, rel=1e-8)
        assert block.mu_B == pytest.approx(point.mu_B, rel=1e-10)
        assert block.P == pytest.approx(point.P_hadrons, rel=1e-8)
        assert block.euler_residual() == pytest.approx(0.0, abs=1e-10)


def test_the_adapter_seed_is_a_pure_function(par):
    """`eos.mixed` differentiates its residual by finite differences, so an
    adapter that remembered a previous trial point would return the derivative
    of nothing. The seed must depend on its arguments and on nothing else."""
    flags = SpeciesFlags(hyperons=True, muons=False)
    first = field_estimate(par, flags, 0.4, -0.8)
    thermo_from_mu(par, flags, 1200.0, -100.0, 0.0, T=0.0, n_B_guess=0.4)
    assert field_estimate(par, flags, 0.4, -0.8) == first


def test_did_phase_reports_on_the_shared_contract(par):
    from eos.mixed import did_phase

    flags = SpeciesFlags(hyperons=True, muons=False)
    phase = did_phase(par, flags)
    assert phase.potential_kind == "kinetic"
    assert phase.slot("H") == "mu_tilde_B_H"
    mu_slot, mu_e, mu_B = phase.cold_start(0.5, 0.0)
    assert mu_B == pytest.approx(mu_slot + 0.0, abs=200.0)   # Sigma^r is small
    block = phase.thermo(mu_slot, -mu_e, 0.0, 0.0, n_B_guess=0.5)
    assert block.n_B == pytest.approx(0.5, rel=1e-6)
    assert set(block.fields) == {"sigma", "omega", "rho", "phi", "beta",
                                 "Sigma_t"}


# ---------------------------------------------------------------------------
# Requirements of CLAUDE.md section 6
# ---------------------------------------------------------------------------
def test_parameters_and_states_are_picklable(par):
    """Model objects must survive being sent to a worker process."""
    flags = SpeciesFlags(hyperons=True)
    point = solve_beta_eq_neutrinoless(par, 0.4, flags, T=10.0)
    assert pickle.loads(pickle.dumps(par)) == par
    assert pickle.loads(pickle.dumps(flags)) == flags
    assert pickle.loads(pickle.dumps(point)).P == point.P


def test_two_parameter_sets_coexist(par):
    """No global mutable state: the same call with different parameters gives
    different answers, and neither call disturbs the other."""
    from dataclasses import replace

    softer = replace(par, g_sigma_N_S=par.g_sigma_N_S * 1.02)
    flags = SpeciesFlags(muons=False)
    a1 = solve_beta_eq_neutrinoless(par, 0.4, flags, T=0.0)
    b1 = solve_beta_eq_neutrinoless(softer, 0.4, flags, T=0.0)
    a2 = solve_beta_eq_neutrinoless(par, 0.4, flags, T=0.0)
    assert b1.P != a1.P
    assert a2.P == a1.P


def test_condensed_meson_gas_is_refused(par):
    """Past mu*_j = m_j the excited states saturate and the particles beyond
    go into the zero-momentum state, carrying charge and eps = m n with no
    pressure and no entropy. `solve_bose_jel` caps mu at m instead, so the
    solve converges happily on a gas that is not the physical state; the point
    is reported as non-converged rather than returned. The pion gas leaves its
    domain just above saturation at T = 30 MeV, which is where this bites."""
    flags = SpeciesFlags(hyperons=True, muons=False, thermal_mesons=True)
    point = solve_beta_eq_neutrinoless(par, 0.9, flags, T=30.0)
    assert point.condensation >= 1.0
    assert not point.converged


def test_thermal_meson_gas_carries_charge_and_strangeness(par):
    """A pi/K gas contributes to n_C and n_S, not only to eps, P and s, so
    turning it on changes the composition at fixed Y_C rather than only the
    energetics."""
    hot = 40.0
    without = solve_fixed_yc(par, 0.3, 0.3,
                             SpeciesFlags(hyperons=True, muons=False),
                             T=hot, leptons=False)
    with_gas = solve_fixed_yc(par, 0.3, 0.3,
                              SpeciesFlags(hyperons=True, muons=False,
                                           thermal_mesons=True),
                              T=hot, leptons=False)
    assert with_gas.converged and without.converged
    assert with_gas.Y_C == pytest.approx(0.3, rel=1e-10)
    # the baryons no longer carry all of the charge
    baryon_charge = sum(
        n * {"p": 1, "Sigma+": 1, "Sigma-": -1, "Xi-": -1}.get(name, 0)
        for name, n in with_gas.composition_map.items())
    assert baryon_charge / with_gas.n_B != pytest.approx(0.3, rel=1e-4)


# ---------------------------------------------------------------------------
# The Delta sector: an extension beyond arXiv:2511.15646
# ---------------------------------------------------------------------------
def test_delta_potential_inversion_round_trips(par):
    """`delta_ratios_from_potential` fixes x_sigma_Delta from a chosen U_Delta
    in symmetric matter at saturation, where rho = 0 and Sigma^t = 0 so the
    single-particle potential is one linear equation. Recomputing U_Delta from
    the ratios it returns must give back what was asked for."""
    from eos.did import delta_ratios_from_potential, nuclear_matter, tau3
    from eos.did.parameters import MULTIPLET_OF
    from eos.did.thermodynamics import single_particle_potential
    from eos.general.particles import get_particle

    for U_Delta in (-50.0, -75.0, -100.0):
        tuned = delta_ratios_from_potential(par, U_Delta)
        ism = nuclear_matter(tuned, tuned.n_0, 0.0)
        couplings = tuned.couplings_at(ism.n_B, ism.beta)
        recovered = single_particle_potential(
            couplings, ism.fields(), MULTIPLET_OF["Delta0"],
            tau3(get_particle("Delta0")), ism.Sigma_r)
        assert recovered == pytest.approx(U_Delta, abs=1e-6)


def test_delta_potential_outside_the_literature_range_raises(par):
    from eos.did import delta_ratios_from_potential

    with pytest.raises(ValueError, match="literature range"):
        delta_ratios_from_potential(par, -20.0)


def test_deltas_appear_and_compete_with_the_hyperons(par):
    """With U_Delta = -100 MeV the Delta- is populated at 0.6 fm^-3 and the
    Lambda is not, which is the known Delta-vs-hyperon competition. The point
    of the test is that the flag is not inert: a species flag that changed
    nothing would be worse than one that raised."""
    from eos.did import delta_ratios_from_potential

    tuned = delta_ratios_from_potential(par, -100.0)
    flags = SpeciesFlags(hyperons=True, deltas=True, muons=False)
    point = solve_beta_eq_neutrinoless(tuned, 0.6, flags, T=0.0)
    assert point.converged
    assert point.Y("Delta-") > 0.1
    assert point.Y("Lambda") == 0.0
