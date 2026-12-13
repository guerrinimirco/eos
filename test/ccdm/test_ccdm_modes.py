"""The four modes of CLAUDE.md section 3, and the specification's closure rows.

One test per row of the mapping in `eos.ccdm.solver`'s docstring, plus the
entropy-per-baryon axis and the malformed calls that must raise rather than
return a status.
"""
import pytest

from eos.ccdm import (
    Parameters, SpeciesFlags, eos_point, solve_beta_eq_neutrino_trapped,
    solve_beta_eq_neutrinoless, solve_fixed_yc,
)

N_TEST = 1.5


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def flags():
    return SpeciesFlags()


def test_R1_cold_star(par, flags):
    """beta_eq_neutrinoless: mu_S = 0, mu_e = -mu_C, total neutrality."""
    p = solve_beta_eq_neutrinoless(par, N_TEST, 0.0, flags=flags)
    assert p.converged
    assert p.mu_S == 0.0
    assert p.mu_C + p.mu_e == pytest.approx(0.0, abs=1e-9)
    assert p.Y_C * p.n_B == pytest.approx(p.n_e + p.n_mu, rel=1e-9)


def test_R3_proto_neutron_star(par, flags):
    """beta_eq_neutrino_trapped: the electron family fraction is held."""
    p = solve_beta_eq_neutrino_trapped(par, N_TEST, 0.3, 20.0, flags=flags)
    assert p.converged
    assert p.Y_Le == pytest.approx(0.3, rel=1e-9)
    assert p.mu_nu != 0.0
    assert p.n_nu > 0.0


def test_R2_merger_matter_is_neutral_but_not_weak_equilibrated(par, flags):
    """fixed_YC with leptons: LOCALLY NEUTRAL AND NOT in beta equilibrium.

    The distinction the specification insists on, and the reason weak
    equilibrium is a per-row closure here rather than an identity built into
    Omega: hardwiring it would make merger and supernova matter
    unrepresentable.
    """
    p = solve_fixed_yc(par, N_TEST, 0.1, 20.0, flags=flags, leptons=True)
    assert p.converged
    assert p.Y_C == pytest.approx(0.1, rel=1e-9)
    # neutral overall...
    assert p.Y_C * p.n_B == pytest.approx(p.n_e + p.n_mu, rel=1e-6)
    # ...but the beta-equilibrium relation is NOT imposed
    beta = solve_beta_eq_neutrinoless(par, N_TEST, 20.0, flags=flags)
    assert beta.converged
    assert abs(p.Y_C - beta.Y_C) > 1e-3


def test_R4_charged_phase_for_a_mixed_construction(par, flags):
    """fixed_YC with leptons=False is electrically CHARGED, and that is the
    point: a mixed-phase construction needs each pure phase before global
    neutrality is imposed."""
    p = solve_fixed_yc(par, N_TEST, 0.1, 20.0, flags=flags, leptons=False)
    assert p.converged
    assert p.Y_C == pytest.approx(0.1, rel=1e-9)
    assert p.n_e == 0.0 and p.n_mu == 0.0


def test_leptons_false_is_refused_in_beta_equilibrium(par, flags):
    """It has no meaning: the leptons are what the equilibrium is about."""
    with pytest.raises(ValueError):
        solve_beta_eq_neutrinoless(par, N_TEST, 0.0, flags=flags,
                                   leptons=False)


def test_entropy_per_baryon_axis(par, flags):
    """SnB is accepted wherever T is (CLAUDE.md section 3)."""
    r = eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_TEST, SnB=1.0)
    assert r.ok
    assert r.point.s / r.point.n_B == pytest.approx(1.0, rel=1e-6)
    assert r.point.T > 0.0


def test_no_muons_because_the_electron_potential_stays_below_their_mass(par):
    """In this model's deconfined matter mu_e is far below m_mu, so there are
    no muons -- with the flag on OR off.

    That is physics rather than a gap in the implementation: three-flavour
    quark matter is nearly charge neutral by itself, so it needs very few
    electrons and mu_e comes out around 47 MeV at n_B = 1.5 fm^-3 against
    m_mu = 105.7. The muon THRESHOLD is a genuine discontinuity in dn/dmu and
    is tested where it lives, on the shared lepton block, rather than by
    hoping a mode wanders across it.
    """
    from eos.general.physics_constants import m_muon as m_mu

    with_mu = solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                         flags=SpeciesFlags(muons=True))
    without = solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                         flags=SpeciesFlags(muons=False))
    assert with_mu.converged and without.converged
    assert with_mu.mu_e < m_mu
    assert with_mu.n_mu == 0.0 and without.n_mu == 0.0
    # with no muons either way, the two must agree to the last digit
    assert with_mu.P == pytest.approx(without.P, rel=1e-12)


def test_the_muon_threshold_itself(par):
    """Below m_mu the density is zero; above it, it is not."""
    from eos.general.physics_constants import m_muon as m_mu
    from eos.general.thermodynamics_leptons import muon_thermo

    assert muon_thermo(m_mu - 5.0, 0.0).n == 0.0
    assert muon_thermo(m_mu + 50.0, 0.0).n > 0.0


def test_photons_and_thermal_neutrinos_add_pressure_only(par):
    """They carry no conserved charge, so the composition must not move."""
    bare = solve_beta_eq_neutrinoless(par, N_TEST, 30.0,
                                      flags=SpeciesFlags())
    hot = solve_beta_eq_neutrinoless(
        par, N_TEST, 30.0,
        flags=SpeciesFlags(photons=True, thermal_neutrinos=True))
    assert bare.converged and hot.converged
    assert hot.P > bare.P
    assert hot.Y_C == pytest.approx(bare.Y_C, rel=1e-6)
    assert hot.Y_s == pytest.approx(bare.Y_s, rel=1e-6)


@pytest.mark.parametrize("flag", ["hyperons", "deltas", "thermal_mesons"])
def test_flags_this_model_does_not_have_raise(flag):
    """A sector that is off must be off because its flag says so; setting one
    the model cannot implement RAISES rather than being ignored."""
    with pytest.raises(NotImplementedError):
        SpeciesFlags(**{flag: True})


def test_malformed_calls_raise_and_bad_physics_returns_a_status(par, flags):
    """A programming error raises; an unreachable state comes back as a
    status, because a sampler must be able to score it (CLAUDE.md section 6)."""
    with pytest.raises(ValueError):
        eos_point(par, "not_a_mode", flags, n_B=N_TEST, T=0.0)
    with pytest.raises(ValueError):
        eos_point(par, "fixed_YC", flags, n_B=N_TEST, T=0.0)      # needs Y_C
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_TEST)  # no T/SnB
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_neutrinoless", flags, n_B=N_TEST, T=0.0,
                  SnB=1.0)                                          # both
    with pytest.raises(NotImplementedError):
        eos_point(par, "beta_eq_neutrino_trapped", flags, n_B=N_TEST, T=10.0,
                  Y_Le=0.3, Y_Lmu=0.0)
    # unreachable, but scoreable
    assert eos_point(par, "beta_eq_neutrinoless", flags, n_B=0.4,
                     T=0.0).ok is False
