"""The colour-flavour locked phase: what flavour locking does and does not buy.

CFL is a phase, not a mode: it is closed by n_u = n_d = n_s rather than by an
equilibrium condition. Two of its properties are easy to expect wrongly and
are pinned here -- it IS electrically neutral by construction, and it is NOT
in strangeness equilibrium.
"""
import numpy as np
import pytest

from eos.alphabag import (
    Parameters, SpeciesFlags, T_critical, cfl_dgap_dT, cfl_gap,
    cfl_thermo_from_mu, solve_cfl,
)

PAR = Parameters.default()

#: The bare locked phase: no rotated photon either, so the totals below are
#: the condensate's own and the derivatives taken of them are of its
#: potential alone.
BARE = SpeciesFlags()
#: The phase WITH its one massless gauge boson.
GAMMA = SpeciesFlags(photons=True)


@pytest.mark.parametrize("Delta0", (50.0, 100.0))
@pytest.mark.parametrize("n_B", (0.45, 0.80, 1.30))
def test_flavour_locking_makes_the_phase_neutral_with_no_electrons(n_B,
                                                                   Delta0):
    c = solve_cfl(PAR, n_B, 0.0, Delta0, GAMMA)
    assert c.converged
    for n in (c.n_u, c.n_d, c.n_s):
        assert n == pytest.approx(n_B, rel=1e-9)
    assert c.Y_C == pytest.approx(0.0, abs=1e-10)
    assert c.mu_C == pytest.approx(0.0, abs=1e-10)     # m_u = m_d = 0
    assert c.mu_e == 0.0


@pytest.mark.parametrize("Delta0", (50.0, 100.0))
def test_the_phase_is_not_in_strangeness_equilibrium(Delta0):
    """Equal densities at unequal masses need unequal potentials, so mu_S is
    nonzero and eps/n_B at P = 0 is mu_B + mu_S rather than mu_B."""
    from scipy.optimize import brentq
    n_surface = brentq(lambda n: solve_cfl(PAR, n, 0.0, Delta0, BARE).P,
                       0.05, 0.6, xtol=1e-12)
    c = solve_cfl(PAR, n_surface, 0.0, Delta0, BARE)
    assert c.mu_s > c.mu_d
    assert c.mu_S == pytest.approx(c.mu_s - c.mu_d, rel=1e-12)
    assert c.mu_S > 1.0                                # MeV, not round-off
    assert c.eps / n_surface == pytest.approx(c.mu_B + c.mu_S, rel=1e-9)


@pytest.mark.parametrize("Delta0", (50.0, 100.0))
def test_the_gap_is_imposed_and_closes_at_T_c(Delta0):
    T_c = T_critical(Delta0)
    assert T_c == pytest.approx(0.57 * 2 ** (1 / 3) * Delta0, rel=1e-14)
    assert cfl_gap(0.0, Delta0) == Delta0
    assert cfl_gap(T_c, Delta0) == 0.0
    assert cfl_gap(2 * T_c, Delta0) == 0.0
    assert cfl_dgap_dT(0.0, Delta0) == 0.0
    # The slope diverges at T_c and is floored rather than allowed to blow up.
    assert cfl_dgap_dT(T_c * (1 - 1e-30), Delta0) == 0.0


def test_pairing_lowers_the_energy_per_baryon():
    """The whole point of the condensate: it pays for itself, and more gap
    pays more."""
    from scipy.optimize import brentq
    surfaces = {}
    for Delta0 in (0.0, 50.0, 100.0):
        n = brentq(lambda x: solve_cfl(PAR, x, 0.0, Delta0, BARE).P,
                   0.05, 0.6, xtol=1e-12)
        surfaces[Delta0] = solve_cfl(PAR, n, 0.0, Delta0, BARE).eps / n
    assert surfaces[100.0] < surfaces[50.0] < surfaces[0.0]


@pytest.mark.parametrize("T", (0.0, 10.0, 30.0))
def test_the_paired_pressure_is_a_potential(T):
    """n_q = dP/dmu_q and s = dP/dT of the paired pressure, which is what
    makes the Delta^2 term a contribution to a potential rather than three
    unrelated corrections."""
    Delta0 = 100.0
    mus = (400.0, 400.0, 430.0)
    block = cfl_thermo_from_mu(*mus, T, Delta0, PAR)
    h = 1e-4

    def P(mu, temperature):
        return cfl_thermo_from_mu(*mu, temperature, Delta0, PAR).P

    for i, n in enumerate((block.n_u, block.n_d, block.n_s)):
        up, down = list(mus), list(mus)
        up[i] += h
        down[i] -= h
        assert (P(up, T) - P(down, T)) / (2 * h) == pytest.approx(n, rel=1e-7)
    if T > 0.0:
        assert (P(mus, T + h) - P(mus, T - h)) / (2 * h) == pytest.approx(
            block.s, rel=1e-7)


def test_above_T_c_the_paired_phase_is_the_unpaired_one():
    """The gap is zero there, so every correction vanishes identically."""
    from eos.alphabag import thermo_from_mu
    Delta0 = 50.0
    T = 2.0 * T_critical(Delta0)
    mus = (400.0, 400.0, 430.0)
    paired = cfl_thermo_from_mu(*mus, T, Delta0, PAR)
    unpaired = thermo_from_mu(*mus, T, PAR)
    assert paired.Delta == 0.0
    assert paired.P == pytest.approx(unpaired.P, rel=1e-14)
    assert paired.n_u == unpaired.n_u
    assert paired.s == unpaired.s


# ---------------------------------------------------------------------------
# The sectors the locked phase does not have
# ---------------------------------------------------------------------------

def test_the_paired_phase_refuses_the_free_gluon_gas():
    """Locking leaves one massless gauge boson, and it is not a gluon.

    SU(3)_c x U(1)_Q breaks to a single unbroken U(1)_Qtilde, so of the nine
    gauge bosons only the rotated photon stays massless; all eight gluons are
    Meissner-massive. The unpaired phase's free gas of 16 massless bosons is
    therefore the wrong count and the wrong dispersion here, and asking for it
    raises rather than returning a number the phase does not have.
    """
    with pytest.raises(NotImplementedError) as excinfo:
        solve_cfl(PAR, 0.80, 30.0, 100.0, SpeciesFlags(gluons=True))
    assert "Meissner" in str(excinfo.value)
    # Through the public surface, where the flag is what the caller sets.
    from eos.alphabag import eos_point
    with pytest.raises(NotImplementedError):
        eos_point(PAR, "cfl", SpeciesFlags(gluons=True),
                  n_B=0.80, T=30.0, Delta0=100.0)


def test_the_paired_phase_refuses_the_thermal_neutrino_gas():
    """Not physics but inheritance, and it must not be silent either.

    The first-generation CFL table builder never passed its thermal neutrino
    gas down, so the published CFL branch has none while the unpaired branch
    does; the asymmetry is preserved on purpose (docs/DEFERRED.md). What is
    not preserved is dropping the request without saying so.
    """
    from eos.alphabag import eos_point
    with pytest.raises(NotImplementedError) as excinfo:
        eos_point(PAR, "cfl", SpeciesFlags(thermal_neutrinos=True),
                  n_B=0.80, T=30.0, Delta0=100.0)
    assert "neutrino" in str(excinfo.value)


def test_the_rotated_photon_survives_and_is_the_ordinary_photon_gas():
    """`photons` is NOT refused with the gluons: the medium is transparent to
    the rotated photon, which at leading order is a free massless gas of two
    polarizations -- the same P_gamma(T) the unpaired phase carries."""
    from eos.general.thermodynamics_leptons import photon_thermo
    T, n_B, Delta0 = 30.0, 0.80, 100.0
    off = solve_cfl(PAR, n_B, T, Delta0, BARE)
    on = solve_cfl(PAR, n_B, T, Delta0, GAMMA)
    gamma = photon_thermo(T)
    assert on.P - off.P == pytest.approx(gamma.P, rel=1e-12)
    assert on.s - off.s == pytest.approx(gamma.s, rel=1e-12)


def test_the_gluon_flag_is_still_a_default_in_the_unpaired_modes():
    """The refusal is a property of the PHASE, not of the flag: `gluons` keeps
    two legal values everywhere else, so section 4's two-category rule is
    untouched and the flag stays a default rather than becoming a statement."""
    from eos.alphabag import eos_point
    from eos.alphabag.thermodynamics import gluon_thermo
    T, n_B = 30.0, 0.80
    off = eos_point(PAR, "beta_eq_neutrinoless", SpeciesFlags(),
                    n_B=n_B, T=T)
    on = eos_point(PAR, "beta_eq_neutrinoless", SpeciesFlags(gluons=True),
                   n_B=n_B, T=T)
    assert off.ok and on.ok
    assert on.point.P - off.point.P == pytest.approx(
        gluon_thermo(T, PAR.alpha).P, rel=1e-12)
