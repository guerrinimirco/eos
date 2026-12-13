"""The numbers arXiv:2511.15646 publishes, reproduced from its Table II.

This is the file that says the transcription is right. Every value here is
read off the paper, and none of it is fitted or tuned in this implementation:
the parameters go in, these come out. A failure means either the parameter
table or the coupling/rearrangement machinery has moved.
"""
import numpy as np
import pytest

from eos.did import (
    MULTIPLET_OF, Parameters, SpeciesFlags, compute_nmp, eos_response,
    nuclear_matter, single_particle_potential, solve_beta_eq_neutrinoless,
    tau3, warm_start,
)
from eos.general.modes import beta_eq_neutrinoless
from eos.general.particles import get_particle


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def nmp(par):
    return compute_nmp(par)


# ---------------------------------------------------------------------------
# Table III: saturation and the fitted pressures
# ---------------------------------------------------------------------------
def test_pressure_vanishes_at_saturation_in_symmetric_matter(par):
    """The condition n_0 was calibrated by. It is the sharpest single test of
    the parameter transcription: n_0, every sigma and omega number, and the
    density rearrangement term all enter it."""
    ism = nuclear_matter(par, par.n_0, 0.0)
    assert ism.converged
    assert ism.P == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("n_B,beta,published,printed", [
    (0.08, -1.0, 0.4569, 5e-5),   # P_NM(0.08), chi-EFT keypoint
    (0.16, -1.0, 3.233, 5e-4),    # P_NM(0.16), chi-EFT keypoint
    (0.32, 0.0, 12.11, 5e-3),     # P_ISM(2 n_0), heavy-ion keypoint
    (0.56, 0.0, 109.0, 5e-2),     # P_ISM(3.5 n_0), heavy-ion keypoint
])
def test_fitted_pressures(par, n_B, beta, published, printed):
    """The four pressures the Bayesian analysis was fitted to (Table III,
    MLE column). The tolerance is half the last digit the paper prints, which
    is as tight as a published number can be compared."""
    point = nuclear_matter(par, n_B, beta)
    assert point.converged
    assert point.P == pytest.approx(published, abs=printed)


# ---------------------------------------------------------------------------
# Table IV: the hyperon potentials, in ISM and in NM
# ---------------------------------------------------------------------------
ISM = {"Lambda": -27.87, "Sigma+": 14.99, "Sigma0": 14.99, "Sigma-": 14.99,
       "Xi0": -3.97, "Xi-": -3.97}
NM = {"Lambda": -25.54, "Sigma+": 6.85, "Sigma0": 15.79, "Sigma-": 24.74,
      "Xi0": -12.13, "Xi-": 5.85}


@pytest.mark.parametrize("medium,targets", [("ISM", ISM), ("NM", NM)])
def test_hyperon_potentials(par, medium, targets):
    """U_Y at n_0 for a test particle in nucleonic matter. Exercises the SU(3)
    vector unpacking, the fitted scalar and isovector hyperon couplings, both
    rearrangement terms and the tau_3 = 2 I_3 normalisation at once."""
    beta = 0.0 if medium == "ISM" else -1.0
    point = nuclear_matter(par, par.n_0, beta)
    couplings = par.couplings_at(point.n_B, point.beta)
    for name, published in targets.items():
        U = single_particle_potential(
            couplings, point.fields(), MULTIPLET_OF[name],
            tau3(get_particle(name)), point.Sigma_r)
        assert U == pytest.approx(published, abs=0.01)


def test_sigma_splitting_in_neutron_matter_comes_from_sigma_t(par):
    """U(Sigma-) - U(Sigma+) = 17.9 MeV in NM. The rho contribution is
    negligible (g_rho Sigma = 0.0055), so the splitting is carried by
    (tau_3 - beta) Sigma^t: with tau_3 = +/-2 the gap is 4 Sigma^t."""
    point = nuclear_matter(par, par.n_0, -1.0)
    assert 4.0 * abs(point.Sigma_t) == pytest.approx(NM["Sigma-"] - NM["Sigma+"],
                                                     rel=0.01)


# ---------------------------------------------------------------------------
# Table VI: the nuclear-matter parameters
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key,published,rtol", [
    ("B", -15.40, 2e-3), ("K", 227.06, 2e-3), ("Q", -608.09, 2e-3),
    ("M", 1122.72, 2e-3), ("S", 29.72, 2e-3), ("L", 59.95, 2e-3),
    ("K_sym", -97.32, 2e-3), ("X_p_eq", 0.0336, 2e-3),
    # S_2 is the coefficient of a beta^4-truncated expansion rather than a
    # quantity the model defines, so how much beta^6 behaviour an extraction
    # absorbs moves it by about a percent. That is a definition, not an error.
    ("S_2", 32.44, 1.5e-2),
])
def test_nuclear_matter_parameters(nmp, key, published, rtol):
    assert nmp[key] == pytest.approx(published, rel=rtol)


def test_symmetry_energy_is_non_quadratic(nmp):
    """S - S_2 is NEGATIVE in DID and positive in DD2 and DDB (paper Table VI:
    -2.72 against +1.00 and +0.86). It is why DID's beta-equilibrium proton
    fraction at saturation is 0.034 rather than 0.05, and it comes directly
    from the isospin dependence of the couplings."""
    assert nmp["S"] - nmp["S_2"] < 0.0
    assert nmp["S"] - nmp["S_2"] == pytest.approx(-2.72, abs=0.4)


# ---------------------------------------------------------------------------
# Table VII: the hyperon onsets, and their inverted hierarchy
# ---------------------------------------------------------------------------
def test_hyperon_onsets(par):
    """The paper's own lepton sector: electrons only. Sigma- appears BEFORE
    Lambda, which is the model's headline result -- the usual DD-RMF ordering
    is the other way round -- and Xi0 never appears at all."""
    flags = SpeciesFlags(hyperons=True, muons=False)
    spec = beta_eq_neutrinoless()
    onsets, x0 = {}, None
    for n_B in np.arange(0.30, 1.20, 0.002):
        point = solve_beta_eq_neutrinoless(par, float(n_B), flags, T=0.0, x0=x0)
        assert point.converged
        for name in ("Sigma-", "Lambda", "Xi-", "Xi0"):
            if name not in onsets and point.Y(name) > 1e-6:
                onsets[name] = float(n_B)
        x0 = warm_start(point, spec)
    assert onsets["Sigma-"] == pytest.approx(0.470, abs=0.005)
    assert onsets["Lambda"] == pytest.approx(0.578, abs=0.005)
    assert onsets["Xi-"] == pytest.approx(0.978, abs=0.005)
    assert "Xi0" not in onsets
    assert onsets["Sigma-"] < onsets["Lambda"] < onsets["Xi-"]


def test_muons_delay_the_onsets(par):
    """Not a discrepancy: the paper uses electrons only, and adding the muon
    family moves the Sigma- onset up by about 0.03 fm^-3 because the muons
    take some of the negative charge the Sigma- would otherwise carry. The
    flag must therefore change the answer -- an inert flag would be worse."""
    with_muons = SpeciesFlags(hyperons=True, muons=True)
    point = solve_beta_eq_neutrinoless(par, 0.49, with_muons, T=0.0)
    assert point.converged
    assert point.Y("Sigma-") < 1e-6
    assert point.n_mu > 0.0


# ---------------------------------------------------------------------------
# Figure 8: the speed of sound
# ---------------------------------------------------------------------------
def test_sound_speed_peaks_and_stays_causal(par):
    """DIDY's c_s^2 is non-monotonic, peaking near 0.71 at about 0.66 fm^-3 --
    a purely hadronic model with the peak usually taken as a signature of an
    exotic phase. Read off the paper's Fig. 8, so the gates are loose."""
    flags = SpeciesFlags(hyperons=True, muons=False)
    densities = np.arange(0.3, 1.2, 0.05)
    cs2 = np.array([eos_response(par, "beta_eq_neutrinoless", flags,
                                 n_B=float(n), T=0.0)["cs2_isothermal"]
                    for n in densities])
    assert (cs2 >= 0.0).all() and (cs2 <= 1.0).all()
    assert cs2.max() == pytest.approx(0.71, abs=0.05)
    assert densities[cs2.argmax()] == pytest.approx(0.66, abs=0.1)
    assert cs2[-1] < cs2.max()          # it comes back down
