"""
DID's thermal meson potentials are differences of the baryons' own effective
potentials (Lavagno, Phys. Rev. C 81, 044909, eqs. 27-29), in DID's
tau_3 = +/-1 convention:

    mu*_pi+ = nu_p - nu_n,  mu*_K+ = nu_p - nu_Lambda,  mu*_K0 = nu_n - nu_Lambda

Up to 374e4f9 the rho coefficients were those of t3 = +/-1/2, half of every
rho shift. Compared at phi = 0 and Sigma^t = 0: the gas takes no
rearrangement by design, and the kaon's phi shift is a recorded omission
(docs/DEFERRED.md).
"""
import pytest

from eos.did import Fields, Parameters, SpeciesFlags, species_table
from eos.did.thermodynamics import effective_potentials, meson_potentials


@pytest.mark.parametrize("n_B, beta", [(0.16, -0.6), (0.5, -0.3)])
def test_meson_potentials_are_baryon_differences(n_B, beta):
    par = Parameters.default()
    flags = SpeciesFlags(hyperons=True)
    fields = Fields(sigma=40.0, omega=180.0, rho=-12.0, phi=0.0, beta=beta,
                    Sigma_t=0.0, n_B=n_B)
    couplings = par.couplings_at(n_B, beta)
    mu_C, mu_S = -120.0, 40.0
    nu = effective_potentials(species_table(flags), couplings, fields,
                              950.0, mu_C, mu_S)
    pi, K_plus, K_zero = meson_potentials(couplings, fields, mu_C, mu_S)
    assert pi == pytest.approx(nu["p"] - nu["n"], abs=1e-12)
    assert K_plus == pytest.approx(nu["p"] - nu["Lambda"], abs=1e-12)
    assert K_zero == pytest.approx(nu["n"] - nu["Lambda"], abs=1e-12)
