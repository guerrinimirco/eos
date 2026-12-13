"""The CSS pressure and everything derived from it, in closed form.

    P(mu)   = B [ (mu/mu0)^(1+1/cs2) - 1 ]
    n_B(mu) = dP/dmu = (B (1+cs2)/(cs2 mu0)) (mu/mu0)^(1/cs2)
            = n0 (mu/mu0)^(1/cs2)
    eps(mu) = mu n_B - P = (B/cs2) (mu/mu0)^(1+1/cs2) + B
    c_s^2   = dP/deps = (dP/dmu)/(d eps/dmu) = n_B/(mu dn_B/dmu) = cs2

with mu the BARYON chemical potential and B = eps_star cs2/(1+cs2). At mu0,
P = 0, n_B = n0 = eps_star/mu0 and eps = eps_star; eliminating mu gives
P = cs2 (eps - eps_star). T = 0 is the only temperature, so s = 0 and f = eps.

Thermodynamic consistency is by construction: n_B is the derivative of P and
eps is its Legendre transform, so the Euler relation eps + P = mu_B n_B holds
identically.

The density inverse is a closed form too, mu(n_B) = mu0 (n_B/n0)^cs2, so this
module both takes a chemical potential and returns one. Units are fm-based:
mu in MeV, n_B in fm^-3, P and eps in MeV/fm^3.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Thermo:
    """Everything at one chemical potential."""
    mu_B: float
    n_B: float
    P: float
    eps: float
    cs2: float


def pressure(mu_B, par):
    """P(mu_B) [MeV/fm^3]. Negative below mu0: matter under tension."""
    return par.B * ((mu_B / par.mu0) ** (1.0 + 1.0 / par.cs2) - 1.0)


def baryon_density(mu_B, par):
    """n_B = dP/dmu_B [fm^-3]."""
    return par.n0 * (mu_B / par.mu0) ** (1.0 / par.cs2)


def energy_density(mu_B, par):
    """eps = mu_B n_B - P [MeV/fm^3]."""
    return mu_B * baryon_density(mu_B, par) - pressure(mu_B, par)


def sound_speed_squared(mu_B, par):
    """c_s^2 = dP/deps, the parameter itself at every mu_B."""
    return par.cs2


def mu_from_nB(n_B, par):
    """The closed-form inverse of n_B(mu_B) [MeV]."""
    return par.mu0 * (n_B / par.n0) ** par.cs2


def thermo_from_mu(mu_B, par):
    """The full record at one chemical potential."""
    return Thermo(mu_B=mu_B, n_B=baryon_density(mu_B, par),
                  P=pressure(mu_B, par), eps=energy_density(mu_B, par),
                  cs2=par.cs2)
