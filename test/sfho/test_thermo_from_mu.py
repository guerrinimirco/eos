"""sfho's phase-adapter surface: the matter block at given potentials.

`thermo_from_mu` is the SFHo counterpart of dd2's function of the same
name, with the physical mu_B entering directly (constant couplings, no
rearrangement). The round-trip test is the definition of correctness here: a
state solved by sfho's own mode solvers, re-entered through its conserved-
charge potentials, must reproduce the same matter block.
"""
import pytest

from eos.sfho.parameters import Parameters
from eos.sfho.species import SpeciesFlags
from eos.sfho.solver import solve_beta_eq_neutrinoless, solve_fixed_yc
from eos.sfho.thermodynamics import thermo_from_mu

PAR = Parameters.named("SFHo_2fam_phi")


@pytest.mark.parametrize("n_B", [0.16, 0.3, 0.5])
def test_round_trip_through_beta_equilibrium(n_B):
    flags = SpeciesFlags()
    p = solve_beta_eq_neutrinoless(PAR, n_B, flags, T=0.0)
    assert p.converged
    th = thermo_from_mu(PAR, flags, p.matter.mu_B, p.matter.mu_C, p.matter.mu_S, T=0.0,
                              n_B_guess=n_B)
    assert th.n_B == pytest.approx(p.n_B, rel=1e-8)
    assert th.mu_B == p.matter.mu_B                      # physical, echoed unchanged


def test_round_trip_with_hyperons_at_fixed_yc():
    flags = SpeciesFlags(hyperons=True)
    p = solve_fixed_yc(PAR, 0.5, 0.3, flags, T=0.0, leptons=False)
    assert p.converged
    th = thermo_from_mu(PAR, flags, p.matter.mu_B, p.matter.mu_C, p.matter.mu_S, T=0.0,
                              n_B_guess=0.5)
    assert th.n_B == pytest.approx(p.n_B, rel=1e-8)
    assert th.n_C / th.n_B == pytest.approx(0.3, rel=1e-8)


def test_deterministic_and_stateful_returns():
    flags = SpeciesFlags()
    a = thermo_from_mu(PAR, flags, 1000.0, -100.0, T=0.0, n_B_guess=0.3)
    b = thermo_from_mu(PAR, flags, 1000.0, -100.0, T=0.0, n_B_guess=0.3)
    assert a.P == b.P and a.n_B == b.n_B
    th, state = thermo_from_mu(PAR, flags, 1000.0, -100.0, T=0.0,
                                     n_B_guess=0.3, return_state=True)
    assert th.P == a.P
    assert len(state["x_phase"]) == 4             # [sigma, omega, rho, phi]


def test_failure_is_a_loud_runtime_error():
    flags = SpeciesFlags()
    with pytest.raises(RuntimeError):
        # far outside any physical regime: no field solution to find
        thermo_from_mu(PAR, flags, -5000.0, 4000.0, T=0.0,
                             n_B_guess=1e6)
