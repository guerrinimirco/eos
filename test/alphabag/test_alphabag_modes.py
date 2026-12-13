"""The four equilibrium modes of alphaBag, and what each one closes.

One test per statement the model makes about itself, so a failure names the
physics rather than a number.
"""
import numpy as np
import pytest

from eos.alphabag import (
    MODE_FRACTIONS, Parameters, SpeciesFlags,
    solve_beta_eq_neutrinoless, solve_beta_eq_neutrino_trapped,
    solve_fixed_yc, solve_fixed_yc_ys, thermo_from_mu,
)
from eos.general.solve import RESIDUAL_TOL
from eos.general.thermodynamics_leptons import electron_thermo

PAR = Parameters.default()
DENSITIES = (0.45, 0.80, 1.30)

#: Three flavours and no phase-common gas. Every check below reads a
#: composition or a potential, which none of those gases touches, and the two
#: that do read P take the flags they name.
N = SpeciesFlags()

#: How tightly a mode's own conditions are expected to hold at its solution.
#: This is the solver's convergence gate: a state is accepted only when every
#: residual, divided by the scale of the quantity it balances, is under
#: RESIDUAL_TOL, so the closures must hold to that. It was 1e-8 while
#: `converged` was scipy's own success flag, which accepted the trapped mode's
#: lepton-fraction row at 3.5e-09.
CLOSURE_TOL = RESIDUAL_TOL


def test_the_four_spec_modes_are_all_offered_plus_the_paired_phase():
    """alphaBag closes every mode of CLAUDE.md section 3 -- it has a strange
    degree of freedom, so fixed_YC_YS is meaningful here where it is not in a
    nucleonic model -- and carries CFL alongside them as a phase."""
    assert set(MODE_FRACTIONS) == {
        "beta_eq_neutrinoless", "beta_eq_neutrino_trapped",
        "fixed_YC", "fixed_YC_YS", "cfl"}
    assert MODE_FRACTIONS["cfl"] == ("Delta0",)


@pytest.mark.parametrize("n_B", DENSITIES)
@pytest.mark.parametrize("T", (0.0, 10.0, 50.0))
def test_beta_equilibrium_closes_its_own_conditions(n_B, T):
    r = solve_beta_eq_neutrinoless(PAR, n_B, T, N)
    assert r.converged
    assert r.n_B == pytest.approx(n_B, rel=CLOSURE_TOL)
    assert r.mu_C + r.mu_e == pytest.approx(
        0.0, abs=CLOSURE_TOL * abs(r.mu_B))
    assert r.mu_S == pytest.approx(0.0, abs=CLOSURE_TOL * abs(r.mu_B))
    assert r.Y_C * n_B == pytest.approx(r.n_e, abs=CLOSURE_TOL * n_B)


@pytest.mark.parametrize("n_B", DENSITIES)
def test_trapped_neutrinos_conserve_the_electron_family(n_B):
    Y_Le = 0.4
    r = solve_beta_eq_neutrino_trapped(PAR, n_B, Y_Le, 30.0, N)
    assert r.converged
    assert (r.n_e + r.n_nu) / n_B == pytest.approx(Y_Le, abs=CLOSURE_TOL)
    assert r.mu_C + r.mu_e - r.mu_nu == pytest.approx(
        0.0, abs=CLOSURE_TOL * abs(r.mu_B))
    assert r.Y_Le == pytest.approx(Y_Le, abs=CLOSURE_TOL)
    # A trapped family holds the neutrino potential up and the matter
    # proton-rich relative to the free-streaming case at the same point.
    free = solve_beta_eq_neutrinoless(PAR, n_B, 30.0, N)
    assert r.mu_nu > 0.0
    assert r.Y_C > free.Y_C


@pytest.mark.parametrize("Y_C", (0.0, 0.3))
@pytest.mark.parametrize("n_B", DENSITIES)
def test_fixed_yc_imposes_the_non_leptonic_charge(Y_C, n_B):
    r = solve_fixed_yc(PAR, n_B, Y_C, 10.0, N, leptons=False)
    assert r.converged
    assert r.Y_C == pytest.approx(Y_C, abs=CLOSURE_TOL)
    assert r.n_B == pytest.approx(n_B, rel=CLOSURE_TOL)
    assert r.mu_S == pytest.approx(0.0, abs=CLOSURE_TOL * abs(r.mu_B))
    assert r.n_e == 0.0                 # the phase is left charged


@pytest.mark.parametrize("Y_C", (0.0, 0.3))
def test_the_electron_gas_is_added_without_disturbing_the_quarks(Y_C):
    """leptons=True is a gas laid on top, not a fifth equation: the quark
    state is identical and only P, eps and s move."""
    charged = solve_fixed_yc(PAR, 0.8, Y_C, 10.0, N, leptons=False)
    neutral = solve_fixed_yc(PAR, 0.8, Y_C, 10.0, N, leptons=True)
    for a, b in ((charged.mu_u, neutral.mu_u), (charged.mu_d, neutral.mu_d),
                 (charged.mu_s, neutral.mu_s), (charged.n_u, neutral.n_u)):
        assert a == b
    n_C = neutral.Y_C * neutral.n_B
    assert neutral.n_e == pytest.approx(n_C, rel=1e-8, abs=1e-12)
    assert neutral.P >= charged.P


@pytest.mark.parametrize("Y_S", (0.0, 0.5, 1.0))
def test_fixed_yc_ys_imposes_strangeness_and_lets_mu_S_float(Y_S):
    r = solve_fixed_yc_ys(PAR, 0.8, 0.0, Y_S, 10.0, N)
    assert r.converged
    assert r.Y_S == pytest.approx(Y_S, abs=CLOSURE_TOL)
    assert r.Y_C == pytest.approx(0.0, abs=CLOSURE_TOL)
    if Y_S not in (0.0,):
        # Strangeness equilibrium is NOT imposed here, so mu_S is an output.
        assert r.mu_S != 0.0


def test_S_is_plus_one_per_s_quark():
    """This repository's convention, opposite to the PDG. n_S = n_s exactly."""
    block = thermo_from_mu(400.0, 420.0, 440.0, 20.0, PAR)
    assert block.n_S == block.n_s
    assert block.n_S > 0.0


def test_the_muon_family_raises_rather_than_being_ignored():
    with pytest.raises(NotImplementedError, match="muon"):
        SpeciesFlags(muons=True)


@pytest.mark.parametrize("flag", ("hyperons", "deltas", "thermal_mesons"))
def test_hadronic_sectors_are_meaningless_here_and_say_so(flag):
    with pytest.raises(NotImplementedError, match="deconfined"):
        SpeciesFlags(**{flag: True})


def test_parameters_are_arguments_and_two_sets_do_not_interfere():
    soft = Parameters(name="soft", B4=145.0)
    stiff = Parameters(name="stiff", B4=180.0)
    P_soft = solve_beta_eq_neutrinoless(soft, 0.8, 0.0, N).P
    P_stiff = solve_beta_eq_neutrinoless(stiff, 0.8, 0.0, N).P
    # A bigger bag costs more pressure, by exactly the difference in B.
    from eos.general.physics_constants import hc3
    assert P_soft - P_stiff == pytest.approx(
        (stiff.B - soft.B) / hc3, rel=1e-6)
    assert Parameters.default().B4 == 165.0      # neither call moved it


def test_the_default_set_is_frozen_and_picklable():
    import pickle
    par = Parameters.default()
    assert pickle.loads(pickle.dumps(par)) == par
    with pytest.raises(Exception):
        par.B4 = 1.0
