"""Two pairing patterns of ONE NJL parameter set, constructed through the
engine: the 2SC -> CFL transition as Maxwell and as Gibbs.

The transition this pins is not between two models. It is between two pairing
patterns of one functional, and `Phase` declares that shape supported: the pair is labelled
positionally and `name` is what tells the two apart. So no new API is needed --
`njl_phase` with the enumeration HELD to one pattern is a branch, and two of
them are a pair.

Why hold it. Left open, `njl_phase` re-picks the highest-pressure pattern at
every call, so the quark phase function has a STEP in mu_B where the winner
changes, and the mixed residual is finite-differenced across it: measured, the
Newton stalls at a residual of 7e-2. A branch is what a construction needs, and
a branch is one pattern.

WHY BOTH CONSTRUCTIONS EXIST HERE. Two charges are conserved -- B and C
(strangeness is not: weak equilibrium sets mu_S = 0, and the colour charges are
local constraints closed inside each phase) -- so the choice between local and
global neutrality is real physics rather than a numerical convenience. It is
visible in the phases themselves: 2SC neutralizes at mu_e = 242 MeV carrying
Y_C ~ 0.08 against its electrons, while CFL is neutral by construction at
mu_e = 0 with no electrons at all. eta = 1 gives each phase its own leptons
(one pressure, a density jump); eta = 0 shares them (a mixed phase over a
density range, with P rising through it).

COST. A paired NJL call runs a full internal Newton behind a Bogoliubov-de
Gennes diagonalisation at every quadrature node, so `locate_window` on this
pair does not finish in any useful time (measured: 30 minutes of CPU without
completing its probe scan). These solves are therefore SEEDED from the Maxwell
point, and the
Maxwell point itself is pinned in `test_locate_maxwell.py` rather than located
again here.
"""
import numpy as np
import pytest

from eos.mixed import beta_eq_neutrinoless, solve
from eos.mixed.adapters import njl_phase
from eos.mixed.solver import mixed_slots, sweep
from eos.mixed.species import SpeciesFlags as MixedFlags
from eos.njl import Parameters, SpeciesFlags

SPEC = beta_eq_neutrinoless()
SPECIES = MixedFlags()

#: The eta = 1 point of this pair, measured on python.org 3.14.2 / numpy 2.3.5
#: by `locate_maxwell` and pinned by
#: `test_locate_maxwell.py::test_maxwell_finds_a_phase_that_neutralizes_without_leptons`.
#: Used here as a SEED, not as a reference: what these tests assert is the
#: behaviour of the eta < 1 family, and a seed that is merely close enough is
#: doing its whole job. Locating it again would cost eight minutes a run.
MU_B_TRANS = 1369.78          # MeV, equal on both branches (the beta closure)
P_TRANS = 163.179             # MeV/fm^3
N_B_LO, N_B_HI = 0.5828, 0.7358   # fm^-3, the window edges
MU_E_LO, MU_E_HI = 242.11, 0.0    # MeV; the CFL side carries no electrons


@pytest.fixture(scope="module")
def pair():
    """2SC and CFL as the low- and high-density branch of one parameter set."""
    par = Parameters.named("rg_njl1")
    flags = SpeciesFlags(csc=True, muons=False)
    return (njl_phase(par, flags, patterns=("2SC",), backend="fast"),
            njl_phase(par, flags, patterns=("CFL",), backend="fast"))


def _seeded(pair, eta, n_B):
    """One mixed solve from the Maxwell endpoints, with the invariants on.

    `check_consistency=True` is the physics gate: it asserts mechanical
    equilibrium and the whole-mixture Euler identity (CLAUDE.md section 8), so
    a solve that returns at all has already been checked.
    """
    seed = {"mu_B_H": MU_B_TRANS, "mu_B_Q": MU_B_TRANS, "chi": 0.5,
            "mu_eL_H": MU_E_LO, "mu_eL_Q": MU_E_HI,
            "mu_eG": 0.5 * (MU_E_LO + MU_E_HI)}
    slots = mixed_slots(SPEC, eta, pair)
    return solve(pair, float(n_B), eta, SPEC, species=SPECIES,
                 x0=[seed[s] for s in slots], n_B_guess=N_B_LO,
                 check_consistency=True)


def test_the_pair_is_two_branches_of_one_functional(pair):
    """Both slots physical, both seeds root-choosing, and named apart."""
    two, cfl = pair
    assert two.potential_kind == cfl.potential_kind == "physical"
    assert two.seed_cacheable is False and cfl.seed_cacheable is False
    assert mixed_slots(SPEC, 0.5, pair)[:2] == ("mu_B_H", "mu_B_Q")


@pytest.mark.slow
def test_gibbs_mixed_phase_exists_between_the_patterns(pair):
    """eta = 0: a genuine mixed phase, with chi rising and P rising with it.

    The signature that separates Gibbs from Maxwell is the pressure. Sharing
    the leptons lets the two phases sit at different charge, so the mixture has
    a degree of freedom the single-phase construction does not, and P is NOT
    constant across the window -- it rises, and it rises ABOVE the eta = 1
    plateau, which is what makes the mixed phase the stable one when the
    surface tension permits it.

    Driven by `sweep` rather than by one seeded solve per density. The seed
    below is the Maxwell point rounded to the digits this file records, and
    this pair is stiff enough that the rounding alone can cost a cold solve:
    solved point by point, the lowest density stalls at a residual of 1e+6
    from the rounded seed while the same density converges in 38 s from the
    unrounded one. A sweep does not care -- each point is seeded from the
    previous solved state, and a missed step is bisected -- which is why the
    engine has one. `nH0` is what its docstring asks for whenever the seed
    comes from inside the window: the first phase's OWN density, not the
    total.

    The invariants are gated in the next test, which solves inside this window
    with `check_consistency=True`; `sweep` turns that check off by design.
    """
    grid = N_B_LO + np.array([0.35, 0.45, 0.55, 0.65]) * (N_B_HI - N_B_LO)
    seed = {"mu_B_H": MU_B_TRANS, "mu_B_Q": MU_B_TRANS, "chi": 0.5,
            "mu_eL_H": MU_E_LO, "mu_eL_Q": MU_E_HI,
            "mu_eG": 0.5 * (MU_E_LO + MU_E_HI)}
    slots = mixed_slots(SPEC, 0.0, pair)
    rows = sweep(pair, grid, 0.0, SPEC, species=SPECIES,
                 x0=[seed[s] for s in slots], nH0=N_B_LO)

    solved = [r for r in rows if r is not None and r.converged]
    assert len(solved) >= 3, f"the sweep solved {len(solved)} of {len(grid)}"
    assert all(r.in_mixed_phase for r in solved), [r.chi for r in solved]

    chi = [r.chi for r in solved]
    P = [r.P for r in solved]
    assert chi == sorted(chi), f"chi is not rising with n_B: {chi}"
    assert P == sorted(P), f"P is not rising through the window: {P}"
    # ... and it rises above the eta = 1 plateau, which is the Gibbs statement
    assert max(P) > P_TRANS


@pytest.mark.slow
def test_the_quark_side_stays_in_the_pattern_it_was_held_to(pair):
    """A held branch must not quietly become the other one.

    The CFL slot carries three gaps and the 2SC slot one; if the high-density
    phase had collapsed onto a 2SC root the mixed state would be a transition
    from 2SC to 2SC, reported as though it were a transition.
    """
    r = _seeded(pair, 0.0, 0.5 * (N_B_LO + N_B_HI))
    gaps_Q = [r.th_Q.fields[f"Delta_{i}"] for i in (1, 2, 3)]
    gaps_H = [r.th_H.fields[f"Delta_{i}"] for i in (1, 2, 3)]
    assert all(abs(g) > 1.0 for g in gaps_Q), f"CFL slot is not CFL: {gaps_Q}"
    assert abs(gaps_H[0]) < 1.0 and abs(gaps_H[1]) < 1.0, gaps_H
    assert abs(gaps_H[2]) > 1.0, f"2SC slot has no u-d gap: {gaps_H}"
    # colour neutrality is closed inside each phase, and never reaches the
    # engine: it appears as a field on both sides and nowhere in the slots
    for block in (r.th_H, r.th_Q):
        assert "mu_3" in block.fields and "mu_8" in block.fields
    assert not any(s.startswith("mu_3") or s.startswith("mu_8")
                   for s in mixed_slots(SPEC, 0.0, pair))


@pytest.mark.slow
def test_eta_moves_the_state_it_does_not_break_it(pair):
    """The eta family runs on this pair, not only its endpoints.

    eta = 0.5 keeps both local lepton domains AND the global one, which is a
    larger unknown vector than either endpoint solves; that it converges here
    is what says the pair drives the same residual as every other pairing.
    """
    n_B = 0.5 * (N_B_LO + N_B_HI)
    gibbs = _seeded(pair, 0.0, n_B)
    half = _seeded(pair, 0.5, n_B)
    assert half.in_mixed_phase
    assert mixed_slots(SPEC, 0.5, pair) != mixed_slots(SPEC, 0.0, pair)
    # the two closures are different physics, so they land on different states
    assert abs(half.chi - gibbs.chi) > 1e-6 or abs(half.P - gibbs.P) > 1e-6
