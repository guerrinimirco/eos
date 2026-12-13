"""The thermal meson gas crosses the phase-adapter contract, and is refused.

Bose-Einstein condensation is not implemented anywhere in this repository.
`solve_bose_jel` caps mu*_j at m_j rather than diverging, so a condensed gas
does not blow up -- it quietly stops absorbing charge and reports an entropy
that drifts negative, while every solve around it converges beautifully. Each
model therefore refuses such a state in its own idiom (dd2 raises, sfho reports
`converged=False`), and `eos.mixed` has to be able to do the same for a phase
it can only see through `PhaseThermo`.

That is what `PhaseThermo.condensation` is for, and these tests pin the two
halves of it: the adapter carries the number out, and the mixed solve refuses
on it.
"""
import pytest

from eos.dd2.parameters import Parameters
from eos.dd2.species import SpeciesFlags
from eos.mixed import beta_eq_neutrinoless, solve
from eos.mixed.adapters import default_pair, hadronic_phase, quark_phase

PAR = Parameters.default()
GAS = SpeciesFlags(hyperons=False, muons=True, thermal_mesons=True)
NO_GAS = SpeciesFlags(hyperons=False, muons=True)
PAIR = default_pair(PAR, GAS)


def test_adapter_carries_condensation_across_the_contract():
    """The hadronic block reports the gas's |mu*|/m; the quark block reports 0.

    A quark phase has no meson gas at all, so 0 there is the physical answer
    rather than a missing value -- which is why the field is on the shared
    record with that default rather than being hadron-specific.
    """
    hot = hadronic_phase(PAR, GAS, 1000.0, -100.0, 0.0, T=20.0, n_B_guess=0.5)
    cold = hadronic_phase(PAR, NO_GAS, 1000.0, -100.0, 0.0, T=20.0,
                          n_B_guess=0.5)
    assert hot.condensation > 0.0
    assert cold.condensation == 0.0
    assert quark_phase(400.0, 400.0, 400.0, T=20.0).condensation == 0.0


def test_the_gas_moves_the_phase_charge():
    """Not a spectator: pi+ and pi- carry electric charge, so switching the
    gas on at the same potentials changes n_C. If this ever reads equal, the
    gas has been dropped from the charge bookkeeping (CLAUDE.md section 2)."""
    hot = hadronic_phase(PAR, GAS, 1000.0, -100.0, 0.0, T=20.0, n_B_guess=0.5)
    cold = hadronic_phase(PAR, NO_GAS, 1000.0, -100.0, 0.0, T=20.0,
                          n_B_guess=0.5)
    assert hot.n_C != cold.n_C


@pytest.mark.parametrize("T", [20.0, 40.0])
def test_a_condensed_hadronic_phase_is_refused(T):
    """The refusal comes from the MIXED solve, not from a seed happening to
    raise first.

    It used to come from the seed, by accident: both `default_guess` and
    `adapters.hadronic_seed` built their starting configuration with a full
    beta-equilibrium dd2 solve carrying the meson flags, and dd2 raises on a
    condensed gas. That looked like protection and was not -- it was a seed
    failing for a reason that had nothing to do with seeding, and it fired on
    the BETA-EQUILIBRIUM gas rather than on the mixed phase's own.
    """
    with pytest.raises(ValueError, match="Bose-condenses"):
        solve(PAIR, 0.7, 0.5, beta_eq_neutrinoless(), T=T)


def test_a_subcritical_gas_is_solvable():
    """The complement, and the reason the seed fix matters.

    At T = 60 MeV the mixed phase's own gas sits at |mu*|/m ~ 0.72 -- inside
    the model -- while the beta-equilibrium gas at the same density is still
    condensed. The old seed refused this point on the strength of a state that
    was not the one being solved, so the whole engine was unusable with a
    thermal gas. It now solves and reports the ratio.
    """
    result = solve(PAIR, 0.7, 0.5, beta_eq_neutrinoless(), T=60.0)
    assert result.converged
    assert 0.0 < result.th_H.condensation < 1.0
    assert result.th_Q.condensation == 0.0
