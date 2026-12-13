"""The colour-superconducting sector: what the flag turns on, what the
enumeration decides, and the two things about gaps that are easy to get wrong.

The pairing machinery itself is `eos.general.pairing`'s and is tested with the
NJL model; what is tested here is this model's use of it -- that the flag is a
switch and not a fork, that colour neutrality is closed inside the phase, and
that the gap sign is a gauge.
"""
import numpy as np
import pytest

from eos.ccdm import (
    Parameters, SpeciesFlags, solve_beta_eq_neutrinoless, state_at,
    thermo_from_mu,
)
from eos.general.pairing import pair_block

N_TEST = 1.5


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def test_csc_off_means_no_gaps_and_no_colour_potentials(par):
    p = solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                   flags=SpeciesFlags(csc=False))
    assert p.converged
    assert p.pattern == "unpaired"
    assert p.Delta == (0.0, 0.0, 0.0)
    assert p.mu_3 == 0.0 and p.mu_8 == 0.0


def test_asking_for_a_pattern_without_the_flag_raises(par):
    """A malformed CALL, not a bad draw."""
    with pytest.raises(ValueError):
        solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                   flags=SpeciesFlags(csc=False),
                                   patterns=("2SC",))


def test_pairing_lowers_the_free_energy(par):
    """Whatever pattern wins, it wins because it lowers f at fixed density.

    If the enumeration ever returned a paired state that did not, the
    comparison would be the wrong way round.
    """
    unpaired = solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                          flags=SpeciesFlags(csc=False))
    paired = solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                        flags=SpeciesFlags(csc=True))
    assert unpaired.converged and paired.converged
    if paired.pattern != "unpaired":
        assert paired.f <= unpaired.f + 1e-9


def test_colour_neutrality_is_closed_inside_the_paired_phase(par):
    """n_3 = n_8 = 0, carried by mu_3 and mu_8 the phase solves for itself.

    They are not conserved charges of a mixed system -- no hadronic phase has
    them -- so `eos.mixed` never learns they exist.
    """
    p = solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                   flags=SpeciesFlags(csc=True))
    assert p.converged
    if p.pattern == "unpaired":
        pytest.skip("the unpaired state won at this point")
    scale = (p.mu_B / 3.0) ** 3 / np.pi ** 2
    assert abs(p._state.n_3) / scale < 1e-9
    assert abs(p._state.n_8) / scale < 1e-9
    assert p.mu_8 != 0.0


def test_colour_densities_vanish_identically_when_unpaired(par):
    """Which is why mu_3 and mu_8 are PINNED rather than solved for there:
    the residual has nothing to push against."""
    st = state_at(par, 0.4 ** 4, 5.0, 40.0, 0.0, np.zeros(3), 1450.0, -30.0,
                  0.0, 0.0, 0.0, 20.0)
    assert st.n_3 == pytest.approx(0.0, abs=1e-9)
    assert st.n_8 == pytest.approx(0.0, abs=1e-9)


def test_zero_gap_reproduces_the_unpaired_state_mode_by_mode(par):
    """Exactly, not to quadrature accuracy.

    The pairing potential is written as a CORRECTION -- a difference from the
    unpaired spectrum -- so it vanishes identically at Delta = 0 and the
    paired code path is the same code path.
    """
    args = (0.4 ** 4, 5.0, 40.0, 0.0)
    unpaired = state_at(par, *args, np.zeros(3), 1450.0, -30.0, 0.0, 0.0, 0.0,
                        20.0)
    via_cfl = state_at(par, *args, np.zeros(3), 1450.0, -30.0, 0.0, 0.0, 0.0,
                       20.0, pattern="CFL")
    assert np.array_equal(via_cfl.n_modes, unpaired.n_modes)
    assert via_cfl.delta_omega == 0.0
    assert via_cfl.pair_cost == 0.0
    assert via_cfl.P_nat == unpaired.P_nat


def test_the_sign_of_each_gap_is_a_gauge():
    """Omega is invariant under flipping any subset of the three gaps.

    Which is why a solve may land on a negative gap, why the enumeration
    cannot be made to prefer one sign by seeding, and why what is REPORTED is
    the magnitude.
    """
    M = np.array([8.0, 8.0, 300.0])
    mu = np.full(9, 470.0)
    base = pair_block(M, mu, np.full(3, 60.0), 20.0, 600.0)
    for signs in ((1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, -1)):
        flipped = pair_block(M, mu, 60.0 * np.array(signs, float), 20.0, 600.0)
        assert flipped.delta_omega == pytest.approx(base.delta_omega,
                                                    rel=1e-14)
        assert flipped.gap_kernel == pytest.approx(
            np.array(signs) * base.gap_kernel, rel=1e-12)


def test_reported_gaps_are_magnitudes(par):
    p = solve_beta_eq_neutrinoless(par, N_TEST, 0.0,
                                   flags=SpeciesFlags(csc=True))
    assert p.converged
    assert all(d >= 0.0 for d in p.Delta)


def test_the_gap_sits_in_the_calibrated_window(par):
    """The shipped G_D was calibrated to the specification's 20-150 MeV."""
    st, ok, _ = thermo_from_mu(par, 1450.0, -30.0, 0.0, 0.0,
                               branch="restored", pattern="CFL")
    assert ok
    assert 20.0 <= np.max(np.abs(st.Delta)) <= 150.0


def test_a_gapped_phase_freezes_out(par):
    """The entropy of a gapped phase is exponentially suppressed at low T --
    but only where the Fermi surfaces MATCH."""
    mu = np.full(9, 470.0)
    from eos.ccdm.thermodynamics import mode_thermo

    def ratio(M_star):
        M = np.asarray(M_star, float)
        block = pair_block(M, mu, np.full(3, 60.0), 5.0, par.Lambda)
        unpaired = sum(mode_thermo(mu[j], M[j // 3], 5.0).s for j in range(9))
        return abs(unpaired + block.delta_s) / abs(unpaired)

    assert ratio([8.0, 8.0, 8.0]) < 1e-3
    # a large strange mass mismatches the Fermi surfaces and the suppression
    # largely goes away -- the physics of a mismatched superconductor
    assert ratio([8.0, 8.0, 300.0]) > 0.1


# --------------------------------------------------------------------------
# The restriction, through the table path
# --------------------------------------------------------------------------
def test_table_branch_restriction_draws_one_branch(par):
    """eos_table(branches=('restored',)) is a single-branch isotherm.

    Restricting the branch is how the deconfined curve is drawn on its own,
    without the 'partial' root's first-order structure -- previously possible
    only point by point through eos_point.
    """
    from eos.ccdm import SpeciesFlags, eos_table
    from eos.ccdm.table import rows_from_result

    table = eos_table(par, "beta_eq_neutrinoless", SpeciesFlags(csc=False),
                      {"nB": np.array([1.45, 1.55]), "T": np.array([0.0])},
                      branches=("restored",))
    rows = rows_from_result(table)
    assert len(rows) == 2
    assert all(row["branch"] == "restored" for row in rows)


def test_table_restriction_is_validated_at_construction(par):
    """A malformed restriction raises when the table is REQUESTED, not inside
    the sweep where skip_errors would swallow it point by point."""
    from eos.ccdm import SpeciesFlags, eos_table

    with pytest.raises(ValueError):
        eos_table(par, "beta_eq_neutrinoless", SpeciesFlags(csc=False),
                  {"nB": np.array([1.5]), "T": np.array([0.0])},
                  branches=("confined",))     # a fixed-POTENTIAL candidate only
    with pytest.raises(ValueError):
        eos_table(par, "beta_eq_neutrinoless", SpeciesFlags(csc=False),
                  {"nB": np.array([1.5]), "T": np.array([0.0])},
                  patterns=("2SC",))          # needs csc=True
