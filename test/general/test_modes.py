"""A mode is a declaration, and the weak-equilibrium relations are written once.

Two things are being pinned. First, that the four named modes of CLAUDE.md §3
are four *configurations* — the unknowns and the conditions come out of the
declaration, so adding a mode means declaring one, not writing another
residual. Second, that the relations themselves reproduce the repository's
conventions: beta equilibrium reads mu_C + mu_e = 0 because mu_C = mu_p - mu_n,
and the muon family tracks the electron one through muon decay.
"""
import pickle

import pytest

from eos.general.modes import (
    Conservation, ModeSpec, beta_eq_neutrinoless, beta_eq_neutrino_trapped,
    charge_conditions, charge_unknowns, electron_potential, fixed_YC,
    fixed_YC_YS, has_leptons, muon_potential, strangeness_potential,
)


# ------------------------------------------------- the four modes of §3 --
def test_beta_equilibrium_makes_nothing_an_unknown():
    """Only baryon number is conserved, and n_B fixes that. Neutrality is the
    one condition, and it is what determines the charge potential."""
    spec = beta_eq_neutrinoless()
    assert charge_unknowns(spec) == ()
    assert charge_conditions(spec) == ("neutrality",)
    assert has_leptons(spec)


def test_trapping_the_electron_family_frees_its_neutrino_potential():
    spec = beta_eq_neutrino_trapped(0.4)
    assert charge_unknowns(spec) == ("mu_nue",)
    assert charge_conditions(spec) == ("Y_Le", "neutrality")
    assert spec.targets["Y_Le"] == 0.4


def test_trapping_both_families_adds_the_muon_neutrino():
    spec = beta_eq_neutrino_trapped(0.4, Y_Lmu=0.05)
    assert charge_unknowns(spec) == ("mu_nue", "mu_numu")
    assert charge_conditions(spec) == ("Y_Le", "Y_Lmu", "neutrality")


@pytest.mark.parametrize("leptons, conditions", [
    (True, ("Y_C", "neutrality")),
    (False, ("Y_C",)),
])
def test_fixed_yc_has_two_flavours(leptons, conditions):
    """leptons=False is a charged slice of matter with no neutrality condition
    at all — what a mixed-phase construction needs per pure phase before
    imposing GLOBAL neutrality."""
    spec = fixed_YC(0.3, leptons=leptons)
    assert charge_unknowns(spec) == ("mu_C",)
    assert charge_conditions(spec) == conditions
    assert has_leptons(spec) is leptons


def test_fixing_strangeness_makes_mu_S_an_unknown():
    # `leptons=True` named: it defaults False (ticket 91), and the
    # neutrality condition below is the leptons'.
    spec = fixed_YC_YS(0.5, 0.0, leptons=True)
    assert charge_unknowns(spec) == ("mu_C", "mu_S")
    assert charge_conditions(spec) == ("Y_C", "Y_S", "neutrality")
    with pytest.raises(ValueError, match="mu_S is an unknown"):
        strangeness_potential(spec)


def test_the_unknowns_and_the_conditions_stay_in_step():
    """The charge sector must be square: one unknown per fixed fraction. The
    extra neutrality row is matched by mu_e, which the model carries."""
    for spec in (beta_eq_neutrinoless(), beta_eq_neutrino_trapped(0.4),
                 fixed_YC(0.3), fixed_YC(0.3, leptons=False),
                 fixed_YC_YS(0.5, 0.0), fixed_YC_YS(0.5, 0.0, leptons=False)):
        n_rows = len(charge_conditions(spec)) - int(has_leptons(spec))
        assert len(charge_unknowns(spec)) == n_rows


# ------------------------------------------------------------- validation --
def test_a_declaration_that_cannot_mean_anything_raises():
    with pytest.raises(ValueError, match="no Y_C target"):
        ModeSpec(C=Conservation.FIXED)
    with pytest.raises(ValueError, match="meaningless"):
        ModeSpec(targets={"Y_S": 0.1})
    with pytest.raises(ValueError, match="not a defined mode"):
        ModeSpec(L_mu=Conservation.FIXED, targets={"Y_Lmu": 0.05})
    with pytest.raises(ValueError, match="fixed-fraction"):
        ModeSpec(leptons=False)


def test_a_mode_survives_a_worker_process():
    """CLAUDE.md §6 — and the immutability has to survive with it."""
    spec = fixed_YC_YS(0.5, 0.1, leptons=False)
    back = pickle.loads(pickle.dumps(spec))
    assert back == spec
    assert dict(back.targets) == {"Y_C": 0.5, "Y_S": 0.1}
    with pytest.raises(TypeError):
        back.targets["Y_C"] = 9.0


# ------------------------------------- the relations, written once for all --
def test_beta_equilibrium_is_the_repository_sign_convention():
    """mu_C = mu_p - mu_n, so free-streaming beta equilibrium is
    mu_C + mu_e = 0. A sign slip here inverts the electron fraction."""
    assert electron_potential(mu_C=-180.0) == pytest.approx(180.0)
    assert electron_potential(mu_C=-180.0) + (-180.0) == pytest.approx(0.0)


def test_trapped_neutrinos_shift_the_electron_potential():
    """mu_C + mu_e = mu_nue."""
    assert electron_potential(mu_C=-180.0, mu_nue=50.0) == pytest.approx(230.0)


@pytest.mark.parametrize("mu_nue, mu_numu, expected", [
    (0.0, 0.0, 200.0),      # transparent: mu_mu = mu_e
    (50.0, 0.0, 150.0),     # electron family trapped, muon neutrinos escape
    (50.0, 20.0, 170.0),    # both trapped
])
def test_muon_decay_equilibrium(mu_nue, mu_numu, expected):
    """mu- <-> e- + nu_e_bar + nu_mu gives mu_mu = mu_e - mu_nue + mu_numu.

    The middle case is the one that matters: with only the electron family
    trapped the muon potential is NOT equal to the electron potential, which
    is the relation a model hard-coding mu_mu = mu_e would get wrong.
    """
    assert muon_potential(200.0, mu_nue, mu_numu) == pytest.approx(expected)


def test_strangeness_equilibrates_unless_it_is_held():
    """Strangeness-changing weak reactions are fast on any astrophysical
    timescale, so mu_S = 0 wherever Y_S is not imposed."""
    assert strangeness_potential(beta_eq_neutrinoless()) == 0.0
    assert strangeness_potential(fixed_YC(0.3)) == 0.0
