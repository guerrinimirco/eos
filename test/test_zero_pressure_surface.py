"""`zero_pressure_point` and the `two_flavour` flag, across the quark models.

Cross-model because the whole point of both is that they are the SAME name and
the same meaning in every quark model (CLAUDE.md sections 4 and 13), which is a
claim no single model's test directory can make. The per-model physics lives in
each `verify/` suite; what is pinned here is the uniformity, the refusals, and
the one golden number.
"""
import importlib

import pytest

from eos.general.physics_constants import E_per_A_iron

#: The models that carry a flavour content to choose.
QUARK_MODELS = ("vmit", "alphabag", "njl", "ccdm", "abpr")

#: The models with an unpaired phase, and therefore with a two-flavour arm.
#: `abpr` is `cfl` and nothing else, so it has none by construction.
UNPAIRED = ("vmit", "alphabag", "njl", "ccdm")

#: The three-flavour surface of the shipped ABPR set, MeV. A golden reference
#: (CLAUDE.md section 12), stated in `eos/abpr/parameters.py` and in that
#: model's `verify/` suite before this ticket existed.
ABPR_GOLDEN_E_PER_A = 831.5839


def model(name):
    return importlib.import_module(f"eos.{name}")


@pytest.mark.parametrize("name", QUARK_MODELS)
def test_every_quark_model_carries_the_flag_and_the_entry_point(name):
    """One name for one job, in every model that has the job."""
    mod = model(name)

    assert hasattr(mod, "zero_pressure_point"), (
        f"eos.{name} has no zero_pressure_point; CLAUDE.md section 13 makes "
        f"the same job carry the same name in every model")
    assert "two_flavour" in {f.name for f in _fields(mod.SpeciesFlags)}


def _fields(flags):
    import dataclasses
    return dataclasses.fields(flags)


@pytest.mark.parametrize("name", QUARK_MODELS)
def test_the_flag_defaults_to_the_three_flavour_matter_that_was_always_there(name):
    """`SpeciesFlags()` is u, d, s, so no existing number moves.

    CLAUDE.md section 4 requires a flag with two legal values to default
    False, and False here has to mean the matter these models have always
    solved. A flag named for the SECTOR -- `strange_quarks` -- would have had
    to default True to keep that, which section 4 forbids outright, so the
    flag is named for the restriction instead.
    """
    assert model(name).SpeciesFlags().two_flavour is False


@pytest.mark.parametrize("name", UNPAIRED)
def test_the_flag_is_a_default_in_the_unpaired_models(name):
    """Two legal values, so it is a DEFAULT rather than a statement."""
    assert model(name).SpeciesFlags(two_flavour=True).two_flavour is True


def test_abpr_refuses_the_flag_rather_than_returning_a_nan():
    """A flavour-locked phase has no two-flavour arm; it says so.

    Locking fixes Y_S = +1 identically, so there is no strangeness fraction
    free to switch off and the two-flavour number does not EXIST here rather
    than being unimplemented. That is the `gluons` case one sector further on,
    and section 3's sentence about `cfl` -- a statement about which phase the
    model describes -- applied to strangeness.
    """
    import eos.abpr

    with pytest.raises(NotImplementedError, match="locked"):
        eos.abpr.SpeciesFlags(two_flavour=True)


def test_the_abpr_golden_reproduces_through_the_shared_locator():
    """831.58 MeV, found by the bracketed root find rather than the closed form.

    `eos.abpr.mu_from_P` inverts a polynomial and is exact; the shared locator
    brackets and solves. ABPR is the only model where both routes exist, so it
    is the only place the locator can be measured against an exact answer.
    A golden reference is ground truth (CLAUDE.md section 12).
    """
    import eos.abpr

    located = eos.abpr.zero_pressure_point(eos.abpr.Parameters.default())

    assert located.ok
    assert located.E_per_A == pytest.approx(ABPR_GOLDEN_E_PER_A, abs=5e-4)
    assert located.identity_error < 1e-12
    assert located.below_iron is True


@pytest.mark.parametrize("name", ("vmit", "alphabag"))
def test_both_arms_satisfy_the_euler_identity(name):
    """E/A = mu_B + Y_S mu_S at the located root, both flavour contents.

    The bag models only: `njl` and `ccdm` solve a field problem at every scan
    density and are exercised in their own `verify/` suites, over a narrow
    window, rather than here.
    """
    mod = model(name)
    par = mod.Parameters.default()

    for two_flavour in (False, True):
        located = mod.zero_pressure_point(
            par, mod.SpeciesFlags(two_flavour=two_flavour))
        assert located.ok, located.message
        assert located.identity_error < 1e-12, (
            f"eos.{name} two_flavour={two_flavour}: the located root does not "
            f"satisfy E/A = mu_B + Y_S mu_S, so it is a root of something "
            f"other than P")


@pytest.mark.parametrize("name", ("vmit", "alphabag"))
def test_two_flavour_matter_carries_no_strangeness_at_all(name):
    """Y_S = 0 and mu_S = 0 exactly, not merely small.

    Exactly, because the flavour left the unknown vector: a state that reached
    Y_S = 0 by holding a fraction there would carry an undetermined mu_S
    instead, which is the route CLAUDE.md section 4 forbids and ticket 98
    ruled out.
    """
    mod = model(name)
    located = mod.zero_pressure_point(
        mod.Parameters.default(), mod.SpeciesFlags(two_flavour=True))

    assert located.ok
    assert located.Y_S == 0.0
    assert located.mu_S == 0.0


@pytest.mark.parametrize("name", UNPAIRED)
def test_holding_Y_S_at_zero_is_refused_instead(name):
    """`fixed_YC_YS` with the sector off raises; it does not quietly solve.

    This is ticket 98's ruling expressed as behaviour. With no species left to
    carry strangeness the row 0 = Y_S n_B is satisfied at every mu_S at once,
    leaving a null Jacobian column -- which costs decades of residual and
    lets round-off choose a branch. Two-flavour matter
    is reached by switching the sector off, never by pinning its fraction.
    """
    mod = model(name)
    flags = mod.SpeciesFlags(two_flavour=True)

    with pytest.raises(NotImplementedError):
        mod.eos_point(mod.Parameters.default(), "fixed_YC_YS", flags,
                      n_B=0.5, T=0.0, Y_C=0.0, Y_S=0.0)


def test_alphabag_refuses_the_flag_under_flavour_locking():
    """Two legal values unpaired, a statement about the phase in `cfl`.

    The same shape as `alphabag.gluons`, which keeps both its values in the
    unpaired modes and raises in `cfl` because the condensate leaves no free
    gluon gas. Here it is the condensate leaving no free strangeness fraction.
    """
    import eos.alphabag

    with pytest.raises(NotImplementedError, match="locking"):
        eos.alphabag.eos_point(
            eos.alphabag.Parameters.default(), "cfl",
            eos.alphabag.SpeciesFlags(two_flavour=True),
            n_B=0.4, T=0.0, Delta0=100.0)


def test_the_window_verdict_is_reported_and_never_asserted():
    """`below_iron` is a fact about the set, and both answers are legitimate.

    A three-flavour surface below iron means absolutely stable strange quark
    matter; a two-flavour surface below iron EXCLUDES the set. The same True
    reads opposite ways on the two arms, so nothing may assert it -- and the
    shipped sets show both answers, which is why nothing can.
    """
    import eos.abpr
    import eos.vmit

    stable = eos.abpr.zero_pressure_point(eos.abpr.Parameters.default())
    unstable = eos.vmit.zero_pressure_point(eos.vmit.Parameters.default())

    assert stable.below_iron is True
    assert unstable.below_iron is False
    assert stable.E_per_A < E_per_A_iron < unstable.E_per_A
