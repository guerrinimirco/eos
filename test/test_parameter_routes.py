"""Every model offers the same three routes to a parameter set.

CLAUDE.md section 6 makes model parameters ARGUMENTS: an inference run varies
them across millions of calls, so a route that exists in one model and not the
next is a route a sampler cannot take uniformly. The three are

    a published set BY NAME    Parameters.default() / Parameters.named(name)
    an arbitrary NEW set       field-by-field, or dataclasses.replace of one
    one built FROM NMPs        nmp.from_nmp / nmp.invert_nmp

The third applies to the models with a nuclear sector. Where it is not
available it must be REFUSED rather than absent: a NotImplementedError names
the reason, where an AttributeError is a gap a caller cannot interpret
(CLAUDE.md section 3, applied to a map rather than a mode).
"""
import dataclasses
import importlib

import pytest

import eos

MODELS = list(eos.MODELS)

#: The models with a nuclear sector, and whether the inverse map is WRITTEN.
#: A False here means the name exists and raises; it never means absent.
HADRONIC = {"dd2": True, "sfho": True, "did": False, "zl": True}


def parameters(model):
    return importlib.import_module(f"eos.{model}.parameters").Parameters


@pytest.mark.parametrize("model", MODELS)
def test_default_exists(model):
    assert parameters(model).default() is not None


@pytest.mark.parametrize("model", MODELS)
def test_named_exists_and_refuses_unknown(model):
    P = parameters(model)
    assert hasattr(P, "named"), f"eos.{model} has no Parameters.named"
    with pytest.raises(KeyError) as exc:
        P.named("__no_such_set__")
    # the refusal says what there IS, so a caller can recover from it
    assert "__no_such_set__" in str(exc.value)
    assert "[" in str(exc.value)


@pytest.mark.parametrize("model", MODELS)
def test_named_round_trips_on_the_sets_own_name(model):
    """Where a set carries a `name` field, that name is the key it answers to."""
    P = parameters(model)
    key = getattr(P.default(), "name", None)
    if key is None:
        pytest.skip(f"eos.{model} parameters carry no `name` field")
    assert P.named(key) is not None


@pytest.mark.parametrize("model", MODELS)
def test_replace_reaches_a_new_set(model):
    """`dataclasses.replace` is the documented route to a new set everywhere.

    It is the one route that works whether or not the fields carry defaults,
    which is why the DD-RMFs (dd2, did) document it rather than field-by-field
    construction: 18 of dd2's 27 fields and 29 of did's 34 are required.
    """
    P = parameters(model)
    par = P.default()
    field = dataclasses.fields(P)[-1].name
    got = dataclasses.replace(par, **{field: getattr(par, field)})
    assert isinstance(got, P)


@pytest.mark.parametrize("model", sorted(HADRONIC))
def test_inverse_map_is_present_or_refuses(model):
    nmp = importlib.import_module(f"eos.{model}.nmp")
    assert hasattr(nmp, "compute_nmp"), f"eos.{model} has no forward map"
    for name in ("invert_nmp", "from_nmp"):
        assert hasattr(nmp, name), (
            f"eos.{model}.nmp.{name} is ABSENT; a refused route raises with "
            "a reason, it does not vanish")
        if not HADRONIC[model]:
            with pytest.raises(NotImplementedError) as exc:
                getattr(nmp, name)()
            assert "compute_nmp" in str(exc.value), (
                "the refusal points at the forward map that does exist")


@pytest.mark.parametrize("model", ["dd2", "sfho", "zl"])
def test_published_nmp_comes_in_both_precisions(model):
    """The paper's quote and its full-precision twin, under names that say so.

    Two dicts because they answer two questions: a reader checking the model
    against the paper needs the digits it prints, and a sampler starting
    "around" the published set needs what the published COUPLINGS actually
    produce. The twin is FROZEN rather than computed at import, so this is
    what stops it drifting away from the call it claims to be -- the same
    reason `zl/verify` now reads its quote from `PUBLISHED_NMP` instead of
    restating it.

    `did` is excluded because it has no published closure at all (its
    `invert_nmp` raises), so there is no inverse for either dict to seed.
    """
    nmp = importlib.import_module(f"eos.{model}.nmp")
    quote, exact = nmp.PUBLISHED_NMP, nmp.PUBLISHED_NMP_EXACT
    assert set(quote) == set(exact), "the two dicts must impose the same set"

    got = nmp.compute_nmp(parameters(model).default())
    for key, value in exact.items():
        assert got[key] == pytest.approx(value, rel=1e-12), key
        # and the quote is a ROUNDING of it, not a different number. 1e-2
        # because the printed precision runs from six digits (dd2's n_sat)
        # down to two (sfho prints m*/m = 0.76 against 0.761564, 2.1e-3), and
        # the loosest entry sets the bound. It is a transcription check, not a
        # precision claim: what each rounding actually COSTS is measured
        # beside the constants themselves.
        assert got[key] == pytest.approx(quote[key], rel=1e-2), key


@pytest.mark.parametrize("model", [m for m in MODELS if m not in HADRONIC])
def test_quark_models_carry_no_nmp_module(model):
    """No nuclear sector, so no nmp.py -- an absence, not a gap."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"eos.{model}.nmp")
