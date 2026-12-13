"""CLAUDE.md section 6 at the `eos_response` and `eos_point` boundaries.

"NON-CONVERGENCE IS A RETURN VALUE at every public boundary, not an exception
and never a hang." A Bayesian sampler walks into unphysical parameter space
constantly; it has to be able to score the point and move on. Internal layers
may still raise -- and every model's `responses.py` says so in its own
docstring -- so what is checked here is that the raise stops at `api.py`.

Two things are asserted, and the second is the one that matters:

1. the call returns rather than raises, with `converged` False;
2. the dict it returns has the SAME KEYS as the converged call, with nan in
   every quantity. A caller writing `result["cs2_adiabatic"]` into an array
   column must not need a second code path for the failure case, and nan
   propagates to a plot honestly rather than as a gap the reader has to know
   about.

The failure is forced at the internal layer rather than hunted for at some
extreme density, because a test that depends on a particular n_B being
unreachable stops testing anything the day the solver improves.
"""
import numpy as np
import pytest

import eos.abpr.api
import eos.alphabag.api
import eos.ccdm.api
import eos.did.api
import eos.mixed.api
import eos.njl.api
import eos.sfho.api
import eos.vmit.api
import eos.zl.api


def _failed_point(*args, **kwargs):
    """What `eos_point` returns at a state its solver could not reach."""
    class _Result:
        ok = False
        message = "forced non-convergence"
    return _Result()


def _raises(*args, **kwargs):
    raise RuntimeError("forced non-convergence")


#: model -> (module, the symbol whose failure `eos_response` must absorb,
#:           the replacement, a converged call).
#:
#: Three shapes, because the three ways a response is built fail in three
#: places: a stencil of `eos_point` calls (zl, vmit, alphabag, mixed), a
#: `responses.py` finite-difference helper (sfho, did, njl, ccdm), and abpr's
#: closed-form inversion, which already had the status in hand and threw it
#: away.
CASES = {}


def _register(name, module, symbol, replacement, call):
    CASES[name] = (module, symbol, replacement, call)


def _stencil_models():
    from eos.zl import Parameters as ZLP, SpeciesFlags as ZLF
    from eos.vmit import Parameters as VP, SpeciesFlags as VF
    from eos.alphabag import Parameters as AP, SpeciesFlags as AF
    _register("zl", eos.zl.api, "eos_point", _failed_point,
              lambda f: f(ZLP.default(), "beta_eq_neutrinoless", ZLF(),
                          n_B=0.4, T=20.0))
    _register("vmit", eos.vmit.api, "eos_point", _failed_point,
              lambda f: f(VP.default(), "beta_eq_neutrinoless", VF(),
                          n_B=0.8, T=20.0))
    _register("alphabag", eos.alphabag.api, "eos_point", _failed_point,
              lambda f: f(AP.default(), "beta_eq_neutrinoless", AF(),
                          n_B=0.8, T=0.0))


def _responses_models():
    import eos.ccdm.responses
    import eos.did.responses
    import eos.njl.responses
    import eos.sfho.responses
    from eos.sfho import Parameters as SP, SpeciesFlags as SF
    from eos.did import Parameters as DP, SpeciesFlags as DF
    from eos.njl import Parameters as NP, SpeciesFlags as NF
    from eos.ccdm import Parameters as CP, SpeciesFlags as CF
    _register("sfho", eos.sfho.responses, "sound_speed_isothermal", _raises,
              lambda f: f(SP.default(), "beta_eq_neutrinoless", SF(),
                          n_B=0.3, T=0.0))
    _register("did", eos.did.responses, "sound_speed_isothermal", _raises,
              lambda f: f(DP.default(), "beta_eq_neutrinoless", DF(),
                          n_B=0.3, T=0.0))
    _register("njl", eos.njl.responses, "sound_speed_isothermal", _raises,
              lambda f: f(NP.default(), "beta_eq_neutrinoless", NF(),
                          n_B=0.6, T=0.0))
    _register("ccdm", eos.ccdm.responses, "sound_speed_isothermal", _raises,
              lambda f: f(CP.default(), "beta_eq_neutrinoless", CF(),
                          n_B=1.0, T=0.0))


def _abpr_model():
    from eos.abpr import Parameters as BP
    _register("abpr", eos.abpr.api, "mu_from_nB",
              lambda n_B, par: (400.0, False),
              lambda f: f(BP.default(), n_B=0.6))


_stencil_models()
_responses_models()
_abpr_model()

#: The response entry point of each model above.
ENTRY = {
    "zl": eos.zl.api.eos_response,
    "vmit": eos.vmit.api.eos_response,
    "alphabag": eos.alphabag.api.eos_response,
    "sfho": eos.sfho.api.eos_response,
    "did": eos.did.api.eos_response,
    "njl": eos.njl.api.eos_response,
    "ccdm": eos.ccdm.api.eos_response,
    "abpr": eos.abpr.api.eos_response,
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_failed_response_returns_the_same_dict_with_nan(monkeypatch, name):
    module, symbol, replacement, call = CASES[name]
    entry = ENTRY[name]

    good = call(entry)
    assert good["converged"] is True

    monkeypatch.setattr(module, symbol, replacement)
    bad = call(entry)

    assert bad["converged"] is False
    assert bad["reason"]                       # the message the raise carried
    assert set(bad) == set(good), f"{name}: the failure dict changed shape"
    for key in set(good) - {"converged", "reason"}:
        assert np.all(np.isnan(bad[key])), f"{name}: {key} is not nan"


def _mixed_pair():
    """The DD2 + vMIT pairing — the composite engine's parameter argument."""
    from eos.dd2 import Parameters, SpeciesFlags
    from eos.mixed.adapters import default_pair
    return default_pair(Parameters.default(), SpeciesFlags())


def _mixed_response(pair):
    return eos.mixed.api.eos_response(pair, "beta_eq_neutrinoless",
                                      n_B=0.75, T=0.0, eta=0.0)


def test_the_mixed_engine_absorbs_a_failed_central_point(monkeypatch):
    """The composite engine's response dict carries `chi` and `phase`
    alongside the derivatives. With the central point unreachable nothing
    about the state is known, so `chi` is nan and the phase label is None --
    which regime the point is in is exactly what did not get determined."""
    pair = _mixed_pair()
    good = _mixed_response(pair)
    assert good["converged"] is True and good["phase"] == "mix"

    monkeypatch.setattr(eos.mixed.api, "eos_point", _failed_point)
    bad = _mixed_response(pair)

    assert bad["converged"] is False and bad["reason"]
    assert set(bad) == set(good)
    assert bad["phase"] is None
    assert np.isnan(bad["chi"]) and np.isnan(bad["cs2_eq"])


def test_the_mixed_engine_absorbs_a_failed_stencil(monkeypatch):
    """The other half: the centre converged and the stencil neighbour did not.
    `chi` and `phase` came from the centre and are real numbers; only the
    derivatives taken across the neighbours are nan."""
    pair = _mixed_pair()
    good = _mixed_response(pair)

    real = eos.mixed.api.eos_point
    calls = []

    def fails_after_the_centre(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return real(*args, **kwargs)
        return _failed_point()

    monkeypatch.setattr(eos.mixed.api, "eos_point", fails_after_the_centre)
    bad = _mixed_response(pair)

    assert bad["converged"] is False and bad["reason"]
    assert set(bad) == set(good)
    assert bad["phase"] == good["phase"] == "mix"
    assert bad["chi"] == good["chi"]
    assert np.isnan(bad["cs2_eq"])


@pytest.mark.parametrize("name", ["njl", "ccdm"])
def test_an_unreachable_entropy_target_is_a_status_not_a_raise(name):
    """`temperature_at_entropy` raises when the target sits above T_cap. That
    is an internal layer doing what section 6 allows; `eos_point` is the
    boundary where it has to become a status.

    An entropy per baryon of 10^4 is unreachable in any model here, so this
    one does not need the failure forced."""
    model = __import__(f"eos.{name}", fromlist=["Parameters"])
    result = model.eos_point(model.Parameters.default(),
                             "beta_eq_neutrinoless", model.SpeciesFlags(),
                             n_B=0.6, T=None, SnB=1e4)
    assert result.ok is False
    assert "unreachable" in result.message
