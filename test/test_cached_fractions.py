"""A cached conserved fraction on a point equals the shared basis map on it.

Cross-model, because the claim is about a name rather than about one model's
physics: `Y_C`, `Y_S` and `Y_Le` mean n_C/n_B, n_S/n_B and n_Le/n_B in every
model (CLAUDE.md section 2), and `eos.general.basis` is the single home of the
map from species densities to those charges (section 7). A point that CACHES one
of them is storing a derived quantity in a second place, and the only thing
that keeps a second home honest is a check that the two agree.

Written after `eos.vmit`'s point was found reporting Y_S = 0.0 beside
n_s = 0.4255 fm^-3 at every density in three of its four modes -- the field
declared on the dataclass and never assigned, so it carried the dataclass
default out to every caller. Nothing caught it because `eos/vmit/table.py`
recomputes the fraction for its rows, so every TABLE was right; the defect
lived only on the point object.

`Y_Le` is checked beside them, and is the reason this file was extended.
It carried two meanings under one name: `njl` and `ccdm` measured the lepton
fraction in every mode while `zl`, `vmit` and `alphabag` treated theirs as the
trapped mode's input and shipped the dataclass default -- zero -- everywhere
else. Section 2 settles it, because L_e is a conserved charge of the reduced
basis and Y_X = n_X/n_B is written for EVERY charge: Y_Le is a property of the
solved state, defined in every mode, and `beta_eq_neutrino_trapped` merely
holds it the way `fixed_YC` holds Y_C. Where the lepton sector is off there
are no leptons and zero is the right answer, which the same comparison covers
without a special case.
"""
import importlib

import pytest

import eos
from eos.general.basis import (charges_from_densities, lepton_charges,
                              quark_charges)

#: The one point every case is solved at. Deep enough that `ccdm` is above its
#: deconfinement onset in the modes it can reach at all: this is a check on
#: bookkeeping, not on coverage, so a mode a model does not converge in here
#: skips with the residual it reached rather than failing (CLAUDE.md section 6
#: makes non-convergence a return value). Three skip today, all pre-existing:
#: `ccdm` in two modes, and `did` in fixed_YC_YS, whose default flags carry no
#: strange species to hold Y_S = 0.2.
N_B = 1.0
T = 0.0

#: The conditions each mode needs, beyond n_B and T.
CONDITIONS = {"beta_eq_neutrinoless": {},
              "beta_eq_neutrino_trapped": {"Y_Le": 0.4},
              "fixed_YC": {"Y_C": 0.3},
              "fixed_YC_YS": {"Y_C": 0.3, "Y_S": 0.2}}

#: (model, how to read n_B, n_C, n_S off one of its points). Only the models
#: whose point CACHES a fraction are here: `dd2` and `sfho` carry
#: densities and no cached Y, so they have nothing for this test to check, and
#: `abpr` is `cfl` alone, covered by its own verify suite.
QUARK = ("vmit", "alphabag", "njl", "ccdm")

CHARGES = {
    "zl": lambda p: charges_from_densities({"n": p.n_n, "p": p.n_p}),
    "did": lambda p: (p.n_B, p.n_C, p.n_S),
}
for name in QUARK:
    CHARGES[name] = lambda p: quark_charges(p.n_u, p.n_d, p.n_s)


def modes_of(model):
    """The mode names `eos.<model>.eos_point` accepts, from its own registry."""
    module = importlib.import_module(f"eos.{model}")
    return [m for m in module.MODE_FRACTIONS if m in CONDITIONS]


def solved(model, mode):
    """One converged point, or a skip saying the model did not reach it."""
    api = importlib.import_module(f"eos.{model}.api")
    par = importlib.import_module(f"eos.{model}.parameters").Parameters.default()
    flags = importlib.import_module(f"eos.{model}.species").SpeciesFlags()
    result = api.eos_point(par, mode, flags, n_B=N_B, T=T, **CONDITIONS[mode])
    if not result.ok:
        pytest.skip(f"eos.{model} does not converge in {mode} at "
                    f"n_B = {N_B} fm^-3: {result.message}")
    return result.point


#: One case per (model, mode), so a mode the model cannot reach at this
#: density skips alone instead of taking the model's other modes with it.
CASES = [(model, mode) for model in sorted(CHARGES) for mode in modes_of(model)]


@pytest.mark.parametrize("model,mode", CASES,
                         ids=[f"{m}-{d}" for m, d in CASES])
def test_every_cached_fraction_agrees_with_the_basis_map(model, mode):
    """Y_C and Y_S on the point are n_C/n_B and n_S/n_B of that same point.

    Y_Le is (n_e + n_nue)/n_B, the electron-family number per baryon.

    The tolerance is 1e-8 rather than round-off because a fixed-fraction mode
    reports what it SOLVED, and the solve closes its own residual: `alphabag`
    at Y_C = 0.3 lands on 0.29999999998989824. What is being caught is a field
    that was never written, which misses by the fraction itself.
    """
    point = solved(model, mode)
    n_B, n_C, n_S = CHARGES[model](point)
    n_Le, _ = lepton_charges(n_e=getattr(point, "n_e", 0.0),
                             n_nue=getattr(point, "n_nu", 0.0))

    for field, expected in (("Y_C", n_C / n_B), ("Y_S", n_S / n_B),
                            ("Y_Le", n_Le / n_B)):
        if not hasattr(point, field):
            continue
        cached = float(getattr(point, field))
        assert cached == pytest.approx(expected, rel=1e-8, abs=1e-8), (
            f"eos.{model} in {mode} reports {field} = {cached:.10g} while "
            f"its own solved densities carry {expected:.10g}")


def test_no_model_was_left_out_of_the_table_above():
    """A new model with a cached fraction joins CHARGES rather than slipping past.

    The failure this whole file exists for was a field nobody was looking at,
    so the enumeration must not be a hand-kept list that a new model can be
    added outside of.
    """
    import dataclasses

    for model in eos.MODELS:
        api = importlib.import_module(f"eos.{model}.api")
        par = importlib.import_module(
            f"eos.{model}.parameters").Parameters.default()
        flags = importlib.import_module(f"eos.{model}.species").SpeciesFlags()
        mode = modes_of(model)[0] if modes_of(model) else None
        if mode is None:          # `abpr` is cfl and nothing else
            continue
        result = api.eos_point(par, mode, flags, n_B=N_B, T=T,
                               **CONDITIONS[mode])
        point = result.point
        if point is None:
            continue
        cached = ({f.name for f in dataclasses.fields(point)}
                  & {"Y_C", "Y_S", "Y_Le"})
        assert not cached or model in CHARGES, (
            f"eos.{model} caches {sorted(cached)} on its point but is absent "
            f"from CHARGES, so nothing checks it against eos.general.basis")
