"""Freeze the numerical output of every model, so a refactor can be proved
to be a no-op.

Each case below evaluates a model's main solver on a small fixed grid and
returns a flat dict of numbers. `main()` writes one `<model>.npz` per model;
`test_baseline.py` re-evaluates the same cases and demands agreement at
rtol = 1e-10. The tolerance is deliberately tight: it checks that the code
still computes exactly what it computed before, NOT that the physics is right
(the `verify/` suites and the golden values in test/dd2 do that).

The grids cover, per model, every mode that model implements, both leptons on
and leptons off where the mode has that flag, and points placed either side of
the thresholds each model has (muon onset, hyperon onset, the quark
transition). TOV sequences are included for dd2, vMIT and the mixed phase.

REGENERATING FROM SCRATCH
    Check out the commit whose behaviour you want to freeze and run

        python -m pytest test/baseline --collect-only   # sanity: imports work
        python test/baseline/generate_baseline.py

    which rewrites every .npz from the code as it stands in the working tree.
    Regenerating against changed code silently re-blesses whatever it now
    computes, so only do it deliberately: on a known-good commit, or when a
    fix is *meant* to move numbers, in which case regenerate only the affected
    model and quote the before/after delta in the commit message.

    Single model:  python test/baseline/generate_baseline.py dd2 sfho

ENVIRONMENT
    A stale copy of `eos` in site-packages will shadow the working tree and
    silently baseline the wrong code. `_assert_working_tree()` refuses to run
    in that situation; the fix is `python -m pip install -e .` from the repo
    root (note `python -m pip`, not a bare `pip`, which may belong to a
    different interpreter).

    THE INTERPRETER IS PART OF THE BASELINE. These files are frozen on the
    stack `pyproject.toml` names -- CPython 3.14.2, numpy 2.3.5, scipy 1.17.0,
    numba 0.63.1 -- and rtol = 1e-10 is tight enough to see below that. The
    same source on CPython 3.9.7 / numpy 1.26.4 / scipy 1.13.1 (OpenBLAS 0.3.23
    rather than Apple Accelerate) moves six of the thirteen models past the
    gate, because an iterative solve converging to a residual of 1e-10 lets a
    last-bit difference in a dot product flip its stopping iteration. So a red
    suite may mean the interpreter changed and not the code; check that first,
    and say which interpreter any recorded failure count was measured with.

    If `eos` is not installed, run this with the repo root on the path --
    unlike the tests, this script has no conftest.py to insert it:

        PYTHONPATH=. python3 test/baseline/generate_baseline.py
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

from eos.general.particles import BARYONS_ALL as _ALL_BARYONS
from collections.abc import Mapping

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent


def _assert_working_tree():
    """Refuse to run against an installed copy of `eos` other than this one."""
    import eos
    found = pathlib.Path(eos.__file__).resolve()
    expected = REPO / "eos" / "__init__.py"
    if found != expected:
        raise RuntimeError(
            f"`import eos` resolves to {found}, not the working tree at "
            f"{expected}. A stale install is shadowing the repo; run "
            f"`python -m pip install -e .` from {REPO}."
        )


_assert_working_tree()


# --------------------------------------------------------------------------
# Turning a solver result into a flat dict of numbers
# --------------------------------------------------------------------------

def flatten(obj):
    """Collect every number reachable from `obj` into {name: value}.

    Walks dataclass fields and dicts recursively so that a nested block (the
    per-phase `PhaseThermo` of a mixed point, a `composition` dict, the
    `m_eff` map) is captured without naming its fields here. Strings and None
    are skipped: convergence *messages* are prose and drift harmlessly, while
    the `converged` flag itself is a bool and is kept as a number, because a
    refactor that quietly reclassifies a point as unconverged must fail.
    """
    out = {}

    def add(name, value):
        key = name.lstrip(".")
        # The residual norm is a property of the iteration, not of the state
        # it converged to. It sits at ~1e-15, and recompiling the Numba
        # integral kernels (which are fastmath, so the compiler may reassociate
        # differently) moves it by its own order of magnitude while every
        # physical quantity is unchanged. Freezing it would make the suite fail
        # on any machine with a cold Numba cache. `converged` is kept, and is
        # the assertion that actually matters.
        if key.split(".")[-1] == "error":
            return
        # np.bool_ is deliberately listed: it subclasses neither `bool` nor
        # `np.number`, so leaving it out silently discards every `converged`
        # flag the solvers return.
        if isinstance(value, (bool, np.bool_, int, float, np.number)):
            out[key] = float(value)
        elif isinstance(value, np.ndarray):
            if value.dtype.kind in "fiub":
                out[key] = value.astype(float)
        elif isinstance(value, Mapping):
            # Mapping, not dict: the shared eos.general.state records freeze
            # their per-species blocks as read-only MappingProxyType views,
            # which walk exactly like the dicts they wrap.
            for k, v in value.items():
                add(f"{name}.{k}", v)
        elif isinstance(value, (list, tuple)):
            if value and all(isinstance(v, (bool, np.bool_, int, float,
                                            np.number)) for v in value):
                out[key] = np.asarray(value, dtype=float)
            # A frozen record cannot hold a dict, so the per-species blocks --
            # dd2's and sfho's `composition`, `mu_eff_i`, `m_eff_i` -- are
            # tuples of (name, value) pairs. Walk them as the mappings they
            # are, or every per-species density and effective mass drops out
            # of the baseline unnoticed.
            elif value and all(isinstance(v, tuple) and len(v) == 2
                               and isinstance(v[0], str) for v in value):
                for k, v in value:
                    add(f"{name}.{k}", v)
        elif hasattr(value, "__dict__") and not isinstance(value, type):
            for k, v in vars(value).items():
                if not k.startswith("_"):
                    add(f"{name}.{k}", v)

    add("", obj)
    return out


#: Species carrying S != 0, from the shared particle table rather than a
#: literal list, so a model that adds the Omega gets it for free. Used to drop
#: the species potentials that carry an undetermined mu_S (see `row`).
_STRANGE_NAMES = frozenset(
    p.name for p in _ALL_BARYONS if getattr(p, "strangeness", 0.0)
)

#: Emptiness gates for the two sectors whose potentials `row` drops, expressed
#: as FRACTIONS Y_X = n_X/n_B. A sector being empty is a statement about the
#: fraction, never about the density: the same 1e-11 fm^-3 is five orders below
#: anything at n_B = 1.3 fm^-3 and merely small at n_B = 0.04.
#:
#: Both are placed in the gap between the empty and populated clusters, measured
#: over every record of every baseline. Leptons have a clean one -- the largest
#: empty row sits at Y_e = 6.93e-11 and the smallest real electron gas at
#: 5.63e-06, a factor of 81,220 apart -- so 1e-8 is its log-midpoint, four
#: orders clear on each side. Strangeness has NO such gap: a free Y_S = 1.56e-08
#: interleaves with imposed rows at 5.54e-09 and 2.22e-08, so no threshold here
#: can separate free from imposed. It does not have to. This gate only admits a
#: row for the mu_S != 0 test below to judge, so it is deliberately permissive.
Y_E_EMPTY = 1e-8
Y_S_EMPTY = 1e-6


def row(store, tag, obj):
    """Record every number of one solved point under a tag naming the case.

    Two quantities are dropped where the equations barely determine them, both
    for the same reason: a chemical potential is only pinned as tightly as the
    density it conjugates responds to it, and where that density is zero the
    response is zero or nearly so.

    mu_S when no strange species is populated: n_S = 0 holds for a whole range
    of mu_S, the residual has no gradient in that direction, and the solver
    stops wherever its path happens to end. Recompiling the integral kernels
    moves that landing point by ~10 MeV while eps, P and every density are
    unchanged to the last digit.

    mu_e when no electrons are present (a charge-neutral phase at Y_C = 0):
    here mu_e = 0 IS the answer, but dn_e/dmu_e is of order T^2/(hbar c)^3,
    about 4e-6 fm^-3/MeV at T = 10 MeV, so gating the density residual at
    1e-10 leaves mu_e free at the 1e-5 MeV level. Its landing point is
    round-off, not physics.

    Dropping mu_S is not enough on its own. The species potentials are the
    conserved-charge projection, mu_i = B_i mu_B + C_i mu_C + S_i mu_S, so every
    strange species carries the undetermined mu_S LINEARLY into mu_i and
    mu_eff_i. Keeping those while dropping mu_S freezes the same free number
    under six other names -- and that is exactly what used to fail: did's
    baseline mismatched on precisely the six hyperon mu_eff_i of its Y_S = 0
    lines, with delta/|S_i| constant to six digits and no nucleon touched. So
    the S != 0 species potentials go with mu_S; the nucleons (S = 0) stay,
    because nothing undetermined reaches them.

    Freezing any of these would assert something the physics never fixed. Where
    the conjugate density IS populated, every potential is determined and kept.

    "Populated" is judged on the FRACTION n_X/n_B against Y_E_EMPTY and
    Y_S_EMPTY, not on a density: see those constants for where the thresholds
    come from and why the two sectors need different ones.
    """
    flat = flatten(obj)
    # Two spellings, because the models are mid-migration: dd2 and sfho return
    # the nested `eos.general.state.EoSPoint`, where the strangeness density
    # lives on the matter block and the electrons on the lepton block, while
    # the others still return a flat record of their own.
    n_B = flat.get("n_B", flat.get("matter.n_B"))

    def empty(n, y_gate):
        """Is the conjugate density's FRACTION below `y_gate`?"""
        return n is not None and n_B and abs(n) < y_gate * abs(n_B)

    for n_key, mu_key in (("n_S", "mu_S"), ("matter.n_S", "matter.mu_S")):
        n_S = flat.get(n_key)
        if empty(n_S, Y_S_EMPTY):
            mu_S = flat.pop(mu_key, None)
            # ... and everything carrying mu_S through S_i, but ONLY where mu_S
            # was a free unknown. In beta equilibrium strangeness is not
            # conserved, so mu_S = 0 is IMPOSED rather than solved, and the
            # hyperon potentials are then perfectly determined -- dropping them
            # there would discard 234 good numbers across dd2, did and sfho. A
            # non-zero mu_S beside a zero n_S is the signature of the free case:
            # nothing pinned it, and it stopped where its path ran out.
            if mu_S is not None and abs(mu_S) > 1e-12:
                prefix = mu_key.rsplit("mu_S", 1)[0]
                for family in ("mu_i", "mu_eff_i"):
                    for name in _STRANGE_NAMES:
                        flat.pop(f"{prefix}{family}.{name}", None)
    for n_key, mu_key in (("n_e", "mu_e"),
                          ("leptons.densities.e-", "leptons.mu_e")):
        n_e = flat.get(n_key)
        if empty(n_e, Y_E_EMPTY):
            flat.pop(mu_key, None)
    for key, value in flat.items():
        store[f"{tag}.{key}"] = value


# --------------------------------------------------------------------------
# The density grids: saturation, thresholds, and the high-density end
# --------------------------------------------------------------------------

N_HADRONIC = np.array([0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 0.80])
N_QUARK = np.array([0.30, 0.45, 0.60, 0.80, 1.00, 1.30])
TEMPERATURES = (0.0, 10.0, 30.0)


# --------------------------------------------------------------------------
# dd2 — density-dependent RMF
# --------------------------------------------------------------------------

def case_dd2():
    from eos.dd2 import Parameters, SpeciesFlags
    from eos.dd2.solver import solve
    from eos.dd2.nmp import (
        compute_nmp, from_hyperon_potentials, from_delta_potential,
    )

    par = Parameters.default()
    par_y = from_hyperon_potentials(
        U_Lambda=-30.0, U_Sigma=30.0, U_Xi=-18.0)
    par_yd = from_delta_potential(
        U_Delta=-50.0, x_Delta_omega=1.0, x_Delta_rho=1.0, base=par_y)

    nucleons = SpeciesFlags(hyperons=False, deltas=False, muons=True)
    hyperons = SpeciesFlags(hyperons=True, deltas=False, muons=True)
    full = SpeciesFlags(hyperons=True, deltas=True, muons=True)

    store = {}

    # Beta equilibrium, neutrino-transparent: the standard neutron-star mode.
    # The grid crosses the muon onset near 0.11 fm^-3 and, with hyperons on,
    # the Lambda onset near 2-3 n_sat.
    for T in TEMPERATURES:
        for n_B in N_HADRONIC:
            row(store, f"beta.nuc.T{T:g}.n{n_B:g}",
                solve(par, n_B, nucleons, T=T))
    for n_B in N_HADRONIC[3:]:
        row(store, f"beta.hyp.T0.n{n_B:g}",
            solve(par_y, n_B, hyperons, T=0.0))
        row(store, f"beta.hypdelta.T0.n{n_B:g}",
            solve(par_yd, n_B, full, T=0.0))

    # Fixed charge fraction, with and without the neutralizing leptons. The
    # leptonless flavour is what a mixed-phase construction consumes.
    for Y_C in (0.1, 0.3, 0.5):
        for T in (0.0, 30.0):
            for n_B in (0.08, 0.16, 0.32, 0.64):
                row(store, f"yc.lep.YC{Y_C:g}.T{T:g}.n{n_B:g}",
                    solve(par, n_B, nucleons, T=T, charge_mode="fixed",
                                Y_C=Y_C, yc_leptons=True))
                row(store, f"yc.nolep.YC{Y_C:g}.T{T:g}.n{n_B:g}",
                    solve(par, n_B, nucleons, T=T, charge_mode="fixed",
                                Y_C=Y_C, yc_leptons=False))

    # Symmetric nuclear matter at fixed strangeness — the heavy-ion slice.
    for n_B in (0.08, 0.16, 0.32):
        row(store, f"ycys.snm.n{n_B:g}",
            solve(par_y, n_B, hyperons, T=0.0, charge_mode="fixed",
                        Y_C=0.5, strange_mode="fixed", Y_S=0.0,
                        yc_leptons=False))

    # Trapped neutrinos at fixed lepton fraction.
    for Y_Le in (0.2, 0.4):
        for n_B in (0.16, 0.32, 0.64):
            row(store, f"trapped.YL{Y_Le:g}.n{n_B:g}",
                solve(par, n_B, nucleons, T=10.0,
                            lepton_mode="trapped", Y_Le=Y_Le))

    # The thermal pseudoscalar-meson gas. dd2 had no meson case at all, so the
    # whole `eos.general.thermal_mesons` path through this model was unguarded.
    # T = 40 and 60: the gas is negligible below about 20 MeV.
    #
    # The densities stop at 0.24 because the gas Bose-condenses above it and
    # the solve then refuses the point (max |mu*|/m reaches 0.99 already at
    # n_B = 0.32, T = 40, and 1.19 at 0.64). A baseline row must be a state the
    # model HAS; the refusal itself is pinned by test/dd2/test_dd2_bec.py,
    # which is the right place for a behaviour rather than a number.
    gas = SpeciesFlags(hyperons=False, deltas=False, muons=True,
                       thermal_mesons=True)
    for T in (40.0, 60.0):
        for n_B in (0.08, 0.16, 0.24):
            row(store, f"mesons.T{T:g}.n{n_B:g}",
                solve(par, n_B, gas, T=T, charge_mode="neutral"))

    # Nuclear-matter parameters: the forward map couplings -> NMPs.
    row(store, "nmp", compute_nmp(par))
    return store


# --------------------------------------------------------------------------
# did — density- AND isospin-density-dependent RMF
# --------------------------------------------------------------------------

def case_did():
    from eos.did import (
        Parameters, SpeciesFlags, solve_beta_eq_neutrinoless,
        solve_beta_eq_neutrino_trapped, solve_fixed_yc, solve_fixed_yc_ys,
    )

    par = Parameters.default()
    nucleons = SpeciesFlags(muons=True)
    octet = SpeciesFlags(hyperons=True, muons=True)
    store = {}
    # Nucleonic and hyperonic beta equilibrium, across the hyperon onsets.
    for label, flags in (("N", nucleons), ("Y", octet)):
        for T in TEMPERATURES:
            for n_B in N_HADRONIC:
                row(store, f"beta.{label}.T{T:g}.n{n_B:g}",
                    solve_beta_eq_neutrinoless(par, n_B, flags, T=T))
    # Both flavours of the fixed-fraction mode, either side of Y_C = 0.5.
    for Y_C in (0.1, 0.3, 0.5):
        for n_B in (0.08, 0.16, 0.32, 0.64):
            for leptons in (True, False):
                tag = "lep" if leptons else "nolep"
                row(store, f"yc.{tag}.YC{Y_C:g}.n{n_B:g}",
                    solve_fixed_yc(par, n_B, Y_C, octet, T=10.0,
                                   leptons=leptons))
    for Y_S in (0.0, 0.05):
        for n_B in (0.32, 0.64):
            row(store, f"ycys.YS{Y_S:g}.n{n_B:g}",
                solve_fixed_yc_ys(par, n_B, 0.3, Y_S, octet, T=30.0))
    for Y_Le in (0.2, 0.4):
        for n_B in (0.16, 0.32, 0.64):
            row(store, f"trapped.YL{Y_Le:g}.n{n_B:g}",
                solve_beta_eq_neutrino_trapped(par, n_B, Y_Le, octet, T=20.0))
    # The sectors that are extensions of the paper, each pinned once.
    deltas = SpeciesFlags(hyperons=True, deltas=True, muons=True)
    for n_B in (0.32, 0.64):
        row(store, f"deltas.n{n_B:g}",
            solve_beta_eq_neutrinoless(par, n_B, deltas, T=10.0))
    gas = SpeciesFlags(hyperons=True, muons=True, thermal_mesons=True)
    row(store, "mesons.n0.16",
        solve_beta_eq_neutrinoless(par, 0.16, gas, T=30.0))
    return store


# --------------------------------------------------------------------------
# sfho — nonlinear RMF
# --------------------------------------------------------------------------

def case_sfho():
    from eos.sfho.solver import (
        solve_beta_eq_neutrinoless, solve_fixed_yc, solve_fixed_yc_ys,
        solve_beta_eq_neutrino_trapped,
    )
    from eos.sfho.species import SpeciesFlags
    from eos.sfho.parameters import Parameters

    nuc = Parameters.default()
    hyp = Parameters.named("SFHoY_Fortin")
    # photons=False on the fixed-Y_C lines: that was the old per-function
    # default there, and the flag makes it explicit rather than positional.
    N = SpeciesFlags()
    N_nogamma = SpeciesFlags(photons=False)
    NY_nogamma = SpeciesFlags(hyperons=True, photons=False)
    store = {}

    for T in TEMPERATURES:
        for n_B in N_HADRONIC:
            row(store, f"beta.nuc.T{T:g}.n{n_B:g}",
                solve_beta_eq_neutrinoless(nuc, n_B, N, T=T))
    for n_B in N_HADRONIC[3:]:
        row(store, f"beta.hyp.T0.n{n_B:g}",
            solve_beta_eq_neutrinoless(hyp, n_B, SpeciesFlags(hyperons=True),
                                       T=0.0))

    for Y_C in (0.1, 0.3, 0.5):
        for n_B in (0.08, 0.16, 0.32, 0.64):
            row(store, f"yc.lep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(nuc, n_B, Y_C, N_nogamma, T=10.0, leptons=True))
            row(store, f"yc.nolep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(nuc, n_B, Y_C, N_nogamma, T=10.0, leptons=False))

    for n_B in (0.16, 0.32, 0.64):
        row(store, f"ycys.n{n_B:g}",
            solve_fixed_yc_ys(hyp, n_B, 0.5, 0.0, NY_nogamma, T=10.0))
        row(store, f"trapped.n{n_B:g}",
            solve_beta_eq_neutrino_trapped(nuc, n_B, 0.4, N, T=10.0))
        row(store, f"isentropic.n{n_B:g}",
            solve_beta_eq_neutrinoless(nuc, n_B, N, SnB=1.0))

    # The thermal pseudoscalar-meson gas. The T = 50 line is not a duplicate
    # of the T = 30 one: the eta is 548 MeV, so below about 40 MeV its
    # population underflows to zero and the eta terms are untested.
    for n_B in (0.16, 0.32):
        row(store, f"mesons.n{n_B:g}",
            solve_beta_eq_neutrinoless(nuc, n_B, SpeciesFlags(thermal_mesons=True),
                                       T=30.0))
        row(store, f"mesons.T50.n{n_B:g}",
            solve_beta_eq_neutrinoless(nuc, n_B, SpeciesFlags(thermal_mesons=True),
                                       T=50.0))
    return store


# --------------------------------------------------------------------------
# zl — Zhao-Lattimer nucleonic
# --------------------------------------------------------------------------

def case_zl():
    from eos.zl.solver import (
        solve_beta_eq_neutrinoless, solve_fixed_yc,
        solve_beta_eq_neutrino_trapped)
    from eos.zl.parameters import Parameters
    from eos.zl.species import SpeciesFlags

    par = Parameters.default()
    # `photons` is the only sector ZL wires, and the flags now reach the
    # solvers rather than a per-function default: the frozen rows are bare
    # nucleonic matter plus its leptons, with no radiation.
    N = SpeciesFlags()
    store = {}
    for T in TEMPERATURES:
        for n_B in N_HADRONIC:
            row(store, f"beta.T{T:g}.n{n_B:g}",
                solve_beta_eq_neutrinoless(par, n_B, N, T=T))
    for Y_C in (0.1, 0.3, 0.5):
        for n_B in (0.08, 0.16, 0.32, 0.64):
            row(store, f"yc.lep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(par, n_B, Y_C, N, T=10.0, leptons=True))
            row(store, f"yc.nolep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(par, n_B, Y_C, N, T=10.0, leptons=False))
    for Y_Le in (0.2, 0.4):
        for n_B in (0.16, 0.32, 0.64):
            row(store, f"trapped.YL{Y_Le:g}.n{n_B:g}",
                solve_beta_eq_neutrino_trapped(par, n_B, Y_Le, N, T=10.0))
    return store


# --------------------------------------------------------------------------
# vmit — vector-interaction MIT bag
# --------------------------------------------------------------------------

def case_vmit():
    from eos.vmit.solver import (
        solve_beta_eq_neutrinoless, solve_fixed_yc, solve_fixed_yc_ys,
        solve_beta_eq_neutrino_trapped)
    from eos.vmit.parameters import Parameters as VMITParameters
    from eos.vmit.species import SpeciesFlags as VMITFlags

    par = VMITParameters.default()
    # Named, not inherited: the solvers take the flags object itself, and
    # every sector this model has is at its CLAUDE.md section 4 default.
    N = VMITFlags()
    store = {}
    for T in TEMPERATURES:
        for n_B in N_QUARK:
            row(store, f"beta.T{T:g}.n{n_B:g}",
                solve_beta_eq_neutrinoless(par, n_B, T, N))
    for Y_C in (0.0, 0.3, 0.5):
        for n_B in (0.45, 0.80, 1.30):
            row(store, f"yc.lep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(par, n_B, Y_C, 10.0, N, leptons=True))
            row(store, f"yc.nolep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(par, n_B, Y_C, 10.0, N, leptons=False))
    for n_B in (0.45, 0.80, 1.30):
        row(store, f"ycys.n{n_B:g}",
            solve_fixed_yc_ys(par, n_B, 0.0, 1.0, 10.0, N, leptons=True))
        row(store, f"trapped.n{n_B:g}",
            solve_beta_eq_neutrino_trapped(par, n_B, 0.4, 10.0, N))
    return store


# --------------------------------------------------------------------------
# alphabag — bag model with alpha_s corrections, plus the CFL branch
# --------------------------------------------------------------------------

def case_alphabag():
    from eos.alphabag.solver import (
        solve_beta_eq_neutrinoless, solve_beta_eq_neutrino_trapped,
        solve_fixed_yc, solve_fixed_yc_ys, solve_cfl)
    from eos.alphabag.parameters import Parameters
    from eos.alphabag.species import SpeciesFlags

    par = Parameters.default()
    # Named, not inherited: the solvers take the flags object itself, and
    # every one of this model's three thermal sectors -- photons, the gluon
    # gas and the untracked neutrino flavours -- is at its CLAUDE.md section 4
    # default.
    N = SpeciesFlags()
    store = {}
    for T in TEMPERATURES:
        for n_B in N_QUARK:
            row(store, f"beta.T{T:g}.n{n_B:g}",
                solve_beta_eq_neutrinoless(par, n_B, T, N))
    for Y_C in (0.0, 0.3):
        for n_B in (0.45, 0.80, 1.30):
            row(store, f"yc.lep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(par, n_B, Y_C, 10.0, N, leptons=True))
            row(store, f"yc.nolep.YC{Y_C:g}.n{n_B:g}",
                solve_fixed_yc(par, n_B, Y_C, 10.0, N, leptons=False))
    for n_B in (0.45, 0.80, 1.30):
        row(store, f"ycys.n{n_B:g}",
            solve_fixed_yc_ys(par, n_B, 0.0, 1.0, 10.0, N))
        row(store, f"trapped.n{n_B:g}",
            solve_beta_eq_neutrino_trapped(par, n_B, 0.4, 10.0, N))
        # Colour-flavour-locked branch, at two pairing gaps. Every cfl row is
        # at T = 0, where no thermal sector contributes at all.
        for Delta0 in (50.0, 100.0):
            row(store, f"cfl.D{Delta0:g}.n{n_B:g}",
                solve_cfl(par, n_B, 0.0, Delta0, N))
    return store


# --------------------------------------------------------------------------
# abpr — analytic CFL parametrization at T = 0
# --------------------------------------------------------------------------

def case_abpr():
    from eos.abpr import (
        Parameters, pressure, baryon_density, energy_density,
        mu_from_nB, mu_from_P, mu_from_eps)

    par = Parameters.default()
    store = {}
    mu_grid = np.array([1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2000.0])
    store["mu_grid"] = mu_grid
    store["P"] = np.array([pressure(mu, par) for mu in mu_grid])
    store["n_B"] = np.array([baryon_density(mu, par) for mu in mu_grid])
    store["eps"] = np.array([energy_density(mu, par) for mu in mu_grid])

    # The three inversions, each on its own natural variable.
    for n_B in (0.4, 0.8, 1.2):
        row(store, f"mu_from_nB.n{n_B:g}", {"value": mu_from_nB(n_B, par)[0]})
    for P in (50.0, 200.0, 500.0):
        row(store, f"mu_from_P.P{P:g}", {"value": mu_from_P(P, par)[0]})
    for eps in (500.0, 1500.0):
        row(store, f"mu_from_eps.e{eps:g}",
            {"value": mu_from_eps(eps, par)[0]})
    return store


# --------------------------------------------------------------------------
# njl — three-flavour NJL, unpaired and colour-superconducting
# --------------------------------------------------------------------------

def _flat_paired_potentials(point, T):
    """The colour and charge potentials a gapped T = 0 paired state leaves free.

    Same reason `row` drops an unpinned mu_S: a potential is only pinned as
    tightly as the density it conjugates responds to it. At T = 0 a gapped
    state has no quasiparticle at its Fermi surface, so a charge under which
    EVERY pair is neutral has zero susceptibility, and the residual is exactly
    flat along its potential until the shift breaks a pair:

    - 2SC: the pairs are (r,u)-(g,d) and each is T_3-neutral, so mu_3 is free.
    - CFL: every pair is neutral under the rotated charge Q~ = q_f - q_a (the
      colour read as the flavour it locks to), which moves
      (mu_C, mu_3, mu_8) by t (1, -1, -1/2). All three are free along it.

    Where the solve stops on that plateau is a property of its path, not of the
    state: moving only the RG vacuum quadrature from 24 to 12 nodes moved CFL
    at n_B = 1.2 by d mu_C = -d mu_3 = -2 d mu_8 = -9.64e-5 MeV exactly, and
    2SC's mu_3 from -3.6e-9 to -7.5e-9, with P, every density and every gap
    held to 1e-10. Freezing them asserts something the equations never fixed.
    A gapless state (a branch at zero) or T > 0 responds, and keeps them.
    """
    if T != 0.0 or point.gapless:
        return ()
    return {"2SC": ("mu_3",),
            "CFL": ("mu_C", "mu_3", "mu_8")}.get(point.pattern_realised, ())


def case_njl():
    """The four modes unpaired, plus the three pairing patterns at two points.

    The unpaired half is a warm-started sweep per mode, cold and hot, with
    leptons on AND off for the fixed-fraction ones — the charged phase is what
    a mixed-phase construction consumes, and it differs from the neutral one
    only by the lepton contribution to eps and P, which is exactly the kind of
    thing a refactor can drop with nothing else noticing.

    The paired half is deliberately NOT a sweep. Each pattern is frozen at a
    named density with the enumeration restricted to it, because what wants
    freezing there is the state each pattern reaches — the gaps, mu_8, the
    masses — and not which of them happened to win, which is a comparison of
    free energies that a legitimate change to any one of them may reorder. The
    winner IS frozen, separately and at one point, so a change in the
    enumeration is still visible.

    Kept small: a paired point diagonalises a batch of 18x18 matrices at every
    quadrature node, so the whole case is a few minutes rather than seconds.
    """
    from eos.njl import (
        Parameters, SpeciesFlags, TableSpec, build_table, solve,
        vacuum_solution,
    )

    par = Parameters.default()
    plain = SpeciesFlags(csc=False)
    grid = np.linspace(0.6, 2.0, 15)
    store = {}

    vac = vacuum_solution(par)
    store["vacuum.M"] = np.asarray(vac.M, dtype=float)
    store["vacuum.phi"] = np.asarray(vac.phi, dtype=float)
    store["vacuum.Omega"] = np.asarray(vac.Omega, dtype=float)
    store["vacuum.f_pi"] = np.asarray(vac.f_pi, dtype=float)

    for mode, fracs, leptons, temperatures in (
            ("beta_eq_neutrinoless", {}, True, (0.0, 30.0)),
            ("beta_eq_neutrino_trapped", {"Y_Le": 0.2}, True, (30.0,)),
            ("fixed_YC", {"Y_C": 0.1}, True, (0.0, 20.0)),
            ("fixed_YC", {"Y_C": 0.1}, False, (20.0,)),
            ("fixed_YC_YS", {"Y_C": 0.0, "Y_S": 0.3}, False, (20.0,))):
        tag = mode + "".join(f".{k}{v:g}" for k, v in sorted(fracs.items())) \
            + (".lep" if leptons else ".nolep")
        table = build_table(TableSpec(par=par, mode=mode,
                                      axes={"nB": grid, "T": list(temperatures)},
                                      include=plain, fixed=fracs,
                                      leptons=leptons))
        for conditions, line in zip(table.lines, table.points):
            temp = conditions["T"]
            for p in line:
                row(store, f"{tag}.T{temp:g}.n{p.n_B:.6f}", p)

    paired = SpeciesFlags(csc=True)
    for pattern, n_B, T in (("unpaired", 1.4887, 0.0), ("2SC", 1.4887, 0.0),
                            ("CFL", 1.2, 0.0), ("2SC", 1.4, 20.0)):
        point = solve(par, "beta_eq_neutrinoless", n_B, T, paired,
                      patterns=(pattern,))
        tag = f"pattern.{pattern}.n{n_B:g}.T{T:g}"
        row(store, tag, point)
        store[f"{tag}.Delta"] = np.asarray(point.Delta, dtype=float)
        store[f"{tag}.M"] = np.asarray(point.M, dtype=float)
        store[f"{tag}.mu_8"] = np.asarray(point.mu_8, dtype=float)
        flat = _flat_paired_potentials(point, T)
        for name in flat:
            store.pop(f"{tag}.{name}")
        if flat:
            store.pop(f"{tag}.x")      # the unknown vector carries them too

    chosen = solve(par, "beta_eq_neutrinoless", 1.2, 0.0, paired)
    store["enumeration.n1.2.f"] = np.asarray(chosen.f, dtype=float)
    store["enumeration.n1.2.Delta"] = np.asarray(chosen.Delta, dtype=float)
    return store


# --------------------------------------------------------------------------
# ccdm — chiral colour-dielectric quark matter, unpaired and paired
# --------------------------------------------------------------------------

def case_ccdm():
    """The derived vacuum block, the four modes unpaired, and the pairing
    patterns at named points.

    THE DENSITY GRID STARTS AT 1.3 fm^-3, not at the 0.6 the other quark
    models use, and that is physics rather than taste: below the deconfinement
    onset this model has no deconfined root at fixed density at all — the
    dielectric has closed and the quarks are not in the medium. A grid reaching
    lower would freeze a column of dropped points, which says nothing and
    breaks the moment the onset moves.

    The unpaired half is a warm-started sweep per mode, cold and hot, with
    leptons on AND off for the fixed-fraction ones — the charged phase is what
    a mixed-phase construction consumes. `fixed_YC_YS` is taken at Y_S = 0.3
    rather than at 0, because at Y_S = 0 the strange density is identically
    zero, mu_S is degenerate and there is nothing there to freeze
    (docs/DEFERRED.md).

    The paired half is deliberately NOT a sweep. Each pattern is frozen at a
    named density with the enumeration restricted to it, because what wants
    freezing is the state each pattern reaches — the gaps, mu_8, the fields —
    and not which of them happened to win, which is a comparison of free
    energies that a legitimate change to any one of them may reorder. The
    winner IS frozen, separately and at one point, so a change in the
    enumeration is still visible.

    So is the BRANCH, for the same reason and it is this model's own: the
    fields of the restored and partial branches are frozen separately at a
    density where both converge.

    Kept small: a paired point diagonalises a batch of 18x18 matrices at every
    quadrature node, so the whole case is minutes rather than seconds.
    """
    from eos.ccdm import (
        Parameters, SpeciesFlags, TableSpec, bag_constant, build_table, solve,
    )

    par = Parameters.default()
    plain = SpeciesFlags(csc=False)
    grid = np.linspace(1.3, 2.2, 10)
    store = {}

    d = par.derived
    for name in ("sigma_0", "zeta_0", "eps_sigma", "eps_zeta", "lam", "v2",
                 "lam_zeta", "v_zeta2", "C_0", "phi_0"):
        store[f"derived.{name}"] = np.asarray(getattr(d, name), dtype=float)
    store["derived.B_eff"] = np.asarray(bag_constant(par), dtype=float)

    for mode, fracs, leptons, temperatures in (
            ("beta_eq_neutrinoless", {}, True, (0.0, 30.0)),
            ("beta_eq_neutrino_trapped", {"Y_Le": 0.2}, True, (30.0,)),
            ("fixed_YC", {"Y_C": 0.1}, True, (0.0, 20.0)),
            ("fixed_YC", {"Y_C": 0.1}, False, (20.0,)),
            ("fixed_YC_YS", {"Y_C": 0.0, "Y_S": 0.3}, False, (20.0,))):
        tag = mode + "".join(f".{k}{v:g}" for k, v in sorted(fracs.items())) \
            + (".lep" if leptons else ".nolep")
        table = build_table(TableSpec(par=par, mode=mode,
                                      axes={"nB": grid,
                                            "T": list(temperatures)},
                                      include=plain, fixed=fracs,
                                      leptons=leptons))
        for conditions, line in zip(table.lines, table.points):
            temp = conditions["T"]
            for p in line:
                row(store, f"{tag}.T{temp:g}.n{p.n_B:.6f}", p)
                store[f"{tag}.T{temp:g}.n{p.n_B:.6f}.fields"] = np.asarray(
                    [p.phi_bar, p.chi, p.sigma, p.zeta, p.omega_0, p.Sigma_R],
                    dtype=float)

    for branch in ("restored", "partial"):
        point = solve(par, "beta_eq_neutrinoless", 1.5, 0.0, plain,
                      branches=(branch,))
        tag = f"branch.{branch}.n1.5.T0"
        row(store, tag, point)
        store[f"{tag}.fields"] = np.asarray(
            [point.phi_bar, point.chi, point.sigma, point.zeta], dtype=float)

    paired = SpeciesFlags(csc=True)
    for pattern, n_B, T in (("unpaired", 1.5, 0.0), ("2SC", 1.5, 0.0),
                            ("CFL", 1.5, 0.0), ("CFL", 1.6, 30.0)):
        point = solve(par, "beta_eq_neutrinoless", n_B, T, paired,
                      patterns=(pattern,))
        tag = f"pattern.{pattern}.n{n_B:g}.T{T:g}"
        row(store, tag, point)
        store[f"{tag}.Delta"] = np.asarray(point.Delta, dtype=float)
        store[f"{tag}.M_star"] = np.asarray(point.M_star, dtype=float)
        store[f"{tag}.mu_8"] = np.asarray(point.mu_8, dtype=float)

    chosen = solve(par, "beta_eq_neutrinoless", 1.5, 0.0, paired)
    store["enumeration.n1.5.f"] = np.asarray(chosen.f, dtype=float)
    store["enumeration.n1.5.Delta"] = np.asarray(chosen.Delta, dtype=float)
    return store


# --------------------------------------------------------------------------
# mixed — the eta-interpolated DD2 + vMIT hybrid engine
# --------------------------------------------------------------------------

def case_mixed():
    from eos.dd2 import Parameters, SpeciesFlags
    from eos.mixed import (
        beta_eq_neutrinoless, fixed_YC, locate_window, sweep, solve)
    from eos.mixed.adapters import default_pair
    from eos.mixed.species import SpeciesFlags as MixedFlags
    from eos.vmit.parameters import Parameters as VMITParameters

    par = Parameters.default()
    flags = SpeciesFlags(hyperons=False, deltas=False, muons=True)
    vmit = VMITParameters.default()
    # The pairing IS the parameter argument (CLAUDE.md section 5); `species`
    # carries the mixture's own sectors, here the muons of the eta-split
    # lepton domains that `flags` declares on the hadronic side.
    pair = default_pair(par, flags, vmit)
    species = MixedFlags(muons=True)
    grid = np.linspace(0.05, 1.5, 80)
    store = {}

    # eta interpolates Gibbs (0) to Maxwell (1). The window boundaries are
    # part of the result, not a by-product, so they are frozen too.
    for eta in (0.0, 0.5, 1.0):
        spec = beta_eq_neutrinoless()
        window = locate_window(pair, grid, eta, spec, species=species,
                               T=0.0)
        store[f"window.eta{eta:g}.exists"] = float(window.exists)
        store[f"window.eta{eta:g}.n_onset"] = float(window.n_onset)
        store[f"window.eta{eta:g}.n_offset"] = float(window.n_offset)

        inside = grid[(grid >= window.n_onset) & (grid <= window.n_offset)]
        for r in sweep(pair, inside[::3], eta, spec, species=species,
                             T=0.0):
            row(store, f"sweep.eta{eta:g}.n{r.n_B:.6f}", r)

    # A fixed-charge slice, leptons on and off.
    for leptons in (True, False):
        spec = fixed_YC(0.3, leptons=leptons)
        tag = "lep" if leptons else "nolep"
        for n_B in (0.4, 0.6, 0.8):
            row(store, f"yc.{tag}.n{n_B:g}",
                solve(pair, n_B, 0.0, spec, species=species, T=0.0))
    return store


# --------------------------------------------------------------------------
# zlvmit — the first-generation ZL + vMIT hybrid, kept for published results
# --------------------------------------------------------------------------

def case_zlvmit():
    from eos.zlvmit.mixed_phase_eos import (
        solve_eta0_beta, solve_eta1_beta, solve_etaX_beta)
    from eos.zl.parameters import Parameters as ZLParams
    from eos.vmit.parameters import Parameters as VMITParameters

    zl, vmit = ZLParams.default(), VMITParameters.default()
    store = {}
    for n_B in (0.4, 0.6, 0.8):
        row(store, f"eta0.n{n_B:g}",
            solve_eta0_beta(n_B, 0.0, zl_params=zl, vmit_params=vmit))
        row(store, f"eta1.n{n_B:g}",
            solve_eta1_beta(n_B, 0.0, zl_params=zl, vmit_params=vmit))
        row(store, f"etaX.n{n_B:g}",
            solve_etaX_beta(n_B, 0.0, 0.5, zl_params=zl, vmit_params=vmit))
    return store


# --------------------------------------------------------------------------
# TOV — mass-radius sequences and the maximum mass
# --------------------------------------------------------------------------

def _tov_from_points(points, tag, store):
    """Run a TOV sequence on a (P, eps, n_B) table built from solved points.

    No crust is attached: a crust file lives outside the package and its
    absence would otherwise silently change M_max at the ~1% level. The
    crust-less sequence is the reproducible thing to freeze.
    """
    from dataclasses import fields

    from eos.general.state import EOSTable_for_TOV
    from eos.astro.tov.solver import compute_tov_sequence, TOVResult

    n_B = np.array([p[0] for p in points])
    eps = np.array([p[1] for p in points])
    P = np.array([p[2] for p in points])
    order = np.argsort(n_B)
    table = EOSTable_for_TOV(P=P[order], epsilon=eps[order], nB=n_B[order])

    e_c = np.geomspace(300.0, 0.98 * eps.max(), 16)
    seq = np.asarray(
        compute_tov_sequence(table, e_c, add_crust_table="No",
                             compute_tidal=True, verbose=False,
                             backend="scipy", tov_parallel=False),
        dtype=float)
    store[f"{tag}.sequence"] = seq

    # The sequence columns follow the TOVResult field order
    # (e_c, n_c, P_c, R, M, M_b, k2, Lambda); take the index from the
    # dataclass rather than hardcoding it, so a new column cannot silently
    # turn M_max into some other quantity.
    mass_col = [f.name for f in fields(TOVResult)].index("M")
    store[f"{tag}.M_max"] = float(np.nanmax(seq[:, mass_col]))


def case_tov():
    from eos.dd2 import Parameters, SpeciesFlags
    from eos.dd2.solver import solve
    from eos.vmit.solver import solve_beta_eq_neutrinoless
    from eos.vmit.parameters import Parameters as VMITParameters
    from eos.vmit.species import SpeciesFlags as VMITFlags
    from eos.mixed import beta_eq_neutrinoless
    from eos.mixed.adapters import default_pair
    from eos.mixed.species import SpeciesFlags as MixedFlags
    from eos.mixed.hybrid import build_hybrid_table

    store = {}

    par = Parameters.default()
    flags = SpeciesFlags(hyperons=False, deltas=False, muons=True)
    grid = np.linspace(0.05, 1.3, 60)

    pts = []
    for n_B in grid:
        p = solve(par, n_B, flags, T=0.0)
        pts.append((n_B, p.eps, p.P))
    _tov_from_points(pts, "dd2", store)

    vmit = VMITParameters.default()
    pts = []
    for n_B in np.linspace(0.25, 1.5, 50):
        r = solve_beta_eq_neutrinoless(vmit, n_B, 0.0, VMITFlags())
        if r.converged:
            pts.append((n_B, r.eps, r.P))
    _tov_from_points(pts, "vmit", store)

    # Hybrid star: the stitched hadronic + mixed + quark core table.
    tab = build_hybrid_table(default_pair(par, flags, vmit), grid, 0.0,
                             beta_eq_neutrinoless(),
                             species=MixedFlags(muons=True), T=0.0)
    pts = list(zip(np.asarray(tab.n_B, dtype=float),
                   np.asarray(tab.eps, dtype=float),
                   np.asarray(tab.P, dtype=float)))
    _tov_from_points(pts, "mixed", store)
    return store


# --------------------------------------------------------------------------

CASES = {
    "dd2": case_dd2,
    "did": case_did,
    "sfho": case_sfho,
    "zl": case_zl,
    "vmit": case_vmit,
    "alphabag": case_alphabag,
    "abpr": case_abpr,
    "njl": case_njl,
    "ccdm": case_ccdm,
    "mixed": case_mixed,
    "zlvmit": case_zlvmit,
    "tov": case_tov,
}
try:                                    # present in the private repository only
    from private_cases import CASES as _PRIVATE_CASES
    CASES.update(_PRIVATE_CASES)
except ImportError:
    pass


def path_for(name):
    return HERE / f"{name}.npz"


def main(names=None):
    names = names or list(CASES)
    total = 0.0
    for name in names:
        t0 = time.time()
        data = CASES[name]()
        np.savez_compressed(path_for(name), **data)
        dt = time.time() - t0
        total += dt
        print(f"{name:10s} {len(data):5d} values  {dt:6.2f}s")
    print(f"{'total':10s} {'':5s}          {total:6.2f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
