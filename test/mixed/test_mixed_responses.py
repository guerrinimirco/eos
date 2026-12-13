"""
The two sound speeds of a hadron-quark mixture.

The sharp checks are the pure-phase limits — at chi = 0 the frozen sound speed
must reproduce the DD2 nucleonic one exactly — and the Maxwell contrast, which
is the whole reason for having two definitions: across a constant-pressure
plateau c_eq goes to zero while c_ad, holding the phase fraction fixed, does
not.
"""
from dataclasses import replace

import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.dd2.nmp import from_hyperon_potentials, from_delta_potential
from eos.dd2.responses import sound_speed_isothermal_frozen
from eos.dd2.solver import solve
from eos.mixed import (
    beta_eq_neutrinoless, locate_window, sweep,
    sound_speed_eq, sound_speed_frozen, sound_speed_frozen_pure,
    adiabatic_index, frozen_along,
)
from eos.mixed.adapters import default_pair
from eos.mixed.species import SpeciesFlags as MixedFlags
from eos.vmit.parameters import Parameters as VMITParameters


@pytest.fixture(scope="module")
def setup():
    par = Parameters.default()
    flags = SpeciesFlags(hyperons=False, muons=False)
    grid = np.linspace(0.1 * par.n_sat, 12.0 * par.n_sat, 200)
    return par, flags, grid, default_pair(par, flags)


def _window_states(setup, eta):
    par, flags, grid, pair = setup
    spec = beta_eq_neutrinoless()
    w = locate_window(pair, grid, eta, spec, T=0.0)
    assert w.exists, f"no window at eta={eta}"
    inside = grid[(grid >= w.n_onset) & (grid <= w.n_offset)]
    return sweep(pair, inside, eta, spec, T=0.0)


def test_eq_is_dP_deps():
    """sound_speed_eq is exactly dP/deps — pinned on an analytic case where the
    answer is known, so the definition cannot drift."""
    eps = np.linspace(100.0, 500.0, 50)
    P = 0.25 * eps + 7.0                       # c^2 = 1/4 everywhere
    assert np.allclose(sound_speed_eq(P, eps), 0.25)
    assert np.isnan(sound_speed_eq([1.0], [1.0])).all()


def test_adiabatic_index_relation():
    eps = np.linspace(100.0, 500.0, 50)
    P = 0.25 * eps + 7.0
    assert np.allclose(adiabatic_index(P, eps), (eps + P) / P * 0.25)


def test_pure_hadronic_limit_matches_dd2(setup):
    """chi = 0, leptons off: must reproduce eos.dd2
    sound_speed_isothermal_frozen.

    That function is nucleonic matter at fixed Y_p with NO leptons, so the
    comparison is only like-for-like with leptons=False. With them on the
    values differ by a few percent, which is physics, not error.
    """
    par, flags, _grid, pair = setup
    r = _window_states(setup, 0.0)[10]
    n_H = r.th_H.n_B
    Y_C = r.th_H.n_C / n_H

    got = sound_speed_frozen(pair, replace(r, chi=0.0), leptons=False)
    want = sound_speed_isothermal_frozen(par, n_H, Y_C, T=0.0)
    assert got == pytest.approx(want, rel=1e-8)

    with_leptons = sound_speed_frozen(pair, replace(r, chi=0.0), leptons=True)
    assert with_leptons != pytest.approx(want, rel=1e-4), \
        "leptons must change the answer; if not, they are not being added"


def test_pure_quark_limit_is_physical(setup):
    par, flags, _grid, pair = setup
    r = _window_states(setup, 0.0)[10]
    c = sound_speed_frozen(pair, replace(r, chi=1.0))
    assert 0.0 < c <= 1.0


@pytest.mark.parametrize("eta", [0.0, 0.3, 1.0])
def test_frozen_exceeds_equilibrium_in_the_window(setup, eta):
    par, flags, _grid, pair = setup
    rs = _window_states(setup, eta)
    P = np.array([r.P for r in rs])
    eps = np.array([r.eps for r in rs])
    c_eq = sound_speed_eq(P, eps)
    c_ad = frozen_along(pair, rs)

    good = np.isfinite(c_eq) & np.isfinite(c_ad)
    assert good.sum() == len(rs), "frozen sound speed left gaps in the window"
    assert np.all(c_ad[good] > c_eq[good])
    assert np.all(c_ad[good] > 0.0) and np.all(c_ad[good] <= 1.0)
    assert np.all(c_eq[good] >= -1e-6) and np.all(c_eq[good] <= 1.0)


def test_maxwell_plateau_collapses_c_eq_only(setup):
    """The contrast that justifies having both definitions."""
    par, flags, _grid, pair = setup
    rs = _window_states(setup, 1.0)
    P = np.array([r.P for r in rs])
    eps = np.array([r.eps for r in rs])

    c_eq = sound_speed_eq(P, eps)
    c_ad = frozen_along(pair, rs)
    assert np.max(np.abs(c_eq)) < 1e-6, "eta=1 is a plateau: c_eq must vanish"
    assert np.min(c_ad) > 0.1, "c_ad must NOT collapse — chi is frozen"


def test_the_pure_entry_point_is_the_chi0_and_chi1_limits(setup):
    """`sound_speed_frozen_pure` must BE the chi -> 0 and chi -> 1 limits.

    It is what the wings outside the window are drawn with, so if it used a
    different freeze the curve would step at the transition — exactly the
    artefact one would then read as physics. Since both go through the same
    `Phase.frozen_thermo` capability, this pins the mixture's own weighting
    and lepton bookkeeping at the endpoints rather than two implementations
    against each other: the two-implementation version of this check is what
    the DD2 warm-start shortcut used to be.
    """
    _par, flags, _grid, pair = setup
    r = _window_states(setup, 0.0)[10]

    had = sound_speed_frozen_pure(pair[0], r.th_H, T=r.T, muons=flags.muons,
                                  mu_slot=r.potentials[pair[0].slot("H")])
    assert had == pytest.approx(
        sound_speed_frozen(pair, replace(r, chi=0.0)), rel=1e-10)

    qrk = sound_speed_frozen_pure(pair[1], r.th_Q, T=r.T, muons=flags.muons,
                                  mu_slot=r.potentials[pair[1].slot("Q")])
    assert qrk == pytest.approx(
        sound_speed_frozen(pair, replace(r, chi=1.0)), rel=1e-10)


def test_strange_hadronic_phase_leaves_no_gaps():
    """The frozen re-solve must be warm-started, or it fails outright.

    With hyperons and Deltas active the hadronic component of the mixture
    carries Y_S ~ 0.5 and a slightly negative Y_C. `solve`'s default seed
    is nucleonic beta equilibrium, which is nowhere near that state: seeded
    cold, the perturbed solves stall at a residual of order 1 and roughly one
    point in six of the sequence comes back nan, breaking c_ad into pieces.
    Seeded from the mixture's own hadronic state they all converge.
    """
    par = Parameters.default()
    par = from_hyperon_potentials(
        U_Lambda=-30.0, U_Sigma=30.0, U_Xi=-10.0, base=par)
    par = from_delta_potential(
        U_Delta=-100.0, x_Delta_omega=1.20, x_Delta_rho=1.00, base=par)
    flags = SpeciesFlags(hyperons=True, deltas=True, muons=True)
    vmit = VMITParameters.default()

    grid = np.linspace(0.1 * par.n_sat, 12.0 * par.n_sat, 80)
    spec = beta_eq_neutrinoless()
    pair = default_pair(par, flags, vmit)
    species = MixedFlags(hyperons=True, deltas=True, muons=True)
    w = locate_window(pair, grid, 0.0, spec, T=0.0)
    assert w.exists, "no transition: this test needs a mixed phase to sample"
    inside = grid[(grid >= w.n_onset) & (grid <= w.n_offset)]
    rs = sweep(pair, inside, 0.0, spec, species=species, T=0.0)
    assert len(rs) >= 5

    c_ad = frozen_along(pair, rs, species=species)
    assert np.all(np.isfinite(c_ad)), \
        f"{int(np.isnan(c_ad).sum())} of {c_ad.size} frozen solves failed"
    assert np.all((c_ad > 0.0) & (c_ad <= 1.0))


def test_chi_outside_unit_interval_is_clamped(setup):
    """solve does not clamp chi (its sign classifies the phase), but a
    frozen sound speed at chi < 0 is undefined; the pure wing is the answer."""
    par, flags, _grid, pair = setup
    r = _window_states(setup, 0.0)[10]
    lo = sound_speed_frozen(pair, replace(r, chi=-0.4))
    at0 = sound_speed_frozen(pair, replace(r, chi=0.0))
    assert lo == pytest.approx(at0, rel=1e-12)
