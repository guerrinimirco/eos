"""The uniform model API for vMIT: eos_point / eos_table / eos_response.

What must hold: the wrapper adds a convergence status without changing a
number, non-convergence comes back as a return value, a malformed call raises
before any solve, an unimplemented request raises rather than being ignored,
and the progress callback fires once per line.
"""
import numpy as np
import pytest

from eos.vmit import (
    SpeciesFlags, Parameters, eos_point, eos_table, eos_response,
    Parameters, solve_beta_eq_neutrinoless, RESIDUAL_TOL, RESPONSE_FREEZES,
)


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


def test_point_matches_the_direct_solve(par):
    # One flags object, handed to both sides: since the solver takes the
    # object itself there is no second default for the two calls to disagree
    # about.
    flags = SpeciesFlags(photons=False)
    api = eos_point(par, "beta_eq_neutrinoless", flags, n_B=0.8, T=10.0)
    direct = solve_beta_eq_neutrinoless(par, 0.8, 10.0, flags)
    assert api.ok
    assert api.point.P == direct.P
    assert api.point.eps == direct.eps
    assert api.point.mu_B == direct.mu_B


def test_nonconvergence_is_a_return_value():
    """A sampler walks into unphysical parameter space constantly and must be
    able to score the point and move on. a = 1e6 fm^2 is repulsion six orders
    of magnitude past anything physical; the solve does not reach the gate,
    and that comes back as a status rather than an exception.

    This read a = 1e4 until `eos.general.solve.newton_polish` was added. That
    point was never a state with no root -- it was a solve that STOPPED at a
    scaled residual of 5.9e-9, nine decades down and a hundredth of a
    Newton step from a genuine root, which is exactly the case the polish
    exists to rescue. It now converges to 1.8e-12, so it no longer says
    anything about what happens when a solve fails. The vehicle moved out to
    where the residual saturates at 3.3e-2 -- seven decades ABOVE the gate and
    flat in `a` from 3e5 upward, so it is the equations having no root here
    rather than an iteration count running out.
    """
    absurd = Parameters(name="absurd", a=1.0e6)
    result = eos_point(absurd, "beta_eq_neutrinoless", n_B=0.8, T=0.0)
    assert not result.ok
    assert result.point is None
    assert "residual" in result.message


def test_density_domain_is_stated_not_discovered(par):
    """The equations have roots at n_B <= 0 -- a net-antiquark state solves
    them -- so a non-positive density has to be rejected up front, as the
    programming error it is, rather than returned as a converged state."""
    for n_B in (0.0, -0.5):
        with pytest.raises(ValueError):
            eos_point(par, "beta_eq_neutrinoless", n_B=n_B, T=10.0)


def test_a_wild_warm_start_is_recovered(par):
    """A warm start carried across a threshold can land outside the basin, so
    a solve that misses the gate retries from the mode's own default guess."""
    from eos.vmit import solve_fixed_yc_ys
    # Seven entries: the leptonic layout, so the solve must be asked for
    # with `leptons=True` -- it defaults False (ticket 91) and the
    # leptonless unknown vector has six.
    wild = np.array([1e6, -1e6, 1e6, 1e5, 1e5, -1e5, 1e6])
    r = solve_fixed_yc_ys(par, 0.8, 0.0, 1.0, 10.0, SpeciesFlags(),
                          leptons=True, initial_guess=wild)
    clean = solve_fixed_yc_ys(par, 0.8, 0.0, 1.0, 10.0, SpeciesFlags(),
                              leptons=True)
    assert r.converged
    assert r.P == pytest.approx(clean.P, rel=1e-8)


def test_converged_states_are_inside_the_gate(par):
    for n_B in (0.45, 0.80, 1.30):
        r = eos_point(par, "beta_eq_neutrinoless", n_B=n_B, T=10.0)
        assert r.ok
        assert r.point.error <= RESIDUAL_TOL


def test_leptons_flag_selects_the_neutralized_flavor(par):
    """leptons=True adds the electrons that make the total system neutral;
    leptons=False leaves charged quark matter, which is what each pure phase
    of a mixed-phase construction needs."""
    lep = eos_point(par, "fixed_YC", n_B=0.8, T=10.0, Y_C=0.3, leptons=True)
    bare = eos_point(par, "fixed_YC", n_B=0.8, T=10.0, Y_C=0.3, leptons=False)
    assert lep.ok and bare.ok
    assert bare.point.n_e == 0.0
    assert lep.point.n_e == pytest.approx(0.3 * 0.8, rel=1e-8)
    # the quark sector is the same matter either way; only the leptons differ
    assert lep.point.n_u == pytest.approx(bare.point.n_u, rel=1e-8)


def test_spec_condition_name_Y_Le(par):
    trapped = eos_point(par, "beta_eq_neutrino_trapped", n_B=0.8, T=10.0,
                        Y_Le=0.4)
    assert trapped.ok
    Y_L = (trapped.point.n_e + trapped.point.n_nu) / 0.8
    assert Y_L == pytest.approx(0.4, rel=1e-8)


def test_muon_family_raises_not_ignores(par):
    with pytest.raises(NotImplementedError):
        eos_point(par, "beta_eq_neutrino_trapped", n_B=0.8, T=10.0,
                  Y_Le=0.3, Y_Lmu=0.1)


def test_hadronic_species_flags_raise(par):
    """A quark phase has no hyperons: strangeness enters through the s quark.
    Asking for one is a programming error, not a no-op."""
    for flag in ("hyperons", "deltas", "thermal_mesons", "muons",
                 "thermal_neutrinos"):
        with pytest.raises(NotImplementedError):
            SpeciesFlags(**{flag: True})


def test_exactly_one_temperature_axis(par):
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_neutrinoless", n_B=0.8, T=10.0, SnB=1.0)
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_neutrinoless", n_B=0.8)


def test_unknown_mode_and_wrong_fractions_raise(par):
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_wrong", n_B=0.8, T=10.0)
    with pytest.raises(ValueError):
        eos_point(par, "fixed_YC", n_B=0.8, T=10.0)              # needs Y_C
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_neutrinoless", n_B=0.8, T=10.0, Y_C=0.3)


def test_entropy_axis_hits_the_target(par):
    r = eos_point(par, "beta_eq_neutrinoless", n_B=0.8, SnB=1.5)
    assert r.ok
    assert r.point.s / 0.8 == pytest.approx(1.5, abs=1e-4)
    assert r.point.T > 0.0


def test_photons_flag_is_the_only_difference_it_makes(par):
    """Photons carry no conserved charge, so switching them off must move
    eps, P and s and leave the composition alone."""
    on = eos_point(par, "beta_eq_neutrinoless", SpeciesFlags(photons=True),
                   n_B=0.8, T=30.0)
    off = eos_point(par, "beta_eq_neutrinoless", SpeciesFlags(photons=False),
                    n_B=0.8, T=30.0)
    assert on.ok and off.ok
    assert on.point.n_u == pytest.approx(off.point.n_u, rel=1e-10)
    assert on.point.P > off.point.P
    assert on.point.s > off.point.s


def test_table_progress_fires_once_per_line(par):
    calls = []
    result = eos_table(par, "beta_eq_neutrinoless",
                       axes={"nB": np.linspace(0.4, 1.2, 7), "T": [0.0, 10.0]},
                       progress=calls.append)
    assert len(result.points) == 2
    assert len(calls) == 2
    assert [c["line"] for c in calls] == [1, 2]
    assert all(c["n_lines"] == 2 and c["n_requested"] == 7
               and c["n_solved"] == 7 and c["elapsed_s"] > 0 for c in calls)
    assert [c["temp"] for c in calls] == [0.0, 10.0]
    assert all(c["temp_key"] == "T" and c["fracs"] == {} for c in calls)


def test_table_fraction_axis_becomes_lines(par):
    result = eos_table(par, "fixed_YC",
                       axes={"nB": [0.6, 0.9], "T": [10.0],
                             "Y_C": [0.0, 0.2, 0.4]})
    assert len(result.points) == 3
    assert [line["Y_C"] for line in result.lines] == [0.0, 0.2, 0.4]


def test_response_equilibrium(par):
    resp = eos_response(par, "beta_eq_neutrinoless", n_B=0.8, T=20.0)
    assert 0.0 <= resp["cs2_isothermal"] <= 1.0
    assert resp["C_V"] > 0.0


def test_response_unwired_freeze_raises(par):
    assert RESPONSE_FREEZES == ("equilibrium",)
    with pytest.raises(NotImplementedError):
        eos_response(par, "beta_eq_neutrinoless", frozen="composition",
                     n_B=0.8, T=10.0)


def test_parameters_are_arguments(par):
    """Two parametrizations coexist in one process and do not interfere: the
    requirement inference depends on."""
    soft = Parameters(name="soft", B4=150.0, a=0.0)
    stiff = Parameters(name="stiff", B4=150.0, a=0.4)
    a = eos_point(soft, "beta_eq_neutrinoless", n_B=0.8, T=0.0)
    b = eos_point(stiff, "beta_eq_neutrinoless", n_B=0.8, T=0.0)
    again = eos_point(soft, "beta_eq_neutrinoless", n_B=0.8, T=0.0)
    assert a.ok and b.ok
    assert b.point.P > a.point.P      # repulsion stiffens it
    assert again.point.P == a.point.P  # no state carried over
