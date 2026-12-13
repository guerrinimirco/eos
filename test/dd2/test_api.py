"""The uniform model API: eos_point / eos_table / eos_response.

What must hold: the wrappers add a convergence status without changing a
number (each value equals the direct solver call), non-convergence is a
return value rather than an exception, unimplemented requests raise instead
of silently doing nothing, and the progress callback fires once per line.
"""
import numpy as np
import pytest

from eos.dd2 import (
    Parameters, SpeciesFlags, eos_point, eos_table, eos_response,
    compute_nmp, invert_nmp, solve,
)


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def flags():
    return SpeciesFlags(hyperons=False, muons=True)


def test_point_matches_the_direct_solve(par, flags):
    api = eos_point(par, "beta_eq_neutrinoless", flags, n_B=0.16, T=0.0)
    direct = solve(par, 0.16, flags, T=0.0)
    assert api.ok
    assert api.point.P == direct.P
    assert api.point.eps == direct.eps
    assert api.point.matter.mu_eff_i["n"] == direct.matter.mu_eff_i["n"]


def test_nonconvergence_is_a_return_value(par, flags):
    """Y_C = 2 asks for twice more charge than baryons: unsatisfiable."""
    result = eos_point(par, "fixed_YC", flags, n_B=0.16, T=0.0, Y_C=2.0)
    assert not result.ok
    assert result.point is None
    assert "failed" in result.message


def test_leptons_flag_selects_the_neutralized_flavor(par, flags):
    lep = eos_point(par, "fixed_YC", flags, n_B=0.32, T=10.0, Y_C=0.3,
                    leptons=True)
    bare = eos_point(par, "fixed_YC", flags, n_B=0.32, T=10.0, Y_C=0.3,
                     leptons=False)
    assert lep.ok and bare.ok
    assert bare.point.leptons.densities['e-'] == 0.0
    assert lep.point.leptons.densities['e-'] + lep.point.leptons.densities['mu-'] == pytest.approx(0.3 * 0.32, rel=1e-8)


def test_spec_condition_name_Y_Le(par):
    trapped = eos_point(par, "beta_eq_neutrino_trapped",
                        SpeciesFlags(neutrinos=True), n_B=0.32, T=10.0,
                        Y_Le=0.4)
    assert trapped.ok
    Y_Le = (trapped.point.leptons.densities['e-'] + trapped.point.leptons.densities['nu_e']) / 0.32
    assert Y_Le == pytest.approx(0.4, rel=1e-8)


def test_muon_family_raises_not_ignores(par, flags):
    with pytest.raises(NotImplementedError):
        eos_point(par, "beta_eq_neutrino_trapped",
                  SpeciesFlags(neutrinos=True), n_B=0.32, T=10.0,
                  Y_Le=0.3, Y_Lmu=0.1)


def test_exactly_one_temperature_axis(par, flags):
    """A malformed call is a programming error and raises; only what the
    solve says about the state is a return value."""
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_neutrinoless", flags, n_B=0.16, T=0.0, SnB=1.0)
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_neutrinoless", flags, n_B=0.16)


def test_entropy_axis_hits_the_target(par, flags):
    r = eos_point(par, "beta_eq_neutrinoless", flags, n_B=0.32, SnB=1.0)
    assert r.ok
    assert r.point.s / 0.32 == pytest.approx(1.0, abs=1e-4)


def test_table_progress_fires_once_per_line(par, flags):
    calls = []
    result = eos_table(par, "beta_eq_neutrinoless", flags,
                       axes={"nB": np.linspace(0.1, 0.4, 7), "T": [0.0, 10.0]},
                       progress=calls.append)
    assert len(result.points) == 2
    assert len(calls) == 2
    assert [c["line"] for c in calls] == [1, 2]
    assert all(c["n_lines"] == 2 and c["n_requested"] == 7
               and c["n_solved"] == 7 and c["elapsed_s"] > 0 for c in calls)


def test_response_equilibrium_matches_direct(par, flags):
    from eos.dd2.backends.responses_jac import sound_speed_eq, susceptibilities
    resp = eos_response(par, "beta_eq_neutrinoless", flags,
                        frozen="equilibrium", n_B=0.32, T=0.0)
    assert resp["cs2_isothermal"] == sound_speed_eq(par, 0.32, flags, T=0.0)
    assert np.array_equal(resp["chi"], susceptibilities(par, 0.32, flags, T=0.0))


def test_both_freezes_return_both_sound_speeds(par, flags):
    """A freeze names the COMPOSITION axis, the key names the THERMAL one
    (CLAUDE.md section 5), so each freeze returns both speeds. At T = 0 the
    pair coincides; at T > 0 the adiabatic one is C_P/C_V times the other."""
    for frozen, extra in (("equilibrium", {}), ("composition", {"Y_p": 0.3})):
        cold = eos_response(par, "beta_eq_neutrinoless", flags, frozen=frozen,
                            n_B=0.32, T=0.0, **extra)
        assert {"cs2_isothermal", "cs2_adiabatic"} <= set(cold)
        assert cold["cs2_adiabatic"] == pytest.approx(cold["cs2_isothermal"],
                                                      rel=1e-12)

    hot = eos_response(par, "beta_eq_neutrinoless", flags,
                       frozen="equilibrium", n_B=0.32, T=15.0)
    assert hot["cs2_adiabatic"] == pytest.approx(
        hot["C_P"] / hot["C_V"] * hot["cs2_isothermal"], rel=1e-12)
    assert hot["cs2_adiabatic"] > hot["cs2_isothermal"]        # C_P > C_V

    from eos.dd2.responses import _frozen_derivs
    hot = eos_response(par, "beta_eq_neutrinoless", flags,
                       frozen="composition", n_B=0.32, T=15.0, Y_p=0.3)
    d = _frozen_derivs(par, 0.32, 0.3, 15.0)
    C_V = 15.0 * d["dsig_dT"]
    C_P = 15.0 * (d["dsig_dT"] - d["dsig_dn"] * d["dP_dT"] / d["dP_dn"])
    assert hot["cs2_adiabatic"] == pytest.approx(
        C_P / C_V * hot["cs2_isothermal"], rel=1e-8)
    assert hot["cs2_adiabatic"] > hot["cs2_isothermal"]


def test_response_unwired_freeze_raises(par, flags):
    with pytest.raises(NotImplementedError):
        eos_response(par, "beta_eq_neutrinoless", flags, frozen="chi",
                     n_B=0.32)


def test_unknown_mode_raises_not_returns(par, flags):
    with pytest.raises(ValueError):
        eos_point(par, "beta_eq_wrong", flags, n_B=0.16, T=0.0)


# --- the NMP closure ------------------------------------------------------

def test_inversion_without_Q_sat_predicts_it(par):
    """The default closure: {n_sat, E_sat, m*/m, K_sat, E_sym, L_sym} in,
    Q_sat and K_sym out as predictions OF THE CLOSURE, not of DD2.

    A prediction is the closure's, not DD2's: with only K_sat imposed, the
    four free couplings land on a set whose Q_sat is 168.672 against the
    published table's 168.787. What the closure owes is self-consistency —
    status.predictions must agree with a forward map of the couplings it
    returned — plus the round trip on the six NMPs it was given.

    Tolerances measured, not fitted, and they are tight because there is no
    stencil left on either side: both predictions and the forward map take
    their derivatives from `nmp.snm_derivatives`. Measured on python.org
    3.14.2 / numpy 2.3.5 / scipy 1.17.0, the prediction/forward gap is 5.1e-11
    on Q_sat and 4.5e-13 on K_sym, and the round trip on the six imposed
    values is worst at 2.7e-11 (K_sat). These used to be 0.5 MeV and 1e-2,
    which is what a third finite difference at h = 1e-4 cost: an h-sweep
    placed it 0.25 MeV off its own [2e-4, 1e-3] plateau, so two evaluations of
    the same Q_sat differed by up to ~0.5 MeV.
    """
    nmp = compute_nmp(par)
    six = {k: nmp[k] for k in ("n_sat", "E_sat", "m_eff_ratio", "K_sat",
                               "E_sym", "L_sym")}
    inv, status = invert_nmp(six)
    assert status.ok
    back = compute_nmp(inv)
    assert status.predictions["Q_sat"] == pytest.approx(back["Q_sat"], abs=1e-8)
    assert status.predictions["K_sym"] == pytest.approx(back["K_sym"], abs=1e-9)
    for key, target in six.items():
        assert back[key] == pytest.approx(target, abs=1e-8), key
    # the pins: c_sigma and c_omega are the published values exactly. b_sigma
    # is FITTED by this closure and comes back at the published value to 5e-6
    # -- recovered rather than held, which is the stronger statement.
    assert inv.c_sigma == par.c_sigma
    assert inv.c_omega == par.c_omega
    assert inv.b_sigma == pytest.approx(par.b_sigma, rel=1e-4)


def test_a_Q_sat_key_does_not_select_a_closure(par):
    """A "Q_sat" key in the target dict changes nothing; the argument decides.

    This asserts the opposite of its predecessor, deliberately. Routing on the
    key sent `from_nmp(compute_nmp(par))` -- the natural round trip, and the
    call every caller with a whole NMP dict makes -- into the Q_sat-imposing
    closure, which is the noisier of the two: its Q_sat row is a third finite
    difference spanning 2.48 MeV over h in [5e-5, 5e-4], and the closure
    amplifies that floor by ~259. Selecting the worse system on the accident of
    a key being present is what the None default did, so the default is now a
    plain False and the key is inert.
    """
    nmp = compute_nmp(par)
    six = {k: nmp[k] for k in ("n_sat", "E_sat", "m_eff_ratio", "K_sat",
                               "E_sym", "L_sym")}

    _, without = invert_nmp(six)
    assert without.ok, without.message
    assert "Q_sat" in without.predictions      # predicted, never imposed

    # An absurd Q_sat must not move a single bit of the answer.
    _, with_key = invert_nmp(dict(six, Q_sat=1e4))
    assert with_key.isoscalar_residual == without.isoscalar_residual
    assert with_key.predictions["Q_sat"] == without.predictions["Q_sat"]

    # Asking for it explicitly DOES select the other system. The RESIDUAL no
    # longer says so -- both closures are checked against the same P and K_sat
    # rows and both land at ~1e-13, so the two numbers can coincide -- but the
    # systems differ where it counts: the default closure holds c_sigma and
    # predicts Q_sat, the imposed one fits c_sigma and hits Q_sat exactly.
    par_imposed, imposed = invert_nmp(dict(six, Q_sat=nmp["Q_sat"]),
                                      impose_Q_sat=True)
    par_without, _ = invert_nmp(six)
    assert imposed.ok, imposed.message
    assert par_imposed.c_sigma != par_without.c_sigma       # fitted vs held
    assert imposed.predictions["Q_sat"] == pytest.approx(nmp["Q_sat"], abs=1e-6)


def test_impose_flag_without_the_value_raises(par):
    nmp = compute_nmp(par)
    six = {k: nmp[k] for k in ("n_sat", "E_sat", "m_eff_ratio", "K_sat",
                               "E_sym", "L_sym")}
    with pytest.raises(ValueError):
        invert_nmp(six, impose_Q_sat=True)


def test_forward_map_reports_K_sym(par):
    nmp = compute_nmp(par)
    assert "K_sym" in nmp
    # DD2's symmetry energy is known to soften above saturation: K_sym < 0.
    assert -200.0 < nmp["K_sym"] < 0.0
