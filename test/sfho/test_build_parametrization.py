"""`build_parametrization` — the one call that turns a sample into a par.

SFHo spells its stages out where dd2 has a wrapper, and this is that wrapper:
the held couplings onto the base, `invert_nmp` for the nucleons, the SU(6)
factors, then `from_potential_depths` for the hyperon depths and the Delta
ratios. The tests are about the ORDER being the one that holds the depths, and
about the sample carrying the same six nuclear-matter parameters dd2's does,
so one dict drives either model.
"""
import numpy as np
import pytest

from eos import sfho
from eos.sfho import nmp as sfho_nmp


NMP = dict(n_sat=0.153, E_sat=-16.0, m_eff_ratio=0.70, K_sat=222.0,
           E_sym=30.0, L_sym=45.0)
U_HYPERON = dict(U_Lambda=-27.0, U_Sigma=20.0, U_Xi=-15.0)
SU6 = dict(y_omega_Lambda=1.5, y_phi_Lambda=1.5, y_omega_Sigma=1.5,
           y_phi_Sigma=1.5, y_omega_Xi=1.875, y_phi_Xi=1.875)
DELTA = dict(x_Delta_sigma=1.15, x_Delta_omega=1.0, x_Delta_rho=1.0)
HYPERONIC = sfho.SpeciesFlags(hyperons=True, deltas=True)


def _worst_nmp_miss(par):
    got = sfho_nmp.compute_nmp(par)
    return max(abs(got[key] - want) / abs(want) for key, want in NMP.items())


def test_one_dict_drives_the_whole_parametrization():
    par, stage, message = sfho_nmp.build_parametrization(
        dict(NMP, **SU6, **U_HYPERON, **DELTA), HYPERONIC)
    assert stage == "ok", message
    assert _worst_nmp_miss(par) < 1e-9
    depths = sfho_nmp.compute_hyperon_potentials(par)
    for key, want in U_HYPERON.items():
        assert depths[key] == pytest.approx(want, abs=1e-6)


def test_the_keyword_form_agrees_with_the_sample_form():
    from_sample, _, _ = sfho_nmp.build_parametrization(
        dict(NMP, **SU6, **U_HYPERON, **DELTA), HYPERONIC)
    from_kwargs, _, _ = sfho_nmp.build_parametrization(
        dict(NMP, **SU6), HYPERONIC,
        hyperon_potentials=U_HYPERON, delta_ratios=DELTA)
    assert from_kwargs.g_sigma_N == pytest.approx(from_sample.g_sigma_N)
    assert (from_kwargs.get_coupling("lambda", "sigma")
            == pytest.approx(from_sample.get_coupling("lambda", "sigma")))


def test_the_su6_factors_go_in_before_the_depths_are_closed():
    """The order that makes this one call rather than two.

    Breaking SU(6) scales the hyperon VECTOR couplings, and U_Y holds the
    scalar and vector couplings together, so the depths survive only if
    x_sigma is re-inverted afterwards. Same depths, different x_sigma, is the
    signature of the right order; same x_sigma, different depths, of the wrong
    one.
    """
    su6, _, _ = sfho_nmp.build_parametrization(
        dict(NMP, **U_HYPERON, **DELTA), HYPERONIC)
    broken, _, _ = sfho_nmp.build_parametrization(
        dict(NMP, **SU6, **U_HYPERON, **DELTA), HYPERONIC)
    for par in (su6, broken):
        depths = sfho_nmp.compute_hyperon_potentials(par)
        for key, want in U_HYPERON.items():
            assert depths[key] == pytest.approx(want, abs=1e-6)
    assert (broken.get_coupling("xi0", "sigma")
            != pytest.approx(su6.get_coupling("xi0", "sigma")))


@pytest.mark.parametrize("held", [
    {"m_omega": 1017.0},
    {"g_phi_N": 4.0},
    {"c3": -2.32, "m_sigma": 600.0},
])
def test_the_held_couplings_leave_the_nmps_where_they_were(held):
    """What makes them worth an axis: no NMP row constrains them.

    They are inherited from `par_base` rather than fitted, so the closure
    absorbs them into the six couplings it does fit and the imposed targets
    come back unchanged. That is why pinning them silently understates a
    posterior rather than biasing the nuclear-matter sector.
    """
    par, stage, message = sfho_nmp.build_parametrization(
        NMP, HYPERONIC, hyperon_potentials=U_HYPERON,
        pinned=held, delta_ratios=DELTA)
    assert stage == "ok", message
    for name, value in held.items():
        assert getattr(par, name) == value
    assert _worst_nmp_miss(par) < 1e-6


def test_a_nucleonic_call_attaches_no_strange_sector():
    par, stage, _ = sfho_nmp.build_parametrization(NMP, sfho.SpeciesFlags())
    assert stage == "ok"
    assert not any(name in par.couplings_map for name in ("lambda", "xi0"))


def test_an_unrealisable_target_is_a_return_value_not_an_exception():
    """A sampler walks into these constantly and must be able to score one.

    E_sat = -60 MeV is not a hard infeasibility -- that raises, and is a
    statement that there is nothing to find -- but a target the isoscalar
    solve cannot reach, which comes back as a stage and a message.
    """
    par, stage, message = sfho_nmp.build_parametrization(
        dict(NMP, E_sat=-60.0), HYPERONIC, hyperon_potentials=U_HYPERON)
    assert stage == "inversion_failed"
    assert par is None and "gate" in message


def test_a_hard_infeasibility_still_raises():
    """The other half of section 6: unreachable is scored, impossible raises."""
    with pytest.raises(ValueError, match="infeasible"):
        sfho_nmp.build_parametrization(dict(NMP, m_eff_ratio=0.05), HYPERONIC)


def test_the_sample_keys_are_the_ones_dd2_uses():
    """One sample dict has to drive either model, so the names must match."""
    from eos.dd2 import nmp as dd2_nmp
    shared = ("U_Lambda", "U_Sigma", "U_Xi",
              "x_Delta_sigma", "x_Delta_omega", "x_Delta_rho")
    for key in shared + dd2_nmp.SU6_FACTOR_KEYS:
        assert key in sfho_nmp.SECTOR_KEYS
        assert key in dd2_nmp.SECTOR_KEYS
    assert sfho_nmp.SU6_FACTOR_KEYS == dd2_nmp.SU6_FACTOR_KEYS
