"""The hyperon vector couplings from flavour SU(3).

SU(3) with ideal omega-phi mixing leaves two numbers in the vector sector,
z = g8/g1 and alpha_V = F/(F+D); SU(6) is z = 1/sqrt(6), alpha_V = 1, and is
the one point where the phi does not couple to the nucleon.
`couplings.su3_vector_ratios` is that map; `su3_breaking_factors` puts it into
dd2's storage, where the nucleon couples to no phi, by an exact rotation of the
(omega, phi) pair. What is pinned: the published closed forms, the SU(6)
point, the rotation leaving every baryon's vector self-energy unchanged, and
`build_parametrization` holding the depths and the nucleon sector while z moves.
"""
import math

import numpy as np
import pytest

from eos import dd2
from eos.dd2 import nmp as dd2_nmp
from eos.dd2.couplings import (su3_vector_ratios, su3_breaking_factors,
                               SU6_HYPERON)
from eos.dd2.parameters import Parameters


Z_SU6 = 1.0 / math.sqrt(6.0)
M_OMEGA, M_PHI = 783.0, 1019.45
NMP = dict(n_sat=0.153, E_sat=-16.0, m_eff_ratio=0.65, K_sat=230.0,
           E_sym=32.0, L_sym=50.0)
HYPERONIC = dd2.SpeciesFlags(hyperons=True)


def test_weissenborn_eq11_at_alpha_one():
    """PRC 85, 065802 (2012), Eq. 11, written out independently."""
    s2, s3, s6 = math.sqrt(2), math.sqrt(3), math.sqrt(6)
    for z in (0.0, 0.2, Z_SU6, 0.7):
        d = s2 + s3 * z
        got = su3_vector_ratios(z, 1.0)
        assert got["Lambda"][0] == pytest.approx(s2 / d, rel=1e-14)
        assert got["Sigma"][0] == pytest.approx(s2 / d, rel=1e-14)
        assert got["Xi"][0] == pytest.approx((s2 - s3 * z) / d, abs=1e-14)
        assert got["N"][1] == pytest.approx((s6 * z - 1.0) / d, abs=1e-14)
        assert got["Lambda"][1] == pytest.approx(-1.0 / d, rel=1e-14)
        assert got["Xi"][1] == pytest.approx(-(1.0 + s6 * z) / d, rel=1e-14)


def test_weissenborn_eq10_at_su6_z():
    """Eq. 10: alpha_V varied at z = 1/sqrt(6)."""
    s2 = math.sqrt(2)
    for a in (0.0, 0.3, 1.0):
        d = 4 * a + 5
        got = su3_vector_ratios(Z_SU6, a)
        assert got["Lambda"][0] == pytest.approx((2 * a + 4) / d, rel=1e-14)
        assert got["Sigma"][0] == pytest.approx((8 - 2 * a) / d, rel=1e-14)
        assert got["Xi"][0] == pytest.approx((5 - 2 * a) / d, rel=1e-14)
        assert got["N"][1] == pytest.approx(s2 * (4 * a - 4) / d, abs=1e-14)
        assert got["Sigma"][1] == pytest.approx(-s2 * (2 * a + 1) / d, rel=1e-14)


def test_su6_point_is_every_factor_one():
    factors = su3_breaking_factors(Z_SU6, 1.0, M_OMEGA, M_PHI)
    assert all(v == pytest.approx(1.0, abs=1e-14) for v in factors.values())
    assert su3_vector_ratios(Z_SU6)["N"][1] == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("z, alpha_V", [(0.0, 1.0), (0.3, 1.0), (0.6, 1.0),
                                        (Z_SU6, 0.5)])
def test_rotation_preserves_the_vector_self_energies(z, alpha_V):
    """M_BC = x_wB x_wC/m_w^2 + x_pB x_pC/m_p^2, times Gamma_omegaN^2, is all
    uniform mean-field matter sees of the vector couplings. Physical couplings
    (nucleon on the phi) and stored ones (nucleon off it, Gamma rescaled by
    kappa) must give the same matrix."""
    phys = su3_vector_ratios(z, alpha_V)
    factors = su3_breaking_factors(z, alpha_V, M_OMEGA, M_PHI)
    kappa2 = 1.0 + phys["N"][1] ** 2 * (M_OMEGA / M_PHI) ** 2
    reps = {"N": None, "Lambda": "Lambda", "Sigma": "Sigma0", "Xi": "Xi0"}
    physical, stored = {}, {}
    for mult, rep in reps.items():
        physical[mult] = phys[mult]
        if rep is None:
            stored[mult] = (1.0, 0.0)
        else:
            su6 = SU6_HYPERON[rep]
            stored[mult] = (factors[f"y_omega_{mult}"] * su6["x_omega"],
                            factors[f"y_phi_{mult}"] * su6["phi_over_omegaN"])
    for b in reps:
        for c in reps:
            m_phys = (physical[b][0] * physical[c][0] / M_OMEGA ** 2
                      + physical[b][1] * physical[c][1] / M_PHI ** 2)
            m_stored = kappa2 * (stored[b][0] * stored[c][0] / M_OMEGA ** 2
                                 + stored[b][1] * stored[c][1] / M_PHI ** 2)
            assert m_stored == pytest.approx(m_phys, rel=1e-13, abs=1e-22)


def test_su6_z_reproduces_dd2y():
    plain, stage, _ = dd2_nmp.build_parametrization(NMP, HYPERONIC)
    su3, stage3, _ = dd2_nmp.build_parametrization(dict(NMP, z_V=Z_SU6),
                                                   HYPERONIC)
    assert stage == stage3 == "ok"
    for n_B in (0.3, 0.6, 0.9):
        a = dd2.solve_beta_eq_neutrinoless(plain, n_B, HYPERONIC)
        b = dd2.solve_beta_eq_neutrinoless(su3, n_B, HYPERONIC)
        assert b.P == pytest.approx(a.P, rel=1e-12)
        assert b.eps == pytest.approx(a.eps, rel=1e-12)


def test_depths_and_nucleons_hold_while_z_moves():
    pots = dict(U_Lambda=-28.0, U_Sigma=25.0, U_Xi=-15.0)
    pressures = []
    for z in (0.3, Z_SU6, 0.55):
        par, stage, msg = dd2_nmp.build_parametrization(
            dict(NMP, z_V=z, **pots), HYPERONIC)
        assert stage == "ok", msg
        got = dd2_nmp.hyperon_potentials(par)
        for key, want in pots.items():
            assert got[key] == pytest.approx(want, abs=1e-9)
        back = dd2_nmp.compute_nmp(par)
        for key, want in NMP.items():
            assert back[key] == pytest.approx(want, rel=1e-9)
        pressures.append(dd2.solve_beta_eq_neutrinoless(par, 0.9,
                                                        HYPERONIC).P)
    # smaller z: more vector repulsion on the hyperons, stiffer matter
    assert pressures[0] > pressures[1] > pressures[2]


def test_the_vector_sector_is_named_once():
    with pytest.raises(ValueError, match="given twice"):
        dd2_nmp.build_parametrization(dict(NMP, z_V=0.3, y_omega_Xi=1.2),
                                      HYPERONIC)
    with pytest.raises(ValueError, match="without z_V"):
        dd2_nmp.build_parametrization(dict(NMP, alpha_V=0.8), HYPERONIC)


def test_rho_lambda_factor_is_a_statement():
    from dataclasses import replace
    with pytest.raises(ValueError, match="isosinglet"):
        replace(Parameters.default(), y_rho_Lambda=1.3)
