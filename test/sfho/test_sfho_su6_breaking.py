"""The nine SU(6)-breaking factors on the hyperon vector couplings.

CLAUDE.md section 6: SU(6) spin-flavour symmetry is a quark-model assumption,
not a measurement, so the ratios it fixes are parameters with SU(6) as the
default rather than numbers in a source file. What is checked here is that
y = 1 IS SU(6), that the published breaking set is reproduced by its factors,
and that the scalar inversion follows a rescaled vector coupling at fixed
potential depth (Fortin, Oertel & Providencia, PASA 35 (2018) e044).
"""
from dataclasses import replace

import pytest

from eos.sfho.parameters import Parameters, SU6_RATIOS, MULTIPLET, vector_ratios
from eos.sfho.nmp import (
    from_potential_depths, compute_hyperon_potentials, invert_nmp,
)

HYPERONS = ('lambda', 'sigma+', 'sigma0', 'sigma-', 'xi0', 'xi-')

#: Fortin, Oertel & Providencia 2018, section 2.2: "we rescale the omega and
#: phi-meson hyperon couplings as follows: g_MLambda = 1.5 g_MLambda(SU(6)),
#: g_MSigma = 1.5 g_MSigma(SU(6)), g_MXi = 1.875 g_MXi(SU(6))". Taken from the
#: prose and Table 1 of the paper, not from the arithmetic 1.5 x 2/3 = 1.
SFHOY_FACTORS = dict(
    y_omega_Lambda=1.5, y_phi_Lambda=1.5,
    y_omega_Sigma=1.5, y_phi_Sigma=1.5,
    y_omega_Xi=1.875, y_phi_Xi=1.875,
)

#: Table 1 of the same reference, R_MY = g_MY/g_MN (phi over g_omegaN).
FORTIN_TABLE_1 = {
    'SFHoY': {'lambda': (1.0, 0.0, -0.71), 'sigma+': (1.0, 2.0, -0.71),
              'xi0': (0.62, 1.0, -1.77)},
    'SFHoY*': {'lambda': (2 / 3, 0.0, -0.47), 'sigma+': (2 / 3, 2.0, -0.47),
               'xi0': (1 / 3, 1.0, -0.94)},
}


def ratios(par, particle):
    """(R_omega, R_rho, R_phi) of one hyperon, as Table 1 states them."""
    return (par.get_coupling(particle, 'omega') / par.g_omega_N,
            par.get_coupling(particle, 'rho') / par.g_rho_N,
            par.get_coupling(particle, 'phi') / par.g_omega_N)


def test_default_factors_are_su6_exactly():
    """Every factor defaults to 1, and 1 reproduces SU(6) bit-for-bit."""
    par = Parameters.named('SFHoY*_Fortin')
    for name, y in par.su6_breaking.items():
        assert y == (1.0, 1.0, 1.0)
    for particle in HYPERONS:
        su6 = SU6_RATIOS[MULTIPLET[particle].lower()
                         if MULTIPLET[particle] != 'Lambda' else 'lambda']
        assert par.get_coupling(particle, 'omega') == su6['omega'] * par.g_omega_N
        assert par.get_coupling(particle, 'rho') == su6['rho'] * par.g_rho_N
        assert par.get_coupling(particle, 'phi') == su6['phi'] * par.g_omega_N


@pytest.mark.parametrize("set_name, key", [('SFHoY_Fortin', 'SFHoY'),
                                           ('SFHoY*_Fortin', 'SFHoY*')])
def test_published_sets_reproduce_fortin_table_1(set_name, key):
    # Table 1 is quoted to two decimals, so the tolerance is the paper's print
    # precision and nothing else: R_omegaXi is 1.875 x 1/3 = 0.625 exactly and
    # the table shows 0.62.
    par = Parameters.named(set_name)
    for particle, expected in FORTIN_TABLE_1[key].items():
        assert ratios(par, particle) == pytest.approx(expected, abs=1e-2)


def test_shipped_sfhoy_is_the_factor_set():
    """SFHoY's vector couplings ARE SU(6) x its factors, not separate numbers."""
    shipped = Parameters.named('SFHoY_Fortin')
    for particle in HYPERONS:
        mult = MULTIPLET[particle]
        y = shipped.su6_breaking[mult]
        x_omega, x_rho, x_phi = vector_ratios(mult, *y)
        assert shipped.get_coupling(particle, 'omega') == x_omega * shipped.g_omega_N
        assert shipped.get_coupling(particle, 'rho') == x_rho * shipped.g_rho_N
        assert shipped.get_coupling(particle, 'phi') == x_phi * shipped.g_omega_N
    assert shipped.su6_breaking['Xi'] == (1.875, 1.0, 1.875)


def test_breaking_set_reproduces_its_published_depths():
    """The named breaking set, rebuilt from its factors, gives U_Y back."""
    base = replace(Parameters.default(), **SFHOY_FACTORS)
    par = from_potential_depths(U_Lambda_N=-30.0, U_Sigma_N=+30.0,
                                U_Xi_N=-14.0, base=base, name='SFHoY_rebuilt')
    U = compute_hyperon_potentials(par)
    assert U['U_Lambda'] == pytest.approx(-30.0, abs=1e-9)
    assert U['U_Sigma'] == pytest.approx(+30.0, abs=1e-9)
    assert U['U_Xi'] == pytest.approx(-14.0, abs=1e-9)
    # and the couplings agree with the shipped set to the rounding of the
    # published six-digit R_sigma column
    shipped = Parameters.named('SFHoY_Fortin')
    for particle in HYPERONS:
        for meson in ('sigma', 'omega', 'rho', 'phi'):
            assert par.get_coupling(particle, meson) == pytest.approx(
                shipped.get_coupling(particle, meson), rel=1e-3, abs=1e-12)


def test_rescaling_moves_g_omega_and_the_scalar_follows_at_fixed_depth():
    """U_Y = -g_sigmaY sigma + g_omegaY omega holds BOTH couplings, so the
    inversion must run after the rescaling, not before."""
    su6 = from_potential_depths(U_Xi_N=-14.0, name='su6')
    broken = from_potential_depths(
        U_Xi_N=-14.0, base=replace(Parameters.default(), **SFHOY_FACTORS),
        name='broken')

    g_omega_su6 = su6.get_coupling('lambda', 'omega')
    g_omega_broken = broken.get_coupling('lambda', 'omega')
    assert g_omega_broken == pytest.approx(1.5 * g_omega_su6, rel=1e-14)

    # the scalar coupling moved with it, and by the amount the depth demands
    g_sigma_su6 = su6.get_coupling('lambda', 'sigma')
    g_sigma_broken = broken.get_coupling('lambda', 'sigma')
    assert g_sigma_broken > g_sigma_su6
    for par in (su6, broken):
        assert compute_hyperon_potentials(par)['U_Lambda'] == pytest.approx(
            -30.0, abs=1e-9)

    # and simply rescaling a finished set does NOT hold the depth -- which is
    # why the two are one call
    naive = replace(su6, y_omega_Lambda=1.5, y_phi_Lambda=1.5)
    assert compute_hyperon_potentials(naive)['U_Lambda'] > -30.0 + 1.0


def test_zero_phi_factors_are_the_no_phi_statement():
    assert all(Parameters.named('SFHo_2fam').get_coupling(h, 'phi') == 0.0
               for h in HYPERONS)
    assert any(Parameters.named('SFHo_2fam_phi').get_coupling(h, 'phi') != 0.0
               for h in HYPERONS)


NMP = dict(n_sat=0.158, E_sat=-16.19, m_eff_ratio=0.76, K_sat=245.4,
           E_sym=31.57, L_sym=47.1)


def test_invert_nmp_demands_depths_or_ratios_on_a_hyperonic_base():
    """Which of the two an inversion holds is physics, so it is an argument."""
    par_y = Parameters.named('SFHoY_Fortin')
    with pytest.raises(ValueError, match="hold_hyperons"):
        invert_nmp(par_base=par_y, **NMP)
    # a nucleonic base has no such question and needs no answer
    par, status = invert_nmp(par_base=Parameters.default(), **NMP)
    assert status.ok


def test_the_two_arms_hold_what_they_say():
    par_y = Parameters.named('SFHoY_Fortin')
    R_sigma_before = par_y.get_coupling('lambda', 'sigma') / par_y.g_sigma_N

    kept_ratios, st_r = invert_nmp(par_base=par_y, hold_hyperons='ratios', **NMP)
    kept_depths, st_d = invert_nmp(par_base=par_y, hold_hyperons='depths', **NMP)
    assert st_r.ok and st_d.ok

    assert (kept_ratios.get_coupling('lambda', 'sigma') / kept_ratios.g_sigma_N
            == pytest.approx(R_sigma_before, rel=1e-14))
    assert compute_hyperon_potentials(kept_depths)['U_Lambda'] == pytest.approx(
        -30.0, abs=1e-9)
    # and each moves the other quantity: the two arms are not the same set
    assert abs(compute_hyperon_potentials(kept_ratios)['U_Lambda'] + 30.0) > 1e-3
    assert (kept_depths.get_coupling('lambda', 'sigma') / kept_depths.g_sigma_N
            != pytest.approx(R_sigma_before, rel=1e-9))
