"""
Self-consistent coupling of the thermal meson gas to the charge and
strangeness constraints.

The thermal pseudoscalar/vector nonets carry electric charge and strangeness,
so they belong inside the constraints the solver imposes, not only in the
thermodynamic totals added afterwards:

    neutrality  :  n_C^baryons + n_C^mesons = n_e + n_mu
    fixed Y_C   :  (n_C^baryons + n_C^mesons)/n_B = Y_C
    fixed Y_S   :  (n_S^baryons + n_S^mesons)/n_B = Y_S

They carry no baryon number, so the n_B constraint stays baryons-only, and
they do not source the sigma/omega/rho/phi field equations — an ideal Bose gas
rides on the mean fields rather than generating them.

The gas vanishes at T = 0, so every result here is unchanged for a cold star;
the feedback matters at the temperatures of supernova and merger matter, where
the thermal K-/pi- population is a percent-level fraction of n_B.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags, solve
from eos.dd2.thermodynamics import (
    build_matter_ctx, lambda_omega_ratio, meson_charges_nat,
    thermal_meson_charges,
)
from eos.dd2.solver import mode_spec, residual
from eos.dd2.backends.jacobian import residual_jacobian
from eos.general.particles import get_particle


@pytest.fixture(scope="module")
def par():
    return Parameters.named("DD2Y")


def _flags(ps=False, tv=False, hyperons=True):
    # The residual carries a phi row only when hyperons are on AND the par's
    # x_phi column is nonzero, and `test_analytic_jacobian_matches_finite_
    # difference` builds the unknown vector with `phi0` in it by hand -- so
    # these tests run on DD2Y, whose SU(6) column is nonzero.
    return SpeciesFlags(hyperons=hyperons, muons=True,
                        thermal_mesons=ps, thermal_vectors=tv)


def _meson_charge_at(par, point, ps=True, tv=False):
    """(n_C, n_S) [fm^-3] of the gas at a converged point's potentials."""
    _, Gw, Gr, _, _, _ = par.couplings_at(point.n_B)
    return thermal_meson_charges(
        Gw, Gr, lambda_omega_ratio(par),
        -point.leptons.mu_e, point.matter.mu_S, point.matter.fields["omega0"], point.matter.fields["rho0"], point.T,
        include_pseudoscalars=ps, include_thermal_vectors=tv)


def _baryon_charge(point):
    return sum(get_particle(name).charge * n for name, n in point.matter.densities.items())


# --------------------------------------------------------------- neutrality
def test_neutrality_counts_the_meson_charge(par):
    """Neutrality closes on baryons + mesons, and NOT on baryons alone."""
    p = solve(par, 0.4, _flags(ps=True), T=60.0)
    n_C_meson, _ = _meson_charge_at(par, p)
    leptons = p.leptons.densities['e-'] + p.leptons.densities['mu-']

    assert _baryon_charge(p) + n_C_meson == pytest.approx(leptons, abs=1e-12)
    # the gas is not a rounding effect at this temperature: dropping it would
    # violate neutrality at the percent level of n_B
    assert abs(n_C_meson) > 1e-3 * p.n_B
    assert abs(_baryon_charge(p) - leptons) > 1e-3 * p.n_B


def test_thermal_mesons_are_negatively_charged_in_neutron_rich_matter(par):
    """mu_C < 0 favours pi-/K-, so the gas pushes Y_p up and Y_e down."""
    base = solve(par, 0.4, _flags(), T=60.0)
    fed = solve(par, 0.4, _flags(ps=True), T=60.0)
    n_C_meson, _ = _meson_charge_at(par, fed)

    assert n_C_meson < 0.0
    assert fed.matter.Y("p") > base.matter.Y("p")          # protons make up the deficit
    assert fed.leptons.densities['e-'] / fed.n_B < base.leptons.densities['e-'] / base.n_B          # fewer electrons needed


def test_no_feedback_at_T0_or_with_flags_off(par):
    """Cold matter and flags-off are bit-identical to the uncoupled solve."""
    for T in (0.0, 40.0):
        base = solve(par, 0.3, _flags(), T=T)
        off = solve(par, 0.3, _flags(ps=False, tv=False), T=T)
        assert off.P == base.P and off.matter.densities.get("p", 0.0) == base.matter.densities.get("p", 0.0)

    cold_base = solve(par, 0.3, _flags(), T=0.0)
    cold_fed = solve(par, 0.3, _flags(ps=True, tv=True), T=0.0)
    assert cold_fed.P == pytest.approx(cold_base.P, rel=1e-14)
    assert cold_fed.matter.densities["p"] == pytest.approx(
        cold_base.matter.densities["p"], rel=1e-14)


# ------------------------------------------------------- charge/strangeness
def test_mesons_carry_no_baryon_number(par):
    """n_B is met by the baryons alone, gas or no gas."""
    n_B = 0.4
    p = solve(par, n_B, _flags(ps=True, tv=True), T=60.0)
    assert sum(n for _, n in p.matter.densities.items()) == pytest.approx(n_B, rel=1e-10)


def test_fixed_YC_YS_counts_thermal_kaons(par):
    """With Y_S imposed, thermal kaon strangeness is part of the budget.

    Named for the mode it actually solves: `charge_mode="fixed"` alongside
    `strange_mode="fixed"` is `fixed_YC_YS`, section 3's both-fractions mode.
    """
    n_B, Y_S = 0.4, 0.05
    p = solve(par, n_B, _flags(ps=True), T=60.0, charge_mode="fixed",
                    Y_C=0.3, strange_mode="fixed", Y_S=Y_S)
    _, n_S_meson = _meson_charge_at(par, p)
    n_S_baryon = sum(get_particle(name).strangeness * n
                     for name, n in p.matter.densities.items())

    assert (n_S_baryon + n_S_meson) / n_B == pytest.approx(Y_S, abs=1e-10)
    assert abs(n_S_meson) > 1e-4 * n_B      # kaons genuinely contribute


def test_fixed_YC_counts_meson_charge(par):
    n_B, Y_C = 0.4, 0.3
    p = solve(par, n_B, _flags(ps=True), T=60.0, charge_mode="fixed",
                    Y_C=Y_C)
    n_C_meson, _ = _meson_charge_at(par, p)
    assert (_baryon_charge(p) + n_C_meson) / n_B == pytest.approx(Y_C, abs=1e-10)


# ------------------------------------------------------------- consistency
def test_hvh_still_holds_with_feedback(par):
    # n_B = 0.25 rather than 0.4: the ideal pion gas Bose-condenses above about
    # 0.28 fm^-3 at T = 20 (mu*_pi- = mu_e + Gamma_rho rho0 runs past m_pi) and
    # the solve now refuses that state. The gas is still well populated here --
    # |mu*|/m is 0.93 at T = 20 and 0.42 at T = 90 -- so the feedback this
    # checks is fully active.
    for T in (20.0, 60.0, 90.0):
        p = solve(par, 0.25, _flags(ps=True, tv=True), T=T)
        assert abs(p.euler_residual()) < 1e-10
        assert 0.0 < p.matter.condensation < 1.0


@pytest.mark.parametrize("mode", ["neutral", "fixed"])
def test_analytic_jacobian_matches_finite_difference(par, mode):
    """The meson block of the analytic Jacobian against a central difference.

    Required of every analytic Jacobian in this repository; the meson rows are
    themselves differenced, so this checks they land in the right columns and
    carry the right sign, not that they beat the difference in accuracy.
    """
    kw = dict(charge_mode=mode)
    if mode == "fixed":
        kw.update(Y_C=0.3, strange_mode="fixed", Y_S=0.05)
    p = solve(par, 0.4, _flags(ps=True, tv=True), T=60.0, **kw)

    ctx = build_matter_ctx(par, 0.4, _flags(ps=True, tv=True), T=60.0)
    spec = mode_spec(**kw)
    x = [p.matter.fields["sigma"], p.matter.fields["omega0"], p.matter.fields["rho0"], p.matter.fields["phi0"], p.matter.mu_B - p.matter.Sigma_R, -p.leptons.mu_e]
    if spec.is_fixed("S"):
        x.append(p.matter.mu_S)
    x = np.array(x, dtype=float)

    J = np.asarray(residual_jacobian(x, ctx, spec))
    fd = np.zeros_like(J)
    for i in range(len(x)):
        h = max(1e-5, 1e-6 * abs(x[i]))
        hi, lo = x.copy(), x.copy()
        hi[i] += h
        lo[i] -= h
        fd[:, i] = (np.array(residual(hi, ctx, spec))
                    - np.array(residual(lo, ctx, spec))) / (2.0 * h)

    scale = max(np.abs(fd).max(), 1e-12)
    assert np.abs(J - fd).max() / scale < 1e-4


def test_fast_and_ref_backends_agree(par):
    """analytic-Jacobian and finite-difference solves land on the same state."""
    fast = solve(par, 0.4, _flags(ps=True, tv=True), T=60.0,
                       analytic_jac=True)
    ref = solve(par, 0.4, _flags(ps=True, tv=True), T=60.0,
                      analytic_jac=False)
    assert fast.P == pytest.approx(ref.P, rel=1e-9)
    assert fast.matter.densities.get("p", 0.0) == pytest.approx(ref.matter.densities.get("p", 0.0), rel=1e-9)
    assert fast.leptons.mu_e == pytest.approx(ref.leptons.mu_e, rel=1e-9)


# ------------------------------------------------------------------- units
def test_meson_charges_nat_is_hc3_of_the_fm_value(par):
    from eos.general.physics_constants import hc3
    ctx = build_matter_ctx(par, 0.4, _flags(ps=True), T=60.0)
    nat = meson_charges_nat(ctx, mu_C=-80.0, mu_S=0.0, omega0=120.0, rho0=-8.0)
    fm = thermal_meson_charges(ctx.Gw_N, ctx.Gr_N, ctx.x_omega_L, -80.0, 0.0,
                               120.0, -8.0, 60.0, include_pseudoscalars=True)
    assert nat[0] == pytest.approx(fm[0] * hc3, rel=1e-14)
    assert nat[1] == pytest.approx(fm[1] * hc3, rel=1e-14)


if __name__ == "__main__":
    par = Parameters.named("DD2Y")
    print(f"{'T':>6} {'n_C^bar':>10} {'n_C^mes':>10} {'n_e+n_mu':>10} {'Y_p':>8}")
    for T in (0.0, 20.0, 40.0, 60.0, 80.0):
        p = solve(par, 0.4, _flags(ps=True), T=T)
        mC, _ = _meson_charge_at(par, p)
        print(f"{T:6.1f} {_baryon_charge(p):10.5f} {mC:10.5f} "
              f"{p.leptons.densities['e-'] + p.leptons.densities['mu-']:10.5f} {p.matter.Y('p'):8.5f}")
