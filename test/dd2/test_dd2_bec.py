"""The thermal meson gas must refuse a Bose-condensed state, not fake one.

Past mu*_j = m_j the excited states of an ideal Bose gas saturate -- that IS
the critical density and it is correct -- but the particles beyond it occupy
the p = 0 state, carrying charge and eps = m n_cond with no pressure and no
entropy, and n_cond is a new unknown rather than a function of mu*.
`solve_bose_jel` caps mu at m, so a caller that does not look receives a gas
that has silently stopped absorbing charge and whose entropy drifts negative.

A condensate is not implemented, so the state is refused. This pins that.
"""
import pytest

from eos.dd2 import Parameters, SpeciesFlags, solve
from eos.dd2.api import eos_point
from eos.dd2.thermodynamics import meson_potentials, lambda_omega_ratio
from eos.general.thermal_mesons import condensation_ratio, M_PI_PM, M_PI_0


GAS = SpeciesFlags(hyperons=False, deltas=False, muons=True,
                   thermal_mesons=True)
NO_GAS = SpeciesFlags(hyperons=False, deltas=False, muons=True)


@pytest.fixture(scope="module")
def par():
    return Parameters.named("DD2Y")


def _ratio(par, point, n_B):
    _Gs, Gw, Gr, _Gp, _a, _b = par.couplings_at(n_B)
    return condensation_ratio(
        *meson_potentials(Gw, Gr, lambda_omega_ratio(par), point.matter.mu_C,
                          point.matter.mu_S, point.matter.fields["omega0"], point.matter.fields["rho0"]),
        include_pseudoscalars=True)


def test_subcritical_point_converges_and_reports_its_margin(par):
    point = solve(par, 0.16, GAS, T=40.0, charge_mode="neutral")
    assert 0.0 < point.matter.condensation < 1.0
    assert point.matter.condensation == pytest.approx(_ratio(par, point, 0.16),
                                               rel=1e-12)


def test_condensed_point_is_refused(par):
    with pytest.raises(ValueError, match="Bose-condenses"):
        solve(par, 0.64, GAS, T=40.0, charge_mode="neutral")


def test_refusal_is_a_status_at_the_api_boundary(par):
    result = eos_point(par, "beta_eq_neutrinoless", GAS, n_B=0.64, T=40.0)
    assert not result.ok
    assert "Bose-condenses" in result.message
    assert result.point is None


def test_no_gas_no_refusal(par):
    """Without the gas the condition cannot arise, and the field stays zero."""
    point = solve(par, 0.64, NO_GAS, T=40.0, charge_mode="neutral")
    assert point.matter.condensation == 0.0


def test_isospin_partners_have_their_own_masses():
    """The split is what makes the gas's own physics right; pin it here so a
    future tidy-up cannot collapse pi0 back onto pi+-."""
    assert M_PI_0 < M_PI_PM
    assert M_PI_PM - M_PI_0 == pytest.approx(4.5936, abs=1e-3)
